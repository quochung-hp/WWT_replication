"""Records that date: (a) know-how that dates in both media, (b) records that need upkeep, (c) break-even half-lives
(results/benchmark/out/durability_common.csv, durability_lapse.csv, breakeven.csv).

    python solve/durability.py --part a|b|c [--workers N]
"""
import argparse
import math
import os
import pickle

import bench
from bench import np, pd
import jobpool
from jobpool import econ_pair, xbuild
import annual_design as an

HALF = (50.0, 20.0, 10.0, 7.5, 5.0, 3.0)
SIGS = (0.25, 0.5, 0.75)
HOURS = (12.0, 13.0)
CONTS = ("stationary", "contracting")
KS = (0.125, 0.25, 0.5, 0.75, 1.0, 1.5)
COSTS = np.geomspace(1 / 180, 120 / 180, 10)
HGRID = np.geomspace(0.5, 3000.0, 40)


def delta_of(half):
    return 1 - 2 ** (-1 / half)


def design_of(cont, half=None):
    return bench.nd(cont) if half is None else bench.XDesign(continuation=cont, end=bench.END, half=half)


def ab_job(task):
    key, cont, h, half, mode = task
    kw = dict(bisection=True, scs=True, label=f"durability|{mode}|{cont}|{half:g}|{h:g}", phase="durability", c=0.05)
    if mode == "common":
        row, obj, logs = econ_pair(design_of(cont, half), h, bench.E1H, **kw)
    elif mode == "benchmark":
        row, obj, logs = econ_pair(design_of(cont), h, bench.E1H, **kw)
    else:
        row, obj, logs = econ_pair(design_of(cont), h, bench.E1H, upkeep=delta_of(half), upkeep_mode=mode, **kw)
    X0, res, years = obj["X0"], obj["res"], obj["years"]
    for y in (2070, 2100, 2200):
        i = int(np.where(years == y)[0][0])
        for n, tag in (("V00", "no"), ("Va0", "rec")):
            row[f"u_{tag}_{y}"] = 100 * float(res[n]["trace"]["u"][i] / X0.cover[i])
    for s in SIGS:
        row[f"win_lo_{s}"] = s * row["cstar"]
        row[f"win_lo_months_{s}"] = bench.MONTHS * s * row["cstar"]
    row["win_hi_months"] = bench.MONTHS * row["cstar"]
    row.update(continuation=cont, half_life=half, mode=mode)
    return key, row, logs


PART = dict(a="durability_common", b="durability_lapse")


def part_ab(workers, which):
    tasks = []
    for cont in CONTS:
        for h in HOURS:
            if which == "a":
                tasks.append(((cont, h, math.inf, "benchmark"), cont, h, math.inf, "benchmark"))
                tasks += [((cont, h, half, "common"), cont, h, half, "common") for half in HALF]
            else:
                tasks += [((cont, h, half, "lapse"), cont, h, half, "lapse") for half in HALF]
                tasks += [((cont, h, half, "mandatory"), cont, h, half, "mandatory") for half in
                          ((20.0, 5.0) if os.environ.get("WWT_CLOSURE") != "chosen_noreserve" else ())]
                tasks.append(((cont, h, 1e9, "lapse"), cont, h, 1e9, "lapse"))
    out, log, fails = jobpool.pool(ab_job, tasks, workers, PART[which])
    jobpool.save_log(bench.OUT / f"{PART[which]}_solver_log.csv", log)
    pickle.dump(dict(out=out, fails=fails), open(bench.OUT / f"{PART[which]}_raw.pkl", "wb"))
    df = pd.DataFrame(list(out.values())).sort_values(["continuation", "mode", "hours", "half_life"])
    df.to_csv(bench.OUT / f"{PART[which]}.csv", index=False)
    print(df[["continuation", "mode", "hours", "half_life", "cstar", "cstar_bisection", "bracket_ok", "G", "D", "R", "share",
              "identity_cross_solver", "scs_gap_rel_max"]].to_string())


def base_of(variant, cont, h, half):
    X, years, pop, P = xbuild(design_of(cont, half if variant == "a" else None), h)
    return P, X, X.solve(0.0, False)


def cstar_ks(variant, cont, h, half, ks, base=None):
    P, X, b = base_of(variant, cont, h, half) if base is None else base
    res = {}
    for k in ks:
        kw = dict(lam=1.0, a=k)
        if variant == "b":
            kw.update(upkeep=delta_of(half), upkeep_mode="lapse")
        Xa = jobpool.XP(P, [dict(E=P.E, cover=P.cover, U0=P.U0, nu=P.nu)], **kw)
        res[k] = Xa.cutoff(Xa.gradients(b["lam"], b["trace"]["F_L"])[1], b["lam"])[0]
    return res


def grid_job(task):
    key, variant, cont, h, halves = task
    base = base_of("b", cont, h, None) if variant == "b" else None
    return key, {half: cstar_ks(variant, cont, h, half, KS, base=base) for half in halves}, []


def refine_job(task):
    key, variant, cont, h, k, entries, halves, vals, cinf = task
    base = base_of("b", cont, h, None) if variant == "b" else None
    cache, out = {}, []

    def cs(half):
        if half not in cache:
            cache[half] = cstar_ks(variant, cont, h, half, [k], base=base)[k]
        return cache[half]
    for who, cost, target in entries:
        ok = np.asarray(vals) > target
        crossings = int(np.sum(ok[1:] != ok[:-1]))
        if target >= cinf:
            out.append((who, cost, target, math.inf, "never, even if records do not date", crossings))
        elif ok[0]:
            out.append((who, cost, target, float(halves[0]), "at or below the grid minimum (0.5 years)", crossings))
        elif not ok.any():
            out.append((who, cost, target, math.inf, "above the grid maximum (3,000 years)", crossings))
        else:
            i = int(np.argmax(ok))
            lo_, hi_ = float(halves[i - 1]), float(halves[i])
            while hi_ / lo_ > 1.005:
                mid = math.sqrt(lo_ * hi_)
                lo_, hi_ = (lo_, mid) if cs(mid) > target else (mid, hi_)
            out.append((who, cost, target, math.sqrt(lo_ * hi_), "bisected", crossings))
    return key, dict(out=out), []


def part_c(workers):
    chunks = [tuple(float(x) for x in HGRID[i::8]) for i in range(8)]
    tasks = [((v, cont, h, n), v, cont, h, ch) for v in ("a", "b") for cont in CONTS for h in HOURS for n, ch in enumerate(chunks)]
    out, _, fails = jobpool.pool(grid_job, tasks, workers, "breakeven_run grid")
    G = {}
    for (v, cont, h, _), r in out.items():
        for half, cs in r.items():
            G[(v, cont, h, half)] = cs
    pickle.dump(dict(G=G, fails=fails), open(bench.OUT / "breakeven_grid.pkl", "wb"))
    assert not fails, fails[:1]
    rows_g = [dict(variant=v, continuation=c, hours=h, half_life=half, k=k, cstar=x) for (v, c, h, half), cs in G.items() for k, x in cs.items()]
    pd.DataFrame(rows_g).sort_values(["variant", "continuation", "hours", "k", "half_life"]).to_csv(bench.OUT / "breakeven_cutoff_grid.csv", index=False)
    inf = {(cont, h): cstar_ks("a", cont, h, None, KS) for cont in CONTS for h in HOURS}
    halves = [float(x) for x in HGRID]
    rtasks = []
    for v in ("a", "b"):
        for cont in CONTS:
            for h in HOURS:
                for k in KS:
                    vals = [G[(v, cont, h, x)][k] for x in halves]
                    entries = [(who, float(c), float(c / f)) for who, f in (("planner", 1.0), ("market", 0.5)) for c in COSTS]
                    rtasks.append(((v, cont, h, k), v, cont, h, k, entries, halves, vals, inf[(cont, h)][k]))
    rout, _, rf = jobpool.pool(refine_job, rtasks, workers, "breakeven_run refine")
    P = an.build(bench.nd("stationary"), 12.0)[0]
    mubar, rho = -math.log(1 - float(P.m[0])), -math.log(0.97)
    rows = []
    for (v, cont, h, k), r in rout.items():
        rule = math.log(2) / (mubar / k - rho) if mubar / k > rho else math.inf
        for who, cost, target, half, note, crossings in r["out"]:
            rows.append(dict(variant=v, continuation=cont, hours=h, k=k, who=who, cost_goods=cost, cost_months=bench.MONTHS * cost,
                             breakeven_half_life=half, note=note, crossings_on_grid=crossings, cstar_no_dating=inf[(cont, h)][k],
                             stationary_rule_half_life=rule, mu_bar=mubar, rho=rho))
    df = pd.DataFrame(rows).sort_values(["variant", "continuation", "hours", "k", "who", "cost_goods"])
    df.to_csv(bench.OUT / "breakeven.csv", index=False)
    print("failed refinements:", [x[0] for x in rf], "| targets crossed more than once on the grid:", int((df.crossings_on_grid > 1).sum()))
    print(df[(df.who == "planner") & (df.hours == 12.0) & np.isclose(df.cost_months, 1.0)].to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--part", default="a", choices=["a", "b", "c"])
    A = ap.parse_args()
    part_c(A.workers) if A.part == "c" else part_ab(A.workers, A.part)


if __name__ == "__main__":
    main()
