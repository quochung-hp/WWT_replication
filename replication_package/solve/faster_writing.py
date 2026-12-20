"""Faster writing across plants: records that take half the preparation time or half the goods
(results/benchmark/out/faster_writing*.csv).

    python solve/faster_writing.py [--workers N]
"""
import argparse
import math
import pickle

import bench
from bench import np, pd
import jobpool
from jobpool import XP, gain, xbuild, solve_logged
import pressure as e2
import plants as e3
from durability import delta_of

HALF = (math.inf, 50.0, 20.0, 15.0, 10.0, 7.5, 5.0, 3.0)
A_ = (0.5, 0.25, 0.125)
C_ = (0.05, 0.025)
KS = (0.0625, 0.125, 0.1875, 0.25, 0.3125, 0.375, 0.4375, 0.5, 0.625, 0.75, 1.0, 1.25, 1.5)
PIS = (0.5, 0.8, 0.88, 0.895, 0.9, 0.91, 0.92, 0.94, 0.96, 0.98, 0.995, 1.0, 1.01, 1.03, 1.06, 1.1, 1.15, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0)


def design(cont, half):
    return bench.nd(cont) if math.isinf(half) else bench.XDesign(continuation=cont, end=bench.END, half=half)


def types_of(P, share=1.0):
    return [dict(E=P.E, cover=P.cover, U0=P.U0 * share, nu=P.nu)]


def values(cont, h, half, mode, As, Cs, label, share=1.0, cut=True):
    d = design(cont, half if mode == "common" else math.inf)
    kw = dict(upkeep=delta_of(half), upkeep_mode="lapse") if (mode == "upkeep" and not math.isinf(half)) else {}
    X0, years, pop, P0 = xbuild(d, h, U0_share=share, **kw)
    X1, _, _, P1 = xbuild(d, bench.E1H, U0_share=share, **kw)
    logs, rows = [], []

    def run(X, c, rec, nm):
        r, row = solve_logged(X, c, rec, f"faster_writing|{label}|{nm}", "faster_writing", "annual/xp", scs=False)
        logs.append(row)
        return r
    b0, b1 = run(X0, 0.0, False, "V00"), run(X1, 0.0, False, "V01")
    W = float(np.sum(X0.weight))
    D = gain(b1, b0, W)
    for a in As:
        Y0 = XP(P0, types_of(P0, share), lam=1.0, a=a, **kw)
        Y1 = XP(P1, types_of(P1, share), lam=1.0, a=a, **kw)
        cs = Y0.cutoff(Y0.gradients(b0["lam"], b0["trace"]["F_L"])[1], b0["lam"])[0] if cut else np.nan
        for c in Cs:
            v0, v1 = run(Y0, c, True, f"Va0 a={a} c={c}"), run(Y1, c, True, f"Va1 a={a} c={c}")
            G0, G1, R = gain(v0, b0, W), gain(v1, b1, W), gain(v1, v0, W)
            rows.append(dict(continuation=cont, hours=h, half_life=half, mode=mode, theta_R=a, c=c, cstar=cs, cstar_months=bench.MONTHS * cs, G=G0["ce"], D=D["ce"], R=R["ce"], G1=G1["ce"],
                             G_value=G0["value"], D_value=D["value"], G1_value=G1["value"], share_removed=100 * (G0["value"] - G1["value"]) / D["value"] if D["value"] > 1e-9 else np.nan,
                             identity=abs(R["value"] - (D["value"] - G0["value"] + G1["value"])), width=max(x["hi"] - x["lo"] for x in (b0, b1, v0, v1)), weight=W,
                             mastery_rec=float(np.mean(v0["trace"]["q"][years <= 2069] / X0.cover[years <= 2069]) * 100), mastery_no=float(np.mean(b0["trace"]["q"][years <= 2069] / X0.cover[years <= 2069]) * 100),
                             records=float(v0["trace"]["r"].sum()), status="|".join(x["status"] for x in (b0, b1, v0, v1))))
    return rows, logs


def job_a(task):
    key, cont, h, half, mode, As, Cs = task
    rows, logs = values(cont, h, half, mode, As, Cs, f"A|{cont}|{h:g}|{half:g}|{mode}")
    return key, rows, logs


def job_b(task):
    key, cont, h, k = task
    cache = {}

    def cs(half):
        if half not in cache:
            X, years, pop, P = xbuild(design(cont, half), h)
            b = X.solve(0.0, False)
            Y = XP(P, types_of(P), lam=1.0, a=k)
            cache[half] = Y.cutoff(Y.gradients(b["lam"], b["trace"]["F_L"])[1], b["lam"])[0]
        return cache[half]
    out = []
    inf = cs(math.inf)
    for who, f in (("planner", 1.0), ("market", 0.5)):
        for months in (1.0, 9.0):
            target = months / bench.MONTHS / f
            if inf <= target:
                out.append(dict(continuation=cont, hours=h, k=k, who=who, months=months, half_life=math.inf))
                continue
            lo, hi = 0.25, 3000.0
            if cs(lo) > target:
                out.append(dict(continuation=cont, hours=h, k=k, who=who, months=months, half_life=lo))
                continue
            while hi / lo > 1.005:
                m = math.sqrt(lo * hi)
                lo, hi = (lo, m) if cs(m) > target else (m, hi)
            out.append(dict(continuation=cont, hours=h, k=k, who=who, months=months, half_life=math.sqrt(lo * hi)))
    return key, out, []


def job_c(task):
    key, Pi, half = task
    rows, logs = values("stationary", e2.req() / Pi, half, "common", (0.5, 0.25), (0.05,), f"C|{Pi:g}|{half:g}", share=min(1.0, 1.0 / Pi), cut=False)
    return key, [dict(r, Pi=Pi) for r in rows], logs


def dispatch(task):
    return {"A": job_a, "B": job_b, "C": job_c}[task[0]](task[1:])


def aggregate(pc):
    rows = []
    for nm, S0 in e3.S0S.items():
        for s in (0.1, 0.2, 0.3):
            D = e3.Dist(S0, s, "truncated")
            x = D.quantile((np.arange(e3.NQ) + 0.5) / e3.NQ)
            for (hl, a), g in pc.groupby(["half_life", "theta_R"]):
                m = {c: float(np.mean(np.interp(x, np.log(g.Pi.to_numpy()), g[c].to_numpy()))) for c in ("G_value", "D_value", "G1_value")}
                W = float(g.weight.iloc[0])
                rows.append(dict(S0_source=nm, s=s, half_life=hl, theta_R=a, G=bench.ce(m["G_value"], W), D=bench.ce(m["D_value"], W), R=bench.ce(m["D_value"] - m["G_value"] + m["G1_value"], W),
                                 share_removed=100 * (m["G_value"] - m["G1_value"]) / m["D_value"]))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    A = ap.parse_args()
    T = [("A", ("A", c, h, hl, "common"), c, h, hl, "common", A_, C_) for c in ("stationary", "contracting") for h in (12.0, 13.0) for hl in HALF]
    T += [("A", ("A", "stationary", h, hl, "upkeep"), "stationary", h, hl, "upkeep", (0.5, 0.25), (0.05,)) for h in (12.0, 13.0) for hl in HALF[1:]]
    T += [("B", ("B", c, 12.0, k), c, 12.0, k) for c in ("stationary", "contracting") for k in KS]
    T += [("C", ("C", p, hl), p, hl) for p in PIS for hl in (math.inf, 20.0, 10.0)]
    out, log, fails = jobpool.pool(dispatch, T, A.workers, "faster_writing")
    jobpool.save_log(bench.OUT / "faster_writing_solver_log.csv", log)
    pickle.dump(dict(out=out, fails=fails), open(bench.OUT / "faster_writing_raw.pkl", "wb"))
    va = pd.DataFrame([r for k, v in out.items() if k[0] == "A" for r in v]).sort_values(["mode", "continuation", "hours", "theta_R", "c", "half_life"])
    va.to_csv(bench.OUT / "faster_writing.csv", index=False)
    be = pd.DataFrame([r for k, v in out.items() if k[0] == "B" for r in v]).sort_values(["continuation", "who", "months", "k"])
    be.to_csv(bench.OUT / "faster_writing_breakeven.csv", index=False)
    pc = pd.DataFrame([r for k, v in out.items() if k[0] == "C" for r in v]).sort_values(["half_life", "theta_R", "Pi"])
    pc.to_csv(bench.OUT / "faster_writing_plants.csv", index=False)
    ag = aggregate(pc)
    ag.to_csv(bench.OUT / "faster_writing_aggregate.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 300)
    print("failed", [k for k, _ in fails])
    print(va[(va.continuation == "stationary")][["mode", "hours", "theta_R", "c", "half_life", "cstar_months", "G", "D", "R", "share_removed", "width", "identity"]].round(4).to_string(index=False))
    print(be.round(2).to_string(index=False))
    print(ag.round(3).to_string(index=False))
    print("largest width", va.width.max(), pc.width.max(), "identity", va.identity.max())


if __name__ == "__main__":
    main()
