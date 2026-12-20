"""Industry-panel regressions and the survey series quoted in the text. Prints the results
(data/industry_regressions_output.txt) and writes data/results.json and data/perm_draws.csv.
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

NDRAW = 2000
SEED = 20260916


def fnum(x):
    return float(x) if x not in (None, "") else math.nan


def load(name):
    with open(DATA / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build():
    rows = load("panel_ind.csv")
    by = {(r["ind_id"], int(r["year"])): r for r in rows}

    def n(r, k):
        return fnum(r.get("n_" + k))

    for r in rows:
        y = int(r["year"])
        u30 = n(r, "u30")
        pool = sum(n(r, k) for k in ("a40_44", "a45_49", "a50_54", "a55_59"))
        r["ratio"] = pool / u30
        r["gap"] = (n(r, "a55_59") - n(r, "a35_39")) / u30
        r["gap65"] = (n(r, "a60_64") - n(r, "a40_44")) / u30
        r["old"] = 100 * (n(r, "a55_59") + n(r, "a60_64")) / n(r, "total")
        r["lnL"] = math.log(n(r, "total")) if n(r, "total") > 0 else math.nan
        r["bigsh"] = 100 * fnum(r.get("n_big")) / n(r, "total")
        r["s6064"] = 100 * n(r, "a60_64") / n(r, "total")
        lag = by.get((r["ind_id"], y - 5))
        if lag is not None and not math.isnan(n(lag, "u30")):
            lag_ratio = sum(n(lag, k) for k in ("a40_44", "a45_49", "a50_54", "a55_59")) / n(lag, "u30")
            r["back"] = lag_ratio - r["ratio"]
            r["retain"] = 100 * n(r, "a60_64") / n(lag, "a55_59")
        else:
            r["back"] = r["retain"] = math.nan
        for k in ("docu", "docu_c", "rehire", "rehire_c", "midcar", "train_sp", "short",
                  "short_c", "prob", "pojt", "offjt", "train_any", "any"):
            r[k] = fnum(r.get(k))
        r["year"] = y

    for r in rows:
        xs = [by[(r["ind_id"], y)]["bigsh"] for y in (2009, 2010, 2011)
              if (r["ind_id"], y) in by]
        r["big"] = float(np.mean(xs)) if xs and r["hrd_era"] == "2" else math.nan

    bite = {}
    for b in load("bite_ind.csv"):
        if b["scheme"] == "rehire" and 2009 <= int(b["svy_year"]) <= 2013:
            bite.setdefault(b["ind"], {})[int(b["svy_year"])] = fnum(b["screened"])
    for r in rows:
        d = bite.get(r["ind"]) if r["hrd_era"] == "2" else None
        r["bite"] = float(np.mean(list(d.values()))) if d and len(d) == 5 else math.nan
        r["bite13"] = d[2013] if d and len(d) == 5 else math.nan
    return rows


def fe_design(sample, xcols):
    inds = sorted({r["ind_id"] for r in sample})
    years = sorted({r["year"] for r in sample})
    X = np.zeros((len(sample), len(xcols) + len(inds) - 1 + len(years) - 1 + 1))
    for i, r in enumerate(sample):
        for k, c in enumerate(xcols):
            X[i, k] = r[c] if not callable(c) else c(r)
        o = len(xcols)
        j = inds.index(r["ind_id"])
        if j > 0:
            X[i, o + j - 1] = 1
        o += len(inds) - 1
        t = years.index(r["year"])
        if t > 0:
            X[i, o + t - 1] = 1
        X[i, -1] = 1
    return X, inds


def ols(sample, ycol, X, inds, nx):
    y = np.array([r[ycol] for r in sample])
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    u = y - X @ b
    N, K = X.shape
    K = np.linalg.matrix_rank(X)
    G = len(inds)
    meat = np.zeros((X.shape[1], X.shape[1]))
    gid = [r["ind_id"] for r in sample]
    for g in inds:
        m = np.array([x == g for x in gid])
        s = X[m].T @ u[m]
        meat += np.outer(s, s)
    V = XtX_inv @ meat @ XtX_inv * (G / (G - 1)) * ((N - 1) / (N - K))
    se = np.sqrt(np.diag(V))
    return b[:nx], se[:nx], N


def zfix(sample, col):
    xs = np.array([r[col] for r in sample])
    return float(xs.mean()), float(xs.std(ddof=1))


RAW = {"bitexpost", "bite13xpost"}


def run(sample, ycol, specs, perm=None, permkeys=(), label=""):
    sample = [r for r in sample if not math.isnan(r[ycol]) and
              all(not math.isnan(r[c]) for _, c in specs)]
    scale = {c: ((0.0, 1.0) if c in RAW else zfix(sample, c)) for _, c in specs}

    def design(rows):
        cols = [(lambda r, c=c: (r[c] - scale[c][0]) / scale[c][1]) for _, c in specs]
        return fe_design(rows, cols)

    X, inds = design(sample)
    b, se, N = ols(sample, ycol, X, inds, len(specs))
    out = {"label": label, "y": ycol, "N": N, "G": len(inds),
           "terms": [n for n, _ in specs],
           "b": b.tolist(), "se": se.tolist(),
           "mean": {c: scale[c][0] for _, c in specs},
           "sd": {c: scale[c][1] for _, c in specs},
           "ymean": float(np.mean([r[ycol] for r in sample]))}
    if perm is not None:
        lookup = {(r["ind_id"], r["year"]): r for r in PANEL}
        yv = np.array([r[ycol] for r in sample])
        exceed = np.zeros(len(specs))
        Xp = X.copy()
        for draw in perm:
            for k, (_, c) in enumerate(specs):
                src = c if c in permkeys else None
                if src is None:
                    continue
                Xp[:, k] = [(lookup[(draw[r["ind_id"]], r["year"])][c] - scale[c][0])
                            / scale[c][1] for r in sample]
            bp = np.linalg.lstsq(Xp, yv, rcond=None)[0][:len(specs)]
            exceed += np.abs(bp) >= np.abs(b) - 1e-12
        out["p_perm"] = (exceed / len(perm)).tolist()
    return out


def show(res):
    print(f"\n  {res['label']}   y = {res['y']} (mean {res['ymean']:.2f})   "
          f"N = {res['N']}, {res['G']} industries")
    for k, t in enumerate(res["terms"]):
        p = res.get("p_perm", [math.nan] * len(res["terms"]))[k]
        print(f"    {t:<24}{res['b'][k]:>9.3f}  (se {res['se'][k]:.3f})"
              f"   perm p = {p:.3f}")


def spearman(x, y):
    def rank(v):
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v))
        r[order] = np.arange(1, len(v) + 1)
        for val_ in np.unique(v):
            m = v == val_
            if m.sum() > 1:
                r[m] = r[m].mean()
        return r
    return float(np.corrcoef(rank(np.asarray(x)), rank(np.asarray(y)))[0, 1])


def perm_draws(ids, n, rng):
    ids = sorted(ids)
    out = []
    for _ in range(n):
        p = rng.permutation(len(ids))
        out.append({ids[i]: ids[p[i]] for i in range(len(ids))})
    return out


PANEL = []


def main():
    global PANEL
    PANEL = build()
    rng = np.random.default_rng(SEED)
    comp = ["gap", "gap65", "ratio", "old", "lnL", "back", "big", "bigsh", "retain"]

    s1 = [r for r in PANEL if r["hrd_era"] == "2" and r["year"] >= 2009]
    ids1 = sorted({r["ind_id"] for r in s1})
    assert len(ids1) == 15 and all(
        not math.isnan(r["gap"]) for r in s1), "S1 must be 15 industries, full composition"
    P1 = perm_draws(ids1, NDRAW, rng)

    ids_b = sorted({r["ind_id"] for r in s1 if not math.isnan(r["bite"])})
    assert len(ids_b) == 14, ids_b
    P2 = perm_draws(ids_b, NDRAW, rng)

    with open(DATA / "perm_draws.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["family", "draw"] + [f"p{k}" for k in range(1, 16)])
        for fam, P, ids in (("comp", P1, ids1), ("bite", P2, ids_b)):
            for d, m in enumerate(P, 1):
                idx = [ids.index(m[i]) + 1 for i in ids]
                w.writerow([fam, d] + idx + [""] * (15 - len(idx)))

    R = {}
    print("=" * 78)
    print("(a) COMPOSITION, NOT SCALE — FY2009-2025, 15 industries, industry + year FE")
    print("    coefficients are percentage points of establishments per SD")
    print("=" * 78)
    for key, y, specs in [
        ("a_gap", "docu", [("gap", "gap")]),
        ("a_lnL", "docu", [("lnL", "lnL")]),
        ("a_old", "docu", [("old", "old")]),
        ("a_all", "docu", [("gap", "gap"), ("lnL", "lnL"), ("old", "old")]),
        ("a_gap_c", "docu_c", [("gap", "gap")]),
        ("a_gap65", "docu", [("gap65", "gap65")]),
        ("a_short", "short", [("gap", "gap")]),
        ("a_prob", "prob", [("gap", "gap")]),
        ("a_rehire", "rehire", [("gap", "gap")]),
        ("a_midcar", "midcar", [("gap", "gap")]),
        ("a_trainsp", "train_sp", [("gap", "gap")]),
        ("a_pojt", "pojt", [("gap", "gap")]),
    ]:
        R[key] = run(s1, y, specs, P1, comp, key)
        show(R[key])

    print("\n  -- (a) with experienced workers per entrant (ratio) --")
    for key, y, specs in [
        ("a2_docu_ratio", "docu", [("ratio", "ratio")]),
        ("a2_docu_both", "docu", [("ratio", "ratio"), ("gap", "gap")]),
        ("a2_docu_ratio_lnL", "docu", [("ratio", "ratio"), ("lnL", "lnL")]),
        ("a2_short_both", "short", [("ratio", "ratio"), ("gap", "gap")]),
        ("a2_prob_both", "prob", [("ratio", "ratio"), ("gap", "gap")]),
    ]:
        R[key] = run(s1, y, specs, P1, comp, key)
        show(R[key])

    for c in ("gap", "ratio"):
        pooled = zfix(s1, c)[1]
        dev = []
        for i in ids1:
            xs = [r[c] for r in s1 if r["ind_id"] == i]
            dev += [x - float(np.mean(xs)) for x in xs]
        within = float(np.std(dev, ddof=1))
        R[f"sd_{c}"] = {"pooled": pooled, "within": within}
        print(f"  {c}: pooled SD {pooled:.3f}, within-industry SD {within:.3f}"
              f"  ({within / pooled:.0%} of pooled)")

    print("\n  -- (a) between industries, FY2009-2025 means --")
    means = {}
    for i in ids1:
        rr = [r for r in s1 if r["ind_id"] == i]
        means[i] = {k: float(np.nanmean([r[k] for r in rr]))
                    for k in ("docu", "docu_c", "short", "prob", "ratio", "gap", "lnL", "old", "big")}
    R["between"] = {}
    for y in ("docu", "short", "prob"):
        for x in ("ratio", "gap", "lnL", "old", "big"):
            xs = np.array([means[i][x] for i in ids1])
            ys = np.array([means[i][y] for i in ids1])
            rho = spearman(xs, ys)
            p = float(np.mean([abs(spearman(xs[[ids1.index(d[i]) for i in ids1]], ys)) >= abs(rho) - 1e-12
                               for d in P1]))
            R["between"][f"{y}~{x}"] = {"rho": rho, "p_perm": p}
            print(f"    rho({y:<5}, {x:<5}) = {rho:+.3f}   perm p = {p:.3f}")
    R["between_means"] = means

    print("\n" + "=" * 78)
    print("(b) BEFORE, NOT AFTER — FY2014-2025 (five-year lag inside JSIC 12)")
    print("=" * 78)
    s1b = [r for r in s1 if r["year"] >= 2014]
    for key, y, specs in [
        ("b_docu", "docu", [("gap (ahead)", "gap"), ("back (realised)", "back")]),
        ("b_short", "short", [("gap (ahead)", "gap"), ("back (realised)", "back")]),
        ("b_docu_back", "docu", [("back (realised)", "back")]),
    ]:
        R[key] = run(s1b, y, specs, P1, comp, key)
        show(R[key])

    print("\n" + "=" * 78)
    print("(c) IN PROPORTION TO REUSE — gap x large-firm share (2009-11 mean)")
    print("=" * 78)
    big_m = float(np.mean([r["big"] for r in s1]))
    for r in PANEL:
        r["gapxbig"] = r["gap"] * (r["big"] - big_m) if not math.isnan(r.get("big", math.nan)) else math.nan
    R["c_docu"] = run(s1, "docu", [("gap", "gap"), ("gap x big", "gapxbig")], P1,
                      comp + ["gapxbig"], "c_docu")
    show(R["c_docu"])
    R["c_big_mean"] = big_m

    size = load("panel_size.csv")
    grad = []
    for y in range(2009, 2026):
        cells = {r["unit"]: fnum(r.get("docu_c")) for r in size
                 if r["dim"] == "est" and int(r["year"]) == y}
        seq = [cells[k] for k in ("e30_49", "e50_99", "e100_299", "e300_999", "e1000p")]
        grad.append((y, seq))
    top_gt_bottom = sum(s[4] > s[0] for _, s in grad)
    mono = sum(all(a <= b for a, b in zip(s, s[1:])) for _, s in grad)
    diff = float(np.mean([s[4] - s[0] for _, s in grad]))
    print(f"\n  documentation (share of establishments taking a measure), 1000+ vs 30-49:")
    for y, s in grad:
        print(f"    FY{y}  " + "  ".join(f"{v:5.1f}" for v in s))
    print(f"  1000+ above 30-49 in {top_gt_bottom}/17 years; fully monotone in {mono}/17;"
          f" mean gap {diff:+.1f} pp")
    R["c_size"] = {"top_gt_bottom": top_gt_bottom, "monotone": mono, "mean_diff": diff}

    print("\n" + "=" * 78)
    print("(d) THE 2013 AMENDMENT — bite x post, FY2009-2019, 14 industries")
    print("=" * 78)
    bites = {r["ind_id"]: (r["bite"], r["bite13"]) for r in s1 if not math.isnan(r["bite"])}
    bm, bs = float(np.mean([v[0] for v in bites.values()])), float(np.std([v[0] for v in bites.values()], ddof=1))
    cm, cs = float(np.mean([v[1] for v in bites.values()])), float(np.std([v[1] for v in bites.values()], ddof=1))
    R["bite_moments"] = {"mean": bm, "sd": bs, "mean13": cm, "sd13": cs,
                         "by_ind": {k: v[0] for k, v in sorted(bites.items())}}
    print(f"  bite: mean {bm:.1f}%, SD {bs:.1f} across 14 industries "
          f"(Jan 2013 alone: {cm:.1f}, SD {cs:.1f})")
    for r in PANEL:
        r["post"] = 1.0 if r["year"] >= 2013 else 0.0
        ok = not math.isnan(r["bite"])
        r["bitez"] = (r["bite"] - bm) / bs if ok else math.nan
        r["bitexpost"] = r["bitez"] * r["post"] if ok else math.nan
        r["bite13xpost"] = (r["bite13"] - cm) / cs * r["post"] if ok else math.nan
    s2 = [r for r in s1 if r["year"] <= 2019 and not math.isnan(r["bite"])]
    routed = {2009, 2010, 2011, 2012, 2013, 2016, 2019, 2022, 2025}
    for key, y, sample in [
        ("d_rehire", "rehire", s2),
        ("d_rehire_routed", "rehire", [r for r in s2 if r["year"] in routed]),
        ("d_retain", "retain", s2),
        ("d_old6064", "s6064", s2),
        ("d_short", "short", s2),
        ("d_docu", "docu", s2),
        ("d_docu_c", "docu_c", s2),
        ("d_prob", "prob", s2),
        ("d_midcar", "midcar", s2),
    ]:
        R[key] = run(sample, y, [("bite x post", "bitexpost")], P2, ["bitexpost"], key)
        show(R[key])
    R["d_rehire_13"] = run(s2, "rehire", [("bite13 x post", "bite13xpost")], P2,
                           ["bite13xpost"], "d_rehire_13")
    show(R["d_rehire_13"])
    R["d_docu_25"] = run([r for r in s1 if not math.isnan(r["bite"])], "docu",
                         [("bite x post", "bitexpost")], P2, ["bitexpost"], "d_docu_25")
    show(R["d_docu_25"])

    print("\n  event study, rehire and docu on bite x year (base FY2012), pp per SD:")
    es = {}
    for y in ("rehire", "docu", "short", "s6064"):
        ss = [r for r in s1 if not math.isnan(r["bite"]) and not math.isnan(r[y])]
        yrs = sorted({r["year"] for r in ss} - {2012})
        cols = [(lambda r, t=t: r["bitez"] * (r["year"] == t)) for t in yrs]
        X, inds = fe_design(ss, cols)
        b, se, _ = ols(ss, y, X, inds, len(cols))
        es[y] = dict(zip(yrs, zip(b.tolist(), se.tolist())))
    print("    year   " + "".join(f"{y:>18}" for y in es))
    for t in range(2009, 2026):
        line = f"    {t}   "
        for y in es:
            if t == 2012:
                line += f"{'base':>18}"
            elif t in es[y]:
                line += f"{es[y][t][0]:>9.2f} ({es[y][t][1]:4.2f})"
            else:
                line += f"{'':>18}"
        print(line)
    R["event"] = {y: {str(t): v for t, v in d.items()} for y, d in es.items()}

    nat = {int(r["year"]): r for r in size if r["dim"] == "total"}
    print("\n  national series (BSWS 産業計; HRD 総数):")
    print("    year   ratio    gap  prob  docu_c  rehire_c  short   midcar_c")
    R["national"] = {}
    for t in range(2006, 2026):
        b = nat[t]
        u30 = sum(fnum(b[f"n_{k}"]) for k in ("u30",))
        ratio = sum(fnum(b[f"n_{k}"]) for k in ("a40_44", "a45_49", "a50_54", "a55_59")) / u30
        gap = (fnum(b["n_a55_59"]) - fnum(b["n_a35_39"])) / u30
        short = fnum(b.get("short"))
        R["national"][t] = {"ratio": ratio, "gap": gap, "prob": fnum(b.get("prob")),
                            "docu_c": fnum(b.get("docu_c")), "rehire_c": fnum(b.get("rehire_c")),
                            "short": short, "midcar_c": fnum(b.get("midcar_c"))}
        d = R["national"][t]
        print(f"    {t}  {ratio:6.3f} {gap:6.3f}  {d['prob']:4.1f}  {d['docu_c']:6.1f}"
              f"  {d['rehire_c']:8.1f}  {short:5.1f}  {d['midcar_c']:8.1f}")

    rr = [fnum(nat[t]["rehire_c"]) for t in sorted(routed)]
    ru = [fnum(nat[t]["rehire_c"]) for t in range(2014, 2026) if t not in routed and t != 2018]
    dr = [fnum(nat[t]["docu_c"]) for t in sorted(routed)]
    du = [fnum(nat[t]["docu_c"]) for t in range(2014, 2026) if t not in routed and t != 2018]
    R["routing"] = {"rehire_routed": float(np.mean(rr)), "rehire_unrouted": float(np.mean(ru)),
                    "docu_routed": float(np.mean(dr)), "docu_unrouted": float(np.mean(du))}
    print(f"\n  ROUTING: rehire_c mean {np.mean(rr):.1f} in years that ask the problem question"
          f" first, {np.mean(ru):.1f} in years that do not; docu_c {np.mean(dr):.1f} vs {np.mean(du):.1f}")

    (DATA / "results.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
    print("\nresults -> data/results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
