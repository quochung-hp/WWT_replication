"""Seven plant types solved together and one at a time (results/benchmark/extensions/seven_types.csv).
"""
import batch_env
import argparse
from dataclasses import replace

import numpy as np
import pandas as pd

import plants
import bench
import jobs
from closure_env import sd
from batch_env import OUTD, S2, WIDTH, refine, pool

CELLS = [(nm, S0, s) for nm, S0 in plants.S0S.items() for s in (0.1, 0.2, 0.3)]


def build(h, share0):
    d = sd("stationary", closure="chosen_noreserve")
    P, years, pop = jobs.build(d, h)
    if share0 != 1.0:
        P.U0 = P.U0 * share0
        P._matrix()
        P._caps()
    return P, d


def job(task):
    key, h, share0 = task
    try:
        P0, d = build(h, share0)
        P1, _ = build(bench.E1H, share0)
        res, notes = {}, {}
        for name, P, rec in (("V00", P0, False), ("Va0", P0, True), ("V01", P1, False), ("Va1", P1, True)):
            c = d.c if rec else 0.0
            r = P.solve(c, rec)
            if r["hi"] - r["lo"] > WIDTH:
                r = refine(P, c, rec, r)
                notes[name] = r["refined"]
            res[name] = dict(lo=r["lo"], hi=r["hi"], status=r["status"])
        return key, dict(res=res, weight=float(np.sum(P0.weight)), notes=notes), []
    except Exception as exc:
        import traceback
        return key, dict(error=repr(exc), tb=traceback.format_exc()), []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    A = ap.parse_args()
    tasks, meta = [], {}
    for nm, S0, s in CELLS:
        Pi, hs = plants.type_points(plants.Dist(S0, s, "truncated"))
        for j, (p, h) in enumerate(zip(Pi, hs)):
            key = (nm, s, j)
            meta[key] = (float(p), float(h))
            tasks.append((key, float(h), min(1.0, 1.0 / float(p))))
    out, _, fails = pool(job, tasks, A.workers, "seven types")
    assert not fails, fails
    rows = []
    for key, r in out.items():
        nm, s, j = key
        V = r["res"]
        D, G0, G1 = (jobs.gain(V[x], V[y], r["weight"]) for x, y in (("V01", "V00"), ("Va0", "V00"), ("Va1", "V01")))
        rows.append(dict(S0_source=nm, s=s, type=j + 1, Pi=meta[key][0], hours=meta[key][1], G_value=G0["value"], D_value=D["value"],
                         G1_value=G1["value"], G=G0["ce"], weight=r["weight"], status="|".join(V[k]["status"] for k in V),
                         width_max=max(V[k]["hi"] - V[k]["lo"] for k in V), refined="; ".join(f"{k}: {v}" for k, v in r["notes"].items())))
    T = pd.DataFrame(rows).sort_values(["S0_source", "s", "type"])
    T.to_csv(S2 / "seven_types.csv", index=False)
    J = pd.read_csv(OUTD / "plants_joint.csv")
    C = pd.read_csv(OUTD / "plants_pooled.csv")
    summ = []
    for (nm, s), g in T.groupby(["S0_source", "s"]):
        W = float(g.weight.iloc[0])
        S0 = plants.S0S[nm]
        jj = J[(J.trunc == "truncated") & (J.ic == "cov") & np.isclose(J.S0, S0) & np.isclose(J.s, s)].iloc[0]
        cc = C[(C.trunc == "truncated") & (C.ic == "cov") & np.isclose(C.S0, S0) & np.isclose(C.s, s)].iloc[0]
        seven = bench.ce(g.G_value.mean(), W)
        D7, G17 = g.D_value.mean(), g.G1_value.mean()
        summ.append(dict(S0_source=nm, s=s, seven_one_at_a_time=seven, joint=float(jj.G), interpolated_mean_of_islands=float(cc.G_mean_of_islands),
                         joint_vs_seven_pct=100 * (float(jj.G) / seven - 1), share_removed_seven=100 * (g.G_value.mean() - G17) / D7,
                         share_removed_joint=float(jj.share_removed), width_max=float(g.width_max.max())))
    S = pd.DataFrame(summ)
    S.to_csv(S2 / "seven_types.csv", index=False)
    pd.set_option("display.width", 200)
    print(S.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("largest |joint/seven - 1|, percent:", float(S.joint_vs_seven_pct.abs().max()))


if __name__ == "__main__":
    main()
