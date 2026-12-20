"""The cutoff formula at three sets of supporting prices (checks/out/three_sets_by_date.csv).

    python checks/three_price_sets.py
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
for k, v in dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONHASHSEED="0", PYTHONWARNINGS="ignore").items():
    os.environ.setdefault(k, v)
sys.path.insert(0, str(PKG / "solve"))
os.chdir(PKG / "solve")
import batch_env
import numpy as np
import pandas as pd

import jobs
from closure_env import sd, MONTHS, HOURS, CONTS


def cell(task):
    cont, h = task
    P, years, _ = jobs.build(sd(cont, closure="chosen_idle"), h)
    b = P.solve(0.0, False)
    lam, wage = np.asarray(b["lam"], float), np.asarray(b["trace"]["F_L"], float)
    g = P.gradients(lam, wage)[1]
    c, _ = P.cutoff(g, lam)
    sets = {"clarabel": np.maximum(0, np.asarray(b["cap_duals"], float)),
            "lp_own": P.last_cutoff_multipliers[:P.nrb * P.t] * np.tile(lam, P.nrb),
            "highs_vertex": np.maximum(0, -P.tangent(g, "none")[0].ineqlin.marginals)}
    disp = lam * (P.s * wage * P.k + P.xibar)
    out = pd.DataFrame(dict(continuation=cont, hours=h, year=np.asarray(years, int), lessons=np.asarray(b["trace"]["y"], float)))
    for tag, d in sets.items():
        out[f"gt_{tag}"] = (np.maximum(d[P.rows["mentor"]], 0) + disp) / lam
        out[f"iota_{tag}"] = d[P.rows["positions"]] / lam
    G = out[[f"gt_{t}" for t in sets]].to_numpy()
    I = out[[f"iota_{t}" for t in sets]].to_numpy()
    out["gt_rel_range"] = (G.max(1) - G.min(1)) / np.maximum(np.abs(G).max(1), 1e-300)
    out["gt_rel_range_vertex_lp"] = np.abs(out.gt_highs_vertex - out.gt_lp_own) / np.maximum(np.abs(out.gt_lp_own), 1e-300)
    out["iota_range"] = I.max(1) - I.min(1)
    return out, MONTHS * c


def main():
    tasks = [(c, h) for c in CONTS for h in HOURS]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(cell, tasks))
    df = pd.concat([r[0] for r in res], ignore_index=True)
    outd = PKG / "checks" / "out"
    outd.mkdir(parents=True, exist_ok=True)
    df.to_csv(outd / "three_sets_by_date.csv", index=False)
    print("Three sets of supporting prices (CLARABEL duals, multiplier LP, HiGHS vertex), date by date\n")
    for (cont, h), (x, cm) in zip(tasks, res):
        pre = x[x.year < 2156]
        worst = pre.loc[pre.gt_rel_range.idxmax()]
        wv = pre.loc[pre.gt_rel_range_vertex_lp.idxmax()]
        iota_years = pre[pre.iota_range > 1e-9].year
        print(f"{cont:11} {h:4g} h  c* {cm:8.3f} months | before 2156: mentor price, largest relative range over the three sets "
              f"{worst.gt_rel_range:.2e} ({int(worst.year)}), vertex vs LP {wv.gt_rel_range_vertex_lp:.1e}; "
              f"years > 1e-6: {int((pre.gt_rel_range > 1e-6).sum())}; position price differs (> 1e-9 goods) in {len(iota_years)} years"
              + (f" ({iota_years.min()}-{iota_years.max()}, largest {pre.iota_range.max():.2e})" if len(iota_years) else ""))


if __name__ == "__main__":
    main()
