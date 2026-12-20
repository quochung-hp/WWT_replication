"""The table of recording tools: the plant already short and the reference plant, records that never date or have a half-life of 20
or 10 years, at the reference preparation time and cost and with either or both halved. Writes results/benchmark/extensions/tools/.

    python solve/tools.py [--workers N]
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / "solve"))
import batch_env  # noqa: E402,F401

OUTDIR = PKG / "results" / "benchmark" / "extensions" / "tools"
HOURS = (12.0, 13.0)
HALF = (math.inf, 20.0, 10.0)
A_ = (0.5, 0.25)
C_ = (0.05, 0.025)
VARIANT = {(0.5, 0.05): "reference", (0.25, 0.05): "half expert time", (0.5, 0.025): "half goods cost", (0.25, 0.025): "both halved"}
PLANT = {12.0: "already short", 13.0: "reference plant"}


def job(task):
    import faster_writing as im
    h, half = task
    t0 = time.time()
    rows, logs = im.values("stationary", h, half, "common", A_, C_, f"tools|{h:g}|{half:g}")
    return task, rows, logs, time.time() - t0


def main():
    import multiprocessing as mp

    import numpy as np
    import pandas as pd
    import annual
    import jobpool
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    A = ap.parse_args()
    assert annual.CLOSURE == "chosen_noreserve", annual.CLOSURE
    OUTDIR.mkdir(parents=True, exist_ok=True)
    tasks = [(h, hl) for h in HOURS for hl in HALF]
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(A.workers, len(tasks))) as pool:
        res = pool.map(job, tasks)
    rows = [r for _, rr, _, _ in res for r in rr]
    logs = [l for _, _, ll, _ in res for l in ll]
    jobpool.save_log(OUTDIR / "tools_solver_log.csv", logs)
    d = pd.DataFrame(rows)
    d.insert(0, "variant", [VARIANT[(a, c)] for a, c in zip(d.theta_R, d.c)])
    d.insert(0, "plant", d.hours.map(PLANT))
    d.to_csv(OUTDIR / "tools_cells.csv", index=False)
    s = pd.read_csv(PKG / "results" / "benchmark" / "out" / "faster_writing.csv")
    s = s[(s.continuation == "stationary") & (s["mode"] == "common")]
    key = ["hours", "half_life", "theta_R", "c"]
    m = d.merge(s, on=key, suffixes=("", "_saved"))
    assert len(m) == len(d) == 24, (len(m), len(d))
    chk = m[key].copy()
    for col in ("cstar_months", "G", "D", "R", "share_removed"):
        chk[f"{col}_diff"] = (m[col] - m[f"{col}_saved"]).abs()
    chk.to_csv(OUTDIR / "tools_check.csv", index=False)
    T = []
    for h in HOURS:
        for hl in HALF:
            row = dict(plant=PLANT[h], hours=h, half_life="nothing dates" if math.isinf(hl) else f"{hl:g} years")
            for (a, c), v in VARIANT.items():
                x = d[(d.hours == h) & (d.half_life == hl) & np.isclose(d.theta_R, a) & np.isclose(d.c, c)].iloc[0]
                row[f"cstar_months | {v}"] = x.cstar_months
                row[f"share_removed | {v}"] = x.share_removed
                row[f"G | {v}"] = x.G
            T.append(row)
    pd.DataFrame(T).to_csv(OUTDIR / "tools.csv", index=False)
    print(f"tools table: {len(d)} cells, {len(logs)} solves, {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
