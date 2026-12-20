"""The plants started at full coverage instead of at coverage 1/Psi, and the pooled firm.

    python solve/full_coverage.py pooled [--workers N]   the pooled firm of each distribution of plants (solves)
    python solve/full_coverage.py tables                 results/benchmark/full_coverage/full_coverage.csv from saved results
"""
import os
import sys

os.environ.setdefault("WWT_CLOSURE", "chosen_noreserve")
import closure_env  # noqa: E402,F401
import argparse  # noqa: E402
import pickle  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from closure_env import RESULTS, keep_awake  # noqa: E402
import bench  # noqa: E402

OUT_CH = bench.OUT
FC = RESULTS / "full_coverage"
MFG = 0.844 * 0.640


def pooled(workers):
    import plants
    import jobpool
    cases = [(S0, s, "truncated", ic) for S0 in plants.S0S.values() for ic in ("cov", "full") for s in (0.1, 0.2, 0.3)]
    tasks = [(("pooled",) + c, *c) for c in cases]
    t0 = time.time()
    out, log, fails = jobpool.pool(plants.pooled_job, tasks, workers, "full_coverage pooled")
    pickle.dump(dict(out=out, fails=fails), open(OUT_CH / "plants_pooled_run.pkl", "wb"))
    jobpool.save_log(OUT_CH / "plants_pooled_solver_log.csv", log)
    pd.DataFrame([r for r in out.values()]).to_csv(OUT_CH / "plants_pooled_run.csv", index=False)
    print(f"pooled: {len(out)} cases, {len(fails)} failed, {time.time() - t0:.0f} s", flush=True)
    return not fails


def tables():
    FC.mkdir(parents=True, exist_ok=True)
    isl = pd.read_csv(OUT_CH / "plants.csv")
    ps = pd.read_csv(OUT_CH / "plants_short_paths.csv")
    pl = pd.read_csv(OUT_CH / "plants_pooled_run.csv") if (OUT_CH / "plants_pooled_run.csv").exists() else None
    rows = []
    for src, S0 in {"manufacturing": MFG, "all industries": 0.477}.items():
        for ic in ("cov", "full"):
            for s in (0.1, 0.2, 0.3):
                a = isl[(isl.trunc == "truncated") & (isl.ic == ic) & (isl.S0_source == src) & np.isclose(isl.s, s)].iloc[0]
                sh = ps[(ps.trunc == "truncated") & (ps.ic == ic) & (ps.S0_source == src) & np.isclose(ps.s, s) & (ps.year == 2040)].share_short.iloc[0]
                pg = np.nan
                if pl is not None:
                    x = pl[(pl.trunc == "truncated") & (pl.ic == ic) & np.isclose(pl.S0, S0) & np.isclose(pl.s, s)]
                    pg = float(x.G_pooled_own.iloc[0]) if len(x) else np.nan
                rows.append(dict(sector=src, start=("1/Psi" if ic == "cov" else "full coverage"), s=s, short_2025=100 * a.share_short_2025,
                                 short_later=100 * a.share_short_later, never=100 * a.share_never_short, short_2040=100 * sh, G=a.G, D=a.D, R=a.R,
                                 share_removed=a.share_removed, pooled_G=pg, mastery_no=a.mastery_no, mastery_rec=a.mastery_rec))
    pd.DataFrame(rows).to_csv(FC / "full_coverage.csv", index=False)
    print(f"written {FC / 'full_coverage.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["pooled", "tables"])
    ap.add_argument("--workers", type=int, default=6)
    A = ap.parse_args()
    if A.part == "pooled":
        keep_awake()
        sys.exit(0 if pooled(A.workers) else 1)
    tables()


if __name__ == "__main__":
    main()
