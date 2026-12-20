"""Closures at random: the headline cells, the grid in teaching pressure and the plants when the positions that close fall at random
(WWT_CLOSURE=random_noreserve). Writes results/closures_at_random/.

    python solve/closures_random.py [--workers N] [--steps headline,pressure,plants]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ENV = dict(WWT_LAW="stockflow", WWT_CLOSURE="random_noreserve", WWT_OUT="results/closures_at_random",
           WWT_RUNS_RESULTS="closures_at_random/runs", WWT_STOCKFLOW_RESULTS="closures_at_random/stockflow", WWT_JOINT_SCS="0",
           WWT_SCS_MAX_ITERS="200000", PYTHONDONTWRITEBYTECODE="1", PYTHONWARNINGS="ignore", PYTHONUTF8="1",
           OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
os.environ.update(ENV)
PKG = Path(__file__).resolve().parents[1]
for _p in (PKG / "model", PKG / "solve"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
OUT = PKG / "results" / "closures_at_random"
HOURS = (12.0, 12.5, 13.0, 13.5)


def step_headline(workers):
    import pickle
    import numpy as np
    import pandas as pd
    import bench
    import jobpool
    import jobs
    import annual
    assert annual.CLOSURE == "random_noreserve" and bench.OUT.resolve() == OUT.resolve(), (annual.CLOSURE, bench.OUT)
    tasks = []
    for h in HOURS:
        tasks.append((("headline", h), bench.nd("stationary"), h, 20.0, dict(phase="headline", paths=True)))
        tasks.append((("headline_contracting", h), bench.nd("contracting"), h, 20.0, dict(phase="headline", paths=True)))
    out, log, fails = jobpool.pool(jobs.pair_job, tasks, workers, "closures at random")
    assert not fails, fails[:2]
    bad = {k: v for k, v in out.items() if "error" in v}
    assert not bad, {k: v["error"] for k, v in bad.items()}
    pickle.dump(out, open(OUT / "headline_raw.pkl", "wb"))
    jobpool.save_log(OUT / "headline_solver_log.csv", log)

    def four(r):
        W = r["weight"]
        V = {k: dict(lo=r[k]["lo"], hi=r[k]["hi"]) for k in ("V00", "Va0", "V01", "Va1")}
        D, G0, G1, Rg = (jobs.gain(V[x], V[y], W) for x, y in (("V01", "V00"), ("Va0", "V00"), ("Va1", "V01"), ("Va1", "Va0")))
        return dict(G=G0["ce"], D=D["ce"], R=Rg["ce"], share=100 * (G0["value"] - G1["value"]) / D["value"] if D["value"] > 1e-9 else np.nan,
                    status="|".join(r[k]["status"] for k in V))
    rows = []
    for h in HOURS:
        n, o = out[("headline", h)], out[("headline_contracting", h)]
        fn, fo = four(n), four(o)
        for row, col, a, b in (("Cutoff c*", "goods", o["cut"]["lp_dual"], n["cut"]["lp_dual"]),
                               ("Cutoff c*", "months of output", 180 * o["cut"]["lp_dual"], 180 * n["cut"]["lp_dual"]),
                               ("Cutoff c*, bisection", "goods", o["cut"].get("bisection", np.nan), n["cut"].get("bisection", np.nan)),
                               ("Value of recording, c = 0.05", "%", fo["G"], fn["G"]),
                               ("Value of added hours, no records", "%", fo["D"], fn["D"]),
                               ("Value of added hours, records", "%", fo["R"], fn["R"]),
                               ("Share removed", "%", fo["share"], fn["share"]),
                               ("Mean mastery 2025-2069, no records", "% of Q", o["V00"]["mastery_Q_window"], n["V00"]["mastery_Q_window"]),
                               ("Mean mastery 2025-2069, records", "% of Q", o["Va0"]["mastery_Q_window"], n["Va0"]["mastery_Q_window"]),
                               ("Status", "solver", fo["status"], fn["status"])):
            rows.append(dict(table="headline", row=row, hours=h, column=col, contracting=a, stationary=b,
                             difference=(b - a) if isinstance(a, float) and isinstance(b, float) else ""))
    pd.DataFrame(rows).to_csv(OUT / "headline.csv", index=False)


def run_script(args, label):
    t0 = time.time()
    print(f"{label}: {' '.join(args)}", flush=True)
    r = subprocess.run([sys.executable, "-X", "utf8"] + args, cwd=PKG, env=dict(os.environ, **ENV))
    if r.returncode != 0:
        raise RuntimeError(f"{label} exited with {r.returncode}")
    print(f"{label}: done in {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--steps", default="headline,pressure,plants")
    A = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    steps = A.steps.split(",")
    if "headline" in steps:
        step_headline(A.workers)
    if "pressure" in steps:
        run_script(["solve/pressure.py", "--workers", str(A.workers)], "pressure")
    if "plants" in steps:
        run_script(["solve/plants.py", "--islands-only", "--workers", str(A.workers)], "plants")


if __name__ == "__main__":
    main()
