"""Re-solve the saved results of results/ (several hours; run it in a copy of the package, it overwrites results/).

    python run_solve.py --list               the steps, in order
    python run_solve.py [--workers N]        every step
    python run_solve.py --from STEP          from one step on;  --only STEP  one step
    python run_solve.py --smoke              one small cell into scratch/, to check the installation (a few minutes)

Each step is one program of solve/ (the solver library is model/). The environment of every step is solve/batch_env.py's BASE_ENV:
the stock-flow law, positions closed by the firm, records always in use, one BLAS thread per process. The convex programs are solved
with CLARABEL and re-solved with SCS; about 0.3 GB of memory per worker.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE_ENV = dict(WWT_LAW="stockflow", WWT_CLOSURE="chosen_noreserve", WWT_OUT="results/benchmark/out", WWT_RUNS_RESULTS="benchmark/runs",
                WWT_STOCKFLOW_RESULTS="benchmark/stockflow", WWT_CELLS_RESULTS="benchmark", WWT_JOINT_SCS="0", WWT_SCS_MAX_ITERS="200000",
                PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", PYTHONUTF8="1", PYTHONWARNINGS="ignore", OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


def steps(w):
    W = ["--workers", str(w)]
    return [
        ("pressure", ["solve/pressure.py"] + W),
        ("plants_islands", ["solve/plants.py", "--islands-only"] + W),
        ("full_coverage_pooled", ["solve/full_coverage.py", "pooled", "--workers", str(min(w, 6))]),
        ("cells", ["solve/cells.py"] + W),
        ("headline", ["solve/headline.py", "--part", "a"] + W),
        ("headline_table", ["solve/headline_table.py"]),
        ("plants", ["solve/plants.py"] + W),
        ("technology", ["solve/technology.py"] + W),
        ("technology_trainees", ["solve/technology_trainees.py"] + W),
        ("plants_extra", ["solve/plants_extra.py"]),
        ("durability_common", ["solve/durability.py", "--part", "a"] + W),
        ("durability_lapse", ["solve/durability.py", "--part", "b"] + W),
        ("durability_control", ["solve/durability_control.py"]),
        ("breakeven", ["solve/durability.py", "--part", "c"] + W),
        ("purchase", ["solve/purchase.py"] + W),
        ("cutoff_map", ["solve/extensions.py", "cutoff_map"] + W),
        ("trainees", ["solve/extensions.py", "trainees"] + W),
        ("fixed_point", ["solve/extensions.py", "fixed_point"] + W),
        ("cost_reading", ["solve/extensions.py", "cost_reading"] + W),
        ("cost_reading_post", ["solve/extensions_post.py", "cost_reading"]),
        ("records_timing", ["solve/extensions.py", "records_timing"] + W),
        ("fstar", ["solve/extensions.py", "fstar"] + W),
        ("obsolescence", ["solve/extensions.py", "obsolescence"] + W),
        ("window", ["solve/extensions.py", "window"] + W),
        ("breakeven_k", ["solve/extensions.py", "breakeven_k"] + W),
        ("user_cost", ["solve/extensions.py", "user_cost"] + W),
        ("documentation", ["solve/extensions.py", "documentation"] + W),
        ("documentation_post", ["solve/extensions_post.py", "documentation"]),
        ("transition", ["solve/transition.py", "transition", "refproblem"] + W),
        ("transition_paths", ["solve/transition_paths.py"]),
        ("headline_extra", ["solve/headline_extra.py"] + W),
        ("headline_table_extra", ["solve/headline_table.py"]),
        ("pressure_extra", ["solve/pressure_extra.py"] + W),
        ("plants_islands_extra", ["solve/plants.py", "--islands-only"] + W),
        ("plants_extra_tables", ["solve/plants_extra.py"]),
        ("full_coverage_tables", ["solve/full_coverage.py", "tables"]),
        ("seven_types", ["solve/seven_types.py"] + W),
        ("capped_pooled", ["solve/capped_pooled.py"] + W),
        ("theorem_check", ["solve/theorem_check.py"] + W),
        ("market_files", ["solve/market_files.py", "--market-only"] + W),
        ("faster_writing", ["solve/faster_writing.py"] + W),
        ("faster_writing_refine", ["solve/faster_writing_refine.py"] + W),
        ("horizon", ["solve/horizon.py"] + W),
        ("timing", ["solve/timing.py"] + W),
        ("capped", ["solve/capped.py"] + W),
        ("tools", ["solve/tools.py"] + W),
        ("refine_unconfirmed", ["solve/refine_unconfirmed.py"] + W),   # bounds of the solves SCS does not confirm, refined
        ("durability_shift", ["solve/durability_shift.py"] + W),       # the welfare values of the durability reading against the gaps of their solves
        ("stationary", ["solve/stationary.py"]),
        ("idle_cells", ["solve/cells.py", "--only", "idle", "--out", "results/benchmark/extensions/idle"] + W),
        ("idle_relay", ["solve/idle_relay.py", "--workers", str(min(w, 2))]),
        ("upkeep", ["solve/upkeep.py"]),
        ("cell_tables", ["solve/cell_tables.py"]),
        ("contraction", ["solve/contraction.py"]),
        ("closures_random", ["solve/closures_random.py"] + W),
        ("records_unused", ["solve/records_unused.py"] + W),
        ("records_unused_compare", ["solve/records_unused_compare.py"]),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(2, min(7, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--from", dest="start")
    ap.add_argument("--only")
    ap.add_argument("--smoke", action="store_true")
    A = ap.parse_args()
    env = dict(os.environ, **BASE_ENV)
    if A.smoke:
        return subprocess.run([sys.executable, "solve/cells.py", "--smoke", "--out", "scratch"], cwd=HERE, env=env).returncode
    S = steps(A.workers)
    if A.list:
        for i, (name, args) in enumerate(S, 1):
            print(f"{i:2d}. {name:24s} python {' '.join(args)}")
        return 0
    names = [n for n, _ in S]
    if A.only:
        S = [s for s in S if s[0] == A.only]
    elif A.start:
        S = S[names.index(A.start):]
    for name, args in S:
        t0 = time.time()
        print(f"--> {name}: python {' '.join(args)}", flush=True)
        r = subprocess.run([sys.executable, *args], cwd=HERE, env=env)
        if r.returncode:
            print(f"FAILED: {name} (exit {r.returncode})")
            return 1
        print(f"    done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
