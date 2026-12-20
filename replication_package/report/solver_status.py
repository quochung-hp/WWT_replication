"""Counts of the paragraph on numerical accuracy, from the solver logs of the benchmark.

The logs are results/benchmark/logs/*.csv and results/benchmark/cells/*/solver_log.json: one row per problem solved, with
CLARABEL's status and certified bounds and, where the problem was re-solved, SCS's objective and the relative gap.
A solve has reduced accuracy when CLARABEL reports "optimal_inaccurate". SCS confirms it when the two objectives differ by less
than 1e-6 (relative); otherwise the lower and upper bounds confirm it when the log has both. The solves that had neither carry the
bounds of their re-solve with iterative refinement (solve/refine_unconfirmed.py, part a: columns refined_objective, lower_bound,
upper_bound, refined_gap_rel), so none is left without a confirmation; where such a re-solve exists, SCS is compared with the refined
objective. Every other solve with bounds wider than 1e-6 that SCS does not confirm is re-solved the same way (part b): its log carries
the adopted bounds in lower_bound and upper_bound, and the bounds first logged in lower_bound_before and upper_bound_before.
The solves behind the welfare values of the durability reading have a log of their own, DURABILITY_WELFARE_LOG (written by
solve/extensions.py documentation), which is outside these counts, as the paragraph says. solve/durability_shift.py reads it: the
number of those solves, the number of reduced accuracy, and whether shifting each of these by the gap between its primal and dual
objectives changes a printed value (DURABILITY_SHIFT).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import RESULTS, big, sci

COST_READING_LOG = "cost_reading_nodes_solver_log.csv"
TECHNOLOGY_LOG = "technology_solver_log.csv"
DURABILITY_WELFARE_LOG = "documentation_welfare_solver_log.csv"
DURABILITY_SHIFT = RESULTS / "out" / "durability_shift.json"


def logs():
    found = [(f.name, pd.read_csv(f, low_memory=False)) for f in sorted(RESULTS.rglob("*solver_log*.csv"))]
    found += [(f.name, pd.DataFrame(json.loads(f.read_text(encoding="utf-8")))) for f in sorted(RESULTS.rglob("solver_log.json"))]
    return found


def durability_welfare(found):
    """The number of solves behind the welfare values of the durability reading and the number of reduced accuracy."""
    d = json.loads(DURABILITY_SHIFT.read_text(encoding="utf-8"))
    log = next(x for name, x in found if name == DURABILITY_WELFARE_LOG)
    assert d["n_solves"] == len(log) and d["n_reduced"] == int((log.status == "optimal_inaccurate").sum()), "the check is not of this log"
    if not d["digits_unchanged"]:
        raise RuntimeError("shifting the solves of reduced accuracy by their gaps changes a printed value (durability_shift.json)")
    return dict(NZDurN=big(d["n_solves"]), NZDurInacc=big(d["n_reduced"]))


def solver_status():
    found = logs()
    A = pd.concat([d.assign(_log=name) for name, d in found if name != DURABILITY_WELFARE_LOG], ignore_index=True)

    def num(c):
        return pd.to_numeric(A[c], errors="coerce") if c in A else pd.Series(np.nan, index=A.index)
    gap, lb, ub = num("gap_rel"), num("lower_bound"), num("upper_bound")
    gap2 = gap.where(num("refined_gap_rel").isna(), num("refined_gap_rel"))
    inacc = A.status.astype(str) == "optimal_inaccurate"
    rest = inacc & ~(gap < 1e-6)
    bounds = rest & np.isfinite(lb) & np.isfinite(ub)
    neither = rest & ~bounds
    if neither.any():
        raise RuntimeError(f"{int(neither.sum())} solves of reduced accuracy have neither confirmation (for instance in {COST_READING_LOG}), but "
                           "the paper says every one is confirmed: run solve/refine_unconfirmed.py")
    resolved = bounds & num("refined_objective").notna()
    width = (ub - lb) / lb.abs()
    once = gap.isna() & (A._log == TECHNOLOGY_LOG)              # the map of cutoffs, solved with CLARABEL alone
    return dict(NZProblemsAllSF=big(len(A)), NZSolverDiffN=big((gap2 > 1e-6).sum()), NZTwiceN=big(gap.notna().sum()),
                NZInaccN=big(inacc.sum()), NZInaccSCS=big((inacc & (gap < 1e-6)).sum()), NZInaccBounds=big(bounds.sum()),
                NZInaccResolved=big(resolved.sum()), NZInaccWidest=sci(float(width[bounds].max())),
                NZOnceWidestMap=sci(float(width[once].max())), **durability_welfare(found))
