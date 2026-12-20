"""Designs of the annual application, the logged solve (CLARABEL with SCS as a second solver), tolerances and CSV helpers.
"""
from __future__ import annotations

import csv
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(1, str(ROOT / "model"))

import numpy as np
import annual
from gmodel import Planner, SCS_TOL

RESULTS = ROOT / "results" / os.environ.get("WWT_RUNS_RESULTS", "benchmark/runs")
SCS_TOL["max_iters"] = int(os.environ.get("WWT_SCS_MAX_ITERS", 200_000))
CUT_TOL = 1e-5
REL_GAP_TOL = 1e-6
REC_TOL = 1e-5
G_REC_TOL = 1e-7
GAIN_TOL = 1e-10
BRACKET = 1e-3


@dataclass(frozen=True)
class XDesign(annual.Design):
    half: float = 50
    continuation: str = "none"
    no_decay: bool = False
    nu_off: bool = False
    dK_off: bool = False
    disc_extra: float = 1.0


@dataclass(frozen=True)
class NDesign(XDesign):
    half: float = math.inf
    no_decay: bool = True


@dataclass(frozen=True)
class SDesign(NDesign):
    law: str | None = None
    successor: str | None = None
    close_records: bool | None = None
    mu_rule: str | None = None
    buy_k: float = 0.0
    closure: str | None = None
    rbar: float = 0.0


LOG_FIELDS = ["phase", "problem", "model", "T", "c", "records", "objective", "lower_bound", "upper_bound",
              "status", "iterations", "runtime_s", "second_solver", "second_objective", "second_status",
              "second_iterations", "second_runtime_s", "gap_abs", "gap_rel", "gap_lower_bound", "max_violation",
              "second_max_violation", "reconstructed_residual", "stock_balance", "flag"]


def solve_logged(P, c, records, label, phase, model, fix_r=None, supply_bill=None, scs=True):
    t0 = time.time()
    a = P.solve(c, records, supply_bill=supply_bill, fix_r=fix_r)
    ta = time.time() - t0
    row = dict(phase=phase, problem=label, model=model, T=P.t, c=c, records=bool(records or fix_r is not None),
               objective=a["obj"], lower_bound=a["lo"], upper_bound=a["hi"], status=a["status"],
               iterations=a["iters"], runtime_s=ta, max_violation=a["raw_violation"],
               reconstructed_residual=a["residual"], stock_balance=a["balance"], flag="")
    if scs:
        t0 = time.time()
        try:
            b = P.solve(c, records, supply_bill=supply_bill, fix_r=fix_r, solver="SCS")
            gap = abs(b["obj"] - a["obj"])
            row.update(second_solver="SCS", second_objective=b["obj"], second_status=b["status"],
                       second_iterations=b["iters"], second_runtime_s=time.time() - t0, gap_abs=gap,
                       gap_rel=gap / max(abs(a["obj"]), 1e-12), gap_lower_bound=abs(b["lo"] - a["lo"]),
                       second_max_violation=b["raw_violation"])
        except Exception as exc:
            row.update(second_solver="SCS", second_status=f"failed: {exc!r}"[:200], second_runtime_s=time.time() - t0)
    if a["status"] != "optimal":
        ok = scs and isinstance(row.get("gap_rel"), float) and row["gap_rel"] < REL_GAP_TOL
        row["flag"] = ("CLARABEL optimal_inaccurate; accepted, SCS agrees within 1e-6" if ok else
                       "CLARABEL optimal_inaccurate WITHOUT SCS agreement within 1e-6")
    return a, row


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def bisect(test, hi=3.0, tol=CUT_TOL, cap=1e4):
    if not test(0.0):
        return 0.0, 1
    n = 1
    while test(hi):
        n += 1
        hi *= 2
        if hi > cap:
            return math.inf, n
    lo = 0.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        n += 1
        lo, hi = (mid, hi) if test(mid) else (lo, mid)
    return 0.5 * (lo + hi), n


def numbers_row(id_, description, value, bound, script, location, old):
    return dict(id=id_, description=description, value=value, bound=bound, script=script,
                manuscript_location=location, value_28nov=old)


NUMBERS_FIELDS = ["id", "description", "value", "bound", "script", "manuscript_location", "value_28nov"]
