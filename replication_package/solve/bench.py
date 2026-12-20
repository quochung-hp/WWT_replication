"""Shared set-up of the benchmark's computations: paths, the solver library on the path, design helpers and constants.

Results go to results/benchmark/out/ unless WWT_OUT names another folder (relative to the package root, or absolute).
The law of motion is read from WWT_LAW (the stock-flow law unless it is set).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("WWT_SCS_MAX_ITERS", "200000")
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
OUT = PKG / os.environ.get("WWT_OUT", "results/benchmark/out")
GEN = PKG / "output"
LAW = os.environ.get("WWT_LAW", "stockflow")
for _p in (PKG / "model", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import qdldl_placeholder  # noqa: E402

QDLDL_PLACEHOLDER = qdldl_placeholder.install()

import numpy as np  # noqa: E402,F401
import pandas as pd  # noqa: E402,F401
from dataclasses import replace  # noqa: E402

from common import NDesign, XDesign, LOG_FIELDS, solve_logged, write_csv, RESULTS as RUNS  # noqa: E402,F401
import annual  # noqa: E402,F401
from annual import THETA, ce  # noqa: E402,F401
import annual_design as an  # noqa: E402
import jobs  # noqa: E402,F401

END = 2300
E1H = 20.0
REQ_2025_PRINTED = 12.35
MONTHS = 180.0


def nd(cont="stationary", **kw):
    return replace(NDesign(continuation=cont, end=END), **kw)


def required_2025():
    """Required hours per potential mentor in 2025, unrounded."""
    P, _, _ = an.build(nd("contracting"), 13.0)
    return float(13.0 * P.m[0] * P.cover[0] / P.E[0])
