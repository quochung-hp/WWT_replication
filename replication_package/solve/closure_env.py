"""Designs of the cell runs: how positions close (VARIANTS), the four plants (HOURS) and the two continuations after 2070 (CONTS).
Results go to results/benchmark/ unless WWT_CELLS_RESULTS is set."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("WWT_OUT", "results/benchmark/out")
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import stockflow_env  # noqa: E402,F401
from stockflow_env import PKG, END, MONTHS, THETA, H, keep_awake  # noqa: E402,F401

from dataclasses import replace  # noqa: E402

from common import SDesign  # noqa: E402

RESULTS = PKG / "results" / os.environ.get("WWT_CELLS_RESULTS", "benchmark")
VARIANTS = {
    "random": dict(closure="random"),
    "hybrid": dict(closure="random", close_records=False),
    "chosen": dict(closure="chosen"),
    "benchmark": dict(closure="chosen_noreserve"),
    "net": dict(closure="chosen_net"),
    "idle": dict(closure="chosen_idle"),
}
HOURS = (12.0, 12.5, 13.0, 13.5)
CONTS = ("stationary", "contracting")


def sd(cont="stationary", **kw):
    return replace(SDesign(continuation=cont, end=END), **kw)
