"""Environment of the stock-flow computations: the law of motion, one BLAS thread per process, the solver library on the path,
and constants shared by the scripts of this folder. Results go to results/benchmark/stockflow/ unless WWT_STOCKFLOW_RESULTS is set."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("WWT_LAW", "stockflow")
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("WWT_SCS_MAX_ITERS", "200000")
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
RESULTS = PKG / "results" / os.environ.get("WWT_STOCKFLOW_RESULTS", "benchmark/stockflow")
for _p in (PKG / "model", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dataclasses import replace  # noqa: E402

from common import SDesign  # noqa: E402

END = 2300
THETA, H = 200.0, 1800.0
MONTHS = 180.0


def sd(cont="stationary", **kw):
    return replace(SDesign(continuation=cont, end=END), **kw)


def keep_awake():
    """Keep a Windows machine awake while a long run is in progress."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
