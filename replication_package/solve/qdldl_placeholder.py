"""Lets cvxpy load where the qdldl library cannot be loaded; the solvers used here (CLARABEL, SCS, HiGHS) do not need it.
"""
import importlib
import sys
import types

ACTIVE = False


class _Unavailable(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        raise RuntimeError(f"qdldl.{name} was requested, but qdldl could not be loaded (see qdldl_placeholder.py)")


def install():
    global ACTIVE
    try:
        importlib.import_module("qdldl")
    except ModuleNotFoundError:
        raise
    except ImportError:
        sys.modules["qdldl"] = _Unavailable("qdldl", "placeholder: qdldl could not be loaded")
        ACTIVE = True
    return ACTIVE
