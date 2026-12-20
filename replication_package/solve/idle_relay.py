"""The generational relay when records may sit idle (WWT_CLOSURE=chosen_idle): model/relay_runs.py on the general solver, written to
results/benchmark/extensions/idle/relay_<closure>/.

    python solve/idle_relay.py [--closure chosen_idle] [--workers N]
"""
import argparse
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--closure", default="chosen_idle", choices=("chosen_idle", "chosen_noreserve"))
ap.add_argument("--workers", type=int, default=2)
A = ap.parse_args()
os.environ["WWT_LAW"] = "stockflow"
os.environ["WWT_CLOSURE"] = A.closure
sys.argv = [sys.argv[0], "--workers", str(A.workers)]

from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stockflow_env  # noqa: E402,F401

import gmodel  # noqa: E402
import relay_runs  # noqa: E402

OUT = HERE.parent / "results" / "benchmark" / "extensions" / "idle" / f"relay_{A.closure}"


def main():
    assert gmodel.DEFAULT_LAW == "stockflow" and gmodel.ENV_CLOSURE == A.closure
    OUT.mkdir(parents=True, exist_ok=True)
    relay_runs.OUT = OUT
    relay_runs.main()


if __name__ == "__main__":
    main()
