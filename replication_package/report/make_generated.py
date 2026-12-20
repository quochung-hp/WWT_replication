"""Write every file of manuscript/generated/ from the saved results and the inputs (nothing is solved):

    python report/make_generated.py

    numbers_demography.tex                     report/demography.py (also output/demography.json)
    numbers_benchmark.tex                      report/benchmark_numbers.py
    *_rows.tex                                 report/table_rows.py
    fig_*.tex                                  report/figures.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import benchmark_numbers  # noqa: E402
import demography  # noqa: E402
import figures  # noqa: E402
import table_rows  # noqa: E402
from common import GENERATED  # noqa: E402


def main():
    demography.main()
    benchmark_numbers.main()
    table_rows.main()
    figures.main()
    print(f"{len(list(GENERATED.glob('*.tex')))} files in {GENERATED}")


if __name__ == "__main__":
    main()
