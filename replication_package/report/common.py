"""Paths, number formats and readers shared by the programs of report/.

The solver states costs and cutoffs in goods; one good is fifteen years of a skilled position's output, so a value in goods
times MONTHS = 180 is in months of that output.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "benchmark"
RANDOM = ROOT / "results" / "closures_at_random"
UNUSED = ROOT / "results" / "records_held_unused"
INPUTS = ROOT / "data" / "inputs"
RAW = ROOT / "data" / "raw"
GENERATED = ROOT / "manuscript" / "generated"
OUTPUT = ROOT / "output"
LOCATIONS = {'headline.csv': 'out/headline.csv', 'headline_raw.pkl': 'out/headline_raw.pkl', 'pressure.csv': 'out/pressure.csv', 'plants_groups.csv': 'out/plants_groups.csv', 'plants.csv': 'out/plants.csv', 'plants_short_paths.csv': 'out/plants_short_paths.csv', 'plants_pooled.csv': 'out/plants_pooled.csv', 'technology.csv': 'out/technology.csv', 'durability_common.csv': 'out/durability_common.csv', 'durability_lapse.csv': 'out/durability_lapse.csv', 'breakeven.csv': 'out/breakeven.csv', 'faster_writing_aggregate.csv': 'out/faster_writing_aggregate.csv', 'faster_writing.csv': 'out/faster_writing.csv', 'records_timing.csv': 'out/records_timing.csv', 'fstar.csv': 'out/fstar.csv', 'obsolescence.csv': 'out/obsolescence.csv', 'window.csv': 'out/window.csv', 'breakeven_k.csv': 'out/breakeven_k.csv', 'user_cost.csv': 'out/user_cost.csv', 'documentation_breakeven.csv': 'out/documentation_breakeven.csv', 'documentation_fit.csv': 'out/documentation_fit.csv', 'documentation_fast.csv': 'out/documentation_fast.csv', 'cutoff_map.csv': 'out/cutoff_map.csv', 'cost_reading.csv': 'out/cost_reading.csv', 'trainees.csv': 'out/trainees.csv', 'fixed_point.csv': 'out/fixed_point.csv', 'cells/four_plants.csv': 'cell_tables/four_plants.csv', 'cells/breakeven_12h_1month.csv': 'cell_tables/breakeven_12h_1month.csv', 'cells/lp_check.csv': 'cell_tables/lp_check.csv', 'cells/closures_counted.csv': 'cell_tables/closures_counted.csv', 'cells/outlay_12h.csv': 'cell_tables/outlay_12h.csv', 'capped/capped.csv': 'extensions/capped/capped.csv', 'capped/plants_cap_1pct.csv': 'extensions/capped/plants_rbar0.01/islands.csv', 'capped/capped_pooled.csv': 'extensions/capped_pooled.csv', 'seven_types.csv': 'extensions/seven_types.csv', 'theorem_check.csv': 'extensions/theorem_check.csv', 'tools/tools_cells.csv': 'extensions/tools/tools_cells.csv', 'tools/tools_table.csv': 'extensions/tools/tools.csv', 'tools/tools_check.csv': 'extensions/tools/tools_check.csv', 'stationary.csv': 'stockflow/stationary/stationary.csv', 'purchase/cells.csv': 'stockflow/purchase/cells.csv', 'purchase/kstar.csv': 'stockflow/purchase/kstar.csv', 'market_files.csv': 'stockflow/market_files/market_files.csv', 'transition/paths.csv': 'stockflow/transition/paths.csv', 'transition/fixed_prices.csv': 'stockflow/transition/fixed_prices.csv', 'transition/purchase_FL.csv': 'stockflow/transition/purchase_FL.csv', 'horizon/convergence_contracting.csv': 'runs/horizon/convergence_contracting.csv', 'horizon/convergence_stationary.csv': 'runs/horizon/convergence_stationary.csv', 'upkeep.csv': 'upkeep/theory.csv', 'full_coverage.csv': 'full_coverage/full_coverage.csv'}

MONTHS = 180.0          # months of a skilled position's output in one good
BETA = 0.97             # annual discount factor
SIGMA = 0.5             # the training firm's share of a trained worker's returns in the market allocation
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
         11: "eleven", 12: "twelve"}
HOURS = (12.0, 12.5, 13.0, 13.5)   # hours spared per potential mentor at the four plants; 13 is the plant not yet short, 12 the plant already short


# ---------------------------------------------------------------- number formats
def fx(x, d):
    s = f"{float(x):.{d}f}"
    return s[1:] if s.startswith("-") and float(s) == 0 else s


def f0(x):
    return fx(x, 0)


def f1(x):
    return fx(x, 1)


def f2(x):
    return fx(x, 2)


def f3(x):
    return fx(x, 3)


def f4(x):
    return fx(x, 4)


def mo(x):
    """A cost or cutoff in goods, in whole months of output."""
    return f0(MONTHS * float(x))


def pct(x):
    """One decimal below 10, whole numbers from 10."""
    return f1(x) if abs(x) < 10 else f0(x)


def rng_to(a, b, fmt=f1):
    """'a to b'; one number when both ends round to the same."""
    a, b = fmt(a), fmt(b)
    return a if a == b else f"{a} to {b}"


def small2(x):
    """Two decimals; a positive value that rounds to 0.00 is $<0.01$, a value below 1e-6 is 0."""
    if abs(x) < 1e-6:
        return "0"
    s = f2(x)
    return r"$<0.01$" if s == "0.00" and x > 0 else s


def pct_small(x):
    """A percentage: one decimal from 0.1 up, else two significant digits."""
    return f1(x) if x >= 0.1 else (f"{x:.{1 - math.floor(math.log10(x))}f}" if x > 0 else "0")


def sci(x, d=1):
    r"""$a\times10^{b}$; zero as the word."""
    if x == 0:
        return "zero"
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    if round(m, d) >= 10:
        m, e = m / 10, e + 1
    return rf"${m:.{d}f}\times10^{{{e}}}$"


def big(n):
    """An integer with a thin TeX group separator: 8{,}439."""
    return f"{int(n):,}".replace(",", "{,}")


def spans(s):
    """'2025-2039, 2192-2299' -> '2025--39, 2192--99'."""
    out = []
    for p in str(s).split(","):
        a, _, b = p.strip().partition("-")
        out.append(a if not b else (f"{a}--{b[2:]}" if a[:2] == b[:2] else f"{a}--{b}"))
    return ", ".join(out)


def word(x):
    """A whole number from one to twelve in words; otherwise digits."""
    return WORDS.get(int(round(x)), f0(x))


# ---------------------------------------------------------------- readers
def read(name, folder=RESULTS, **kw):
    return pd.read_csv(folder / (LOCATIONS.get(name, name) if folder == RESULTS else name), **kw)


class Cells:
    """The headline cells (headline.csv): one row per table, row label, plant (hours) and column, with the value under the
    stationary and under the contracting continuation of the workforce after 2070."""

    def __init__(self, folder=RESULTS):
        d = pd.read_csv(folder / (LOCATIONS["headline.csv"] if folder == RESULTS else "headline.csv"), dtype={"table": str})
        d["row"] = d["row"].fillna("None")
        self.d = d

    def get(self, table, row, hours, column=None, contracting=False):
        d = self.d
        x = d[(d.table == table) & (d.row == row) & (d.hours == hours)]
        if column is not None:
            x = x[x.column == column]
        v = x["contracting" if contracting else "stationary"].iloc[0]
        try:
            return float(v)
        except ValueError:
            return v

    def cutoff(self, hours, contracting=False):
        """The codification cutoff c*, in goods."""
        return self.get("headline", "Cutoff c*", hours, "goods", contracting)


def plants_row(d, source, s, ic="cov", trunc="truncated"):
    """The row of a table of plants (plants.csv layout) for one sector source and dispersion s."""
    return d[(d.trunc == trunc) & (d.ic == ic) & (d.S0_source == source) & np.isclose(d.s, s)].iloc[0]


# ---------------------------------------------------------------- writing
def write_tex(name, lines, script):
    """Write manuscript/generated/<name>.tex: a header line naming the script, then the lines."""
    GENERATED.mkdir(parents=True, exist_ok=True)
    text = "\n".join([f"% Generated by report/{script}.py - do not edit."] + list(lines)) + "\n"
    (GENERATED / f"{name}.tex").write_text(text, encoding="utf-8", newline="\n")
