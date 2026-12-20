"""Coordinates of the four figures of the benchmark, written into the layouts of report/templates.py:

    fig_cutoff_k          the codification cutoff against a record's preparation time chi, at the two plants
    fig_transition        the transition with and without records, 2025-2100, at the two plants
    fig_pressure_curves   the cutoff, the value of recording and the share removed against teaching pressure in 2025
    fig_breakeven         break-even half-lives of a record that needs upkeep, against its cost, for the planner and the market

Every plotted value comes from a saved result; nothing is smoothed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import templates
from common import MONTHS, read, write_tex

UPKEEP = "b"                     # break-even runs in which records need upkeep


def g(x, n):
    """x to n significant digits, as pgfplots reads it."""
    s = f"{float(x):.{n}g}"
    return f"{float(s):.10g}" if "e" in s and abs(float(s)) >= 1 else s


def co(xs, ys, nx, ny):
    return "".join(f"({g(x, nx)},{g(y, ny)})" for x, y in zip(xs, ys))


def fill(layout, series, key="@COORD@"):
    parts = layout.split(key)
    assert len(parts) == len(series) + 1, (len(parts) - 1, len(series))
    return "".join(p + s for p, s in zip(parts, list(series) + [""]))


def cutoff_k():
    d = read("technology.csv", dtype={"point": str})
    series = []
    for point in ("13h", "12h"):
        x = d[(d.point == point) & (d.lam == 1.0) & (d.k <= 4.0001)].sort_values("k")
        series.append(co(x.k, np.where(x.cstar_over_lam < 1e-9, 0, MONTHS * x.cstar_over_lam), 6, 5))
    return fill(templates.CUTOFF_K, series)


def pressure_curves():
    d = read("pressure.csv")
    full = d[(d.ic == "full") & (d.grid != "extended")].sort_values("Pi")           # every plant starts with every position mastered
    cov = d[(d.ic == "cov") & (d.grid != "extended")].sort_values("Pi")             # coverage 1/Psi_2025 at plants already short
    named = full[full.grid == "named"]
    positive = full[full.D > 1e-3]
    dashed = pd.concat([full[np.isclose(full.Pi, 1.0)], cov])
    return fill(templates.PRESSURE_CURVES,
                [co(full.Pi, MONTHS * full.cstar, 4, 5), co(dashed.Pi, MONTHS * dashed.cstar, 4, 5), co(named.Pi, MONTHS * named.cstar, 4, 5),
                 co(full.Pi, full.G, 4, 4), co(dashed.Pi, dashed.G, 4, 4), co(named.Pi, named.G, 4, 4),
                 co(positive.Pi, positive.share, 4, 3), co(dashed.Pi, dashed.share, 4, 3), co(named.Pi, named.share, 4, 3)])


def breakeven():
    d = read("breakeven.csv")
    series, heights = [], []
    for h in (12.0, 13.0):
        for k in (0.25, 0.5, 1.0):
            for who in ("planner", "market"):
                x = d[(d.variant == UPKEEP) & (d.continuation == "stationary") & (d.hours == h) & np.isclose(d.k, k) & (d.who == who)]
                x = x.sort_values("cost_months")
                x = x[x.breakeven_half_life <= 300]                                 # the axis ends at 300 years
                series.append(co(x.cost_months, x.breakeven_half_life, 4, 3))
                if who == "planner":
                    heights.append(g(1.12 * float(x.breakeven_half_life.iloc[0]), 4))  # label just above the planner's curve
    return fill(fill(templates.BREAKEVEN, series), heights, "@HEIGHT@")


def gt(x, n=4):
    s = f"{float(x):.{n}g}"
    return f"{float(s):.10g}" if "e" in s and abs(float(s)) >= 1 else ("0" if abs(float(s)) < 1e-12 else s)


def cot(years, ys, n=4):
    return "".join(f"({int(x)},{gt(y, n)})" for x, y in zip(years, ys))


def transition():
    """(a) skills held in people, % of positions; (b) positions filled from records, %; (c) full price of a mentor hour, hours of
    skilled output; (d) capital and consumption per head with records, % difference from the path without records."""
    p = read("transition/paths.csv")
    S = {}
    for h in (13.0, 12.0):
        for rec in (False, True):
            S[(h, rec)] = p[(p.hours == h) & (p.records == rec)].sort_values("year")
    series = [cot(S[(h, rec)].year, S[(h, rec)].skills_in_people_pct, 5) for h in (13.0, 12.0) for rec in (False, True)]
    series += [cot(S[(h, True)].year, S[(h, True)].filled_from_records_pct) for h in (13.0, 12.0)]
    series += [cot(S[(h, rec)].year, S[(h, rec)].full_price_hours) for h in (13.0, 12.0) for rec in (False, True)]
    series += [cot(S[(h, True)].year, S[(h, True)][col]) for h in (13.0, 12.0) for col in ("capital_diff_pct", "consumption_diff_pct")]
    return fill(templates.TRANSITION, series)


def main():
    for name, fn in (("fig_cutoff_k", cutoff_k), ("fig_transition", transition), ("fig_pressure_curves", pressure_curves),
                     ("fig_breakeven", breakeven)):
        write_tex(name, [fn() + "%"], "figures")                 # the % keeps \input from adding a space after the picture


if __name__ == "__main__":
    main()
