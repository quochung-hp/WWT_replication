"""Records held without a position against the benchmark: results/records_held_unused/comparison_with_benchmark.csv.

    python solve/records_unused_compare.py
"""
from pathlib import Path

import pandas as pd

PKG = Path(__file__).resolve().parents[1]
HELD = PKG / "results" / "records_held_unused"
BEN = PKG / "results" / "benchmark" / "out" / "headline.csv"
H = (12.0, 12.5, 13.0, 13.5)


def rd(f):
    d = pd.read_csv(f, dtype={"table": str})
    d["row"] = d["row"].fillna("None")
    return d[d.table == "headline"]


def val(d, row, h, cont, col=None):
    x = d[(d.row == row) & (d.hours == h)]
    if col is not None:
        x = x[x.column == col]
    if x.empty:
        return float("nan")
    v = x["stationary" if cont == "stationary" else "contracting"].iloc[0]
    try:
        return float(v)
    except ValueError:
        return v


held, ben = rd(HELD / "headline.csv"), rd(BEN)
ITEMS = [("cutoff, months", "Cutoff c*", "goods", 180.0), ("cutoff by bisection, months", "Cutoff c*, bisection", "goods", 180.0),
         ("value of recording, % (G)", "Value of recording, c = 0.05", None, 1.0),
         ("value of added hours, no records, % (D)", "Value of added hours, no records", None, 1.0),
         ("value of added hours, records, % (R)", "Value of added hours, records", None, 1.0), ("share removed, %", "Share removed", None, 1.0)]
rows = []
for cont in ("stationary", "contracting"):
    for lab, row, col, k in ITEMS:
        for h in H:
            b, n = k * val(ben, row, h, cont, col), k * val(held, row, h, cont, col)
            rows.append(dict(continuation=cont, item=lab, hours=h, benchmark=b, records_held_unused=n, change=n - b))
    for h in H:
        rows.append(dict(continuation=cont, item="solver status (V00|Va0|V01|Va1)", hours=h, benchmark=val(ben, "Status", h, cont),
                         records_held_unused=val(held, "Status", h, cont)))
out = pd.DataFrame(rows)
out.to_csv(HELD / "comparison_with_benchmark.csv", index=False)
print(out.to_string(index=False, float_format=lambda x: f"{x:.6g}"))
