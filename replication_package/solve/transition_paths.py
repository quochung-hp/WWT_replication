"""The paths of the transition runs, every year 2025-2100 (results/benchmark/stockflow/transition/paths.csv).

Reads results/benchmark/stockflow/transition/transition.pkl (solve/transition.py transition): for the plant not yet short (13 hours)
and the plant already short (12 hours), without records and with records at a cost of nine months of output, the share of positions
whose skill is held by people, filled from records and newly recorded; the full price of a mentor hour and its scarcity rent, in hours of
a skilled position's output; capital and consumption, and their percent difference with records.

    python solve/transition_paths.py
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

PKG = Path(__file__).resolve().parents[1]
TR = PKG / "results" / "benchmark" / "stockflow" / "transition"
HOURS_OF_OUTPUT = 15 * 1800 / 200
LAST = 2100


def main():
    runs = pickle.load(open(TR / "transition.pkl", "rb"))["runs"]
    rows, S = [], {}
    for h in (13.0, 12.0):
        r = runs[h]
        yrs = np.asarray(r["years"])
        keep = yrs <= LAST
        tr = r["trace"]
        Q = tr["V00"]["Qbar"]
        for name, rec in (("V00", False), ("Va0", True)):
            t = tr[name]
            k_disp = 0.5 * 200 / 1800
            full = HOURS_OF_OUTPUT * (t["rent"] + (1 / 15) * t["F_L"] * k_disp)
            rent = HOURS_OF_OUTPUT * t["rent"]
            S[(h, rec)] = dict(year=yrs[keep], u=100 * t["u"][keep] / Q[keep], v=100 * t["v"][keep] / Q[keep], r=100 * t["r"][keep] / Q[keep],
                               U=100 * t["U"][keep] / Q[keep], full=full[keep], rent=rent[keep], K=t["K"][keep], C=t["C"][keep])
        a, b = S[(h, True)], S[(h, False)]
        S[(h, "diff")] = dict(year=a["year"], K=100 * (a["K"] / b["K"] - 1), C=100 * (a["C"] / b["C"] - 1))
        for j, y in enumerate(a["year"]):
            for rec in (False, True):
                x = S[(h, rec)]
                rows.append(dict(hours=h, records=rec, year=int(y), skills_in_people_pct=x["u"][j], knowledge_in_people_start_pct=x["U"][j],
                                 filled_from_records_pct=x["v"][j], records_prepared_pct=x["r"][j], full_price_hours=x["full"][j],
                                 scarcity_rent_hours=x["rent"][j], capital=x["K"][j], consumption=x["C"][j],
                                 capital_diff_pct=S[(h, "diff")]["K"][j] if rec else np.nan,
                                 consumption_diff_pct=S[(h, "diff")]["C"][j] if rec else np.nan))
    pd.DataFrame(rows).to_csv(TR / "paths.csv", index=False)
    print(f"written {TR / 'paths.csv'}")


if __name__ == "__main__":
    main()
