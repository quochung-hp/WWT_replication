"""Experienced workers per entrant and the years the text quotes
(output/survey/experienced_per_entrant.txt).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "survey" / "experienced_per_entrant.txt"
lines: list[str] = []


def say(s=""):
    print(s)
    lines.append(s)


d = pd.read_csv(ROOT / "data/panel_size.csv")
nat = d[d["dim"] == "total"].set_index("year")
old = ["n_a40_44", "n_a45_49", "n_a50_54", "n_a55_59"]
ratio = nat[old].sum(axis=1) / nat["n_u30"]

printed = {}
txt = (ROOT / "data/industry_regressions_output.txt").read_text(encoding="utf8", errors="replace")
block = txt[txt.find("national series"):]
for m in re.finditer(r"^\s+(20\d\d)\s+(\d\.\d{3})\s", block, re.M):
    printed[int(m.group(1))] = float(m.group(2))

say("Experienced workers per entrant: workers aged 40-59 per worker under 30 (BSWS, all industries)")
say("year   recomputed  industry_regressions_output.txt  rounded")
for y in (2006, 2010, 2025):
    say(f"{y}   {ratio.loc[y]:.4f}      {printed.get(y, float('nan')):.3f}            {ratio.loc[y]:.2f}")
say(f"rise since 2006: {100 * (ratio.loc[2025] / ratio.loc[2006] - 1):+.1f}%; "
    f"since 2010: {100 * (ratio.loc[2025] / ratio.loc[2010] - 1):+.1f}%")

bsws = json.loads((ROOT / "data/raw/bsws_industry/_catalog.json").read_text(encoding="utf8"))
hrd = json.loads((ROOT / "data/raw/hrd/_catalog.json").read_text(encoding="utf8"))
say("\nYear labels in the source catalogs:")
say(f"  BSWS (wage census): key 'year', values {sorted({int(e['year']) for e in bsws})[:2]} ... "
    f"{sorted({int(e['year']) for e in bsws})[-1]}  (calendar survey year; the survey refers to June)")
hk = sorted({k for e in hrd for k in e if 'year' in k})
say(f"  HRD (training survey): keys {hk}")
say("  survey/build_panel.py pairs BSWS year t with HRD fiscal year t ('year' column of data/panel_ind.csv and data/panel_size.csv).")
OUT.write_text("\n".join(lines) + "\n", encoding="utf8")
print("written:", OUT)
