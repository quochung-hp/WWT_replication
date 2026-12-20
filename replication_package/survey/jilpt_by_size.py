"""Checks the JILPT table typed in the manuscript against data/inputs/jilpt_by_size.csv.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
PKG = HERE
COLS = ["firms_answering", "keep_older_workers_on_pct", "document_or_visualize_pct", "firms_using_digital_tools", "shorter_training_time_pct"]
DEC = [0, 1, 1, 0, 1]


def typed_rows(tex: Path) -> dict:
    t = tex.read_text(encoding="utf-8")
    a = t.index(r"\label{tab:jilpt}")
    body = t[t.index(r"\midrule", a) + len(r"\midrule"):t.index(r"\bottomrule", a)]
    rows = {}
    for line in body.strip().splitlines():
        cells = [c.strip() for c in line.strip().rstrip("\\").split("&")]
        name = cells[0].replace("--", "-")
        rows[name] = [float(c.replace(",", "")) for c in cells[1:]]
    return rows


def fmt(x, d):
    return f"{x:,.{d}f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", default=str(HERE / "manuscript" / "WhoWillTeach.tex"))
    A = ap.parse_args()
    typed = typed_rows(Path(A.tex))
    with open(HERE / "data" / "inputs" / "jilpt_by_size.csv", encoding="utf-8", newline="") as f:
        data = list(csv.DictReader(f))
    ok = True
    print(f"The JILPT table of {Path(A.tex).name} against data/inputs/jilpt_by_size.csv")
    print(f"{'Employees':<12} " + " ".join(f"{c:>28}" for c in COLS))
    for r in data:
        t = typed[r["employees"]]
        cells = []
        for c, d, tv in zip(COLS, DEC, t):
            v = float(r[c])
            same = fmt(v, d) == fmt(tv, d)
            ok &= same
            cells.append(f"{fmt(tv, d)} / {fmt(v, d)} {'yes' if same else 'NO'}")
        print(f"{r['employees']:<12} " + " ".join(f"{s:>28}" for s in cells))
    print("(typed / CSV, match)")
    n = sum(float(r["firms_answering"]) for r in data)
    nd = sum(float(r["firms_using_digital_tools"]) for r in data)
    calc = [n,
            sum(float(r["firms_answering"]) * float(r["keep_older_workers_on_pct"]) for r in data) / n,
            sum(float(r["firms_answering"]) * float(r["document_or_visualize_pct"]) for r in data) / n,
            nd,
            sum(float(r["firms_using_digital_tools"]) * float(r["shorter_training_time_pct"]) for r in data) / nd]
    print("\n'All' row: typed / firm-weighted mean of the four size rows (unrounded), match at the typed precision")
    for c, d, tv, cv in zip(COLS, DEC, typed["All"], calc):
        same = fmt(tv, d) == fmt(cv, d)
        ok &= same
        print(f"  {c:<28} {fmt(tv, d):>8} / {cv:,.3f}  {'yes' if same else 'NO'}")
    ind = PKG / "evidence" / "out" / "industry_jilpt_data.csv"
    if ind.exists():
        with open(ind, encoding="utf-8", newline="") as f:
            q = list(csv.DictReader(f))
        ni = sum(float(r["firms"]) for r in q)
        keep = sum(float(r["firms"]) * float(r["rehire"]) for r in q) / ni
        docu = sum(float(r["firms"]) * float(r["docu"]) for r in q) / ni
        print(f"\nSame survey, Q24 by industry ({len(q)} industries, {ni:,.0f} firms; Table 2: {typed['All'][0]:,.0f}):")
        print(f"  keep older workers on: {keep:.2f} (Table 2, All: {typed['All'][1]:.1f}); document or visualize: {docu:.2f} (Table 2, All: {typed['All'][2]:.1f})")
    print("\nall checks pass" if ok else "\nSOME CHECKS FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
