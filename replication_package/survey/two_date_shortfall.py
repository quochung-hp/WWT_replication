"""Shortfalls at two dates in the relay: the value of recording and of added hours
(output/survey/two_date_shortfall.txt).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
from relay_numbers import EXTRA, Q0, E_imposed, econ, path
from mentoring_model import ce_gain, ce_loss, replace, solve_one

C = 0.05
OUT = ROOT / "output" / "survey" / "two_date_shortfall.txt"
lines: list[str] = []


def say(s=""):
    print(s)
    lines.append(s)


def run(N, kappa):
    e = econ(N, E_imposed(N, kappa, start=3, end=4))
    e1 = econ(N, E_imposed(N, 1.0))
    s0, s1 = solve_one(e, records=False), solve_one(e1, records=False)
    sa = solve_one(replace(e, c=C))
    D = ce_loss(s1["W"], s0["W"], s0["disc"])
    G = ce_gain(sa["W"], s0["W"], s0["disc"])
    unmet = np.minimum(np.asarray(N), Q0) - s0["u"]
    return dict(s0=s0, D=D, G=G, unmet=np.where(np.abs(unmet) < 5e-9, 0.0, unmet),
                price=s0["a"] / s0["Lam"], status=(s0["status"], s1["status"], sa["status"]))


paths = {
    "benchmark (n-bar = 1.2016 after 2065)": path("exact"),
    "(a) cohorts constant from 2065 (n-bar = 1.00)": path("exact", EXTRA, nbar=1.0),
}
Nb = path("exact")
paths["(b) cohorts held at their date-3 size from date 3"] = tuple(Nb[:2]) + (Nb[2],) * (len(Nb) - 2)

say("Two-date shortfalls (kappa imposed at dates 3-4 only), optimum without records")
say(f"G at c = {C}; D and G in % of permanent consumption; T = {len(Nb)}")
for pname, N in paths.items():
    say(f"\n=== Path: {pname}")
    say("N_t, dates 1-9: " + "  ".join(f"{x:.4f}" for x in N[:9]))
    for kappa in (0.8, 0.6):
        r = run(N, kappa)
        say(f"\n  kappa = {kappa}:  D = {r['D']:.3f}   G(0.05) = {r['G']:.3f}   solver status {r['status']}")
        say("  date    N_t     u_t    unmet   price a_t/Lam_t")
        for t in range(9):
            say(f"  {t + 1:4d}  {N[t]:.4f}  {r['s0']['u'][t]:.4f}  {r['unmet'][t]:.4f}  {r['price'][t]:.4f}")
OUT.write_text("\n".join(lines) + "\n", encoding="utf8")
print("written:", OUT)
