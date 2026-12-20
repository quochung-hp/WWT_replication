"""Body rows of the tables of the benchmark, written to manuscript/generated/:

    plants_rows, plants_capped_rows   plants with dispersed teaching pressure (manufacturing), without and with a cap on recording
    policy_rows                       the market, the codification subsidy and retention
    retention_rows                    the value of retention, with and without records
    sensitivity_rows                  sensitivity of the cutoff and the values
    tools_short_rows, tools_reference_rows   cheaper recording at the plant already short and at the plant not yet short
    fstar_rows                        the handoff share above which records pay
    closure_rows                      positions closed by the firm (the benchmark) and closed at random
"""
from __future__ import annotations

import math
import pickle
import re

import numpy as np

import demography
from common import HOURS, MONTHS, RANDOM, RESULTS, Cells, f1, f2, f3, mo, plants_row, read, write_tex

MANUFACTURING = "manufacturing"
S0_MANUFACTURING = 0.844 * 0.640
COLUMNS = ((13.0, "reference"), (13.0, "in_window"), (12.0, "reference"), (12.0, "in_window"))   # cost of nine months, cost at the band's midpoint


def short_2040(short, s):
    x = short[(short.trunc == "truncated") & (short.ic == "cov") & (short.S0_source == MANUFACTURING) & np.isclose(short.s, s) & (short.year == 2040)]
    return 100 * float(x.share_short.iloc[0])


def plants_rows():
    isl, short, pooled = read("plants.csv"), read("plants_short_paths.csv"), read("plants_pooled.csv")
    rows = []
    for s in (0.1, 0.2, 0.3):
        a = plants_row(isl, MANUFACTURING, s)
        p = pooled[(pooled.trunc == "truncated") & (pooled.ic == "cov") & np.isclose(pooled.S0, S0_MANUFACTURING) & np.isclose(pooled.s, s)].iloc[0]
        rows.append(f"{s:g} & " + " & ".join([f1(100 * a.share_short_2025), f1(100 * a.share_short_later), f1(100 * a.share_never_short),
                                               f1(short_2040(short, s)), f3(a.G), f3(a.D), f3(a.R), f1(a.share_removed), f3(p.G_pooled_own)]) + r"\\")
    return rows


def plants_capped_rows():
    cap, pooled = read("capped/plants_cap_1pct.csv"), read("capped/capped_pooled.csv")
    isl, short = read("plants.csv"), read("plants_short_paths.csv")
    rows = []
    for s in (0.1, 0.2, 0.3):
        x = cap[(cap.ic == "cov") & (cap.S0_source == MANUFACTURING) & np.isclose(cap.s, s)].iloc[0]
        b = plants_row(isl, MANUFACTURING, s)
        p = pooled[(pooled.S0_source == MANUFACTURING) & np.isclose(pooled.s, s) & np.isclose(pooled.rbar_pct, 1.0)].iloc[0]
        rows.append(f"{s:g} & " + " & ".join([f1(100 * b.share_short_2025), f1(100 * b.share_short_later), f1(100 * b.share_never_short),
                                               f1(short_2040(short, s)), f3(x.G), f3(x.D), f3(x.R), f1(x.share_removed), f3(p.G)]) + r"\\")
    return rows


def policy_rows(c: Cells):
    def cells(row, fmt=f3):
        return " & ".join(fmt(c.get("policy", row, h, case)) for h, case in COLUMNS)
    subsidy = [c.get("policy", "B. Codification subsidy", h, case) for h, case in COLUMNS]
    return ["Recording cost per position (months of output) & 9 & \\NZWinMidM & 9 & \\NZWinMidSM\\\\", r"\midrule",
            r"\multicolumn{5}{@{}l}{\emph{A. Value of codification (against no records)}}\\",
            "Planner & " + cells("A. Planner") + r"\\",
            r"Market, $\sigma=0.5$ & " + cells("A. Market, sigma = 0.5") + r"\\",
            "Market records, \\% of the planner's & " + cells("A. Market records, % of planner's", f1) + r"\\",
            r"\midrule\multicolumn{5}{@{}l}{\emph{B. Gain from each policy (against the market, $\sigma=0.5$)}}\\",
            r"Codification subsidy at rate $1-\sigma$ & " + " & ".join("$<0.001$" if 0 <= v < 5e-4 else f3(v) for v in subsidy) + r"\\",
            "Retention that closes the shortfall & " + cells("B. Retention that closes the shortfall") + r"\\",
            r"\midrule",
            "Marginal cost of public funds below which the subsidy pays & " + cells("Marginal cost of public funds below which the subsidy pays", f2) + r"\\"]


def retention_rows(c: Cells):
    """Columns: the plant not yet short (no records, records), the plant already short (no records, records)."""
    u = [f3(c.get("policy", "C. Retention, records unavailable", h, case)) for h, case in COLUMNS]
    s = [f3(c.get("policy", "C. Retention, subsidy in place", h, case)) for h, case in COLUMNS]

    def eight(row):
        return " & ".join(f3(c.get("retention", row, h, col)) for h in (13.0, 12.0) for col in ("value, no records", "value, records"))
    L = [r"\multicolumn{5}{@{}l}{\emph{A. Retention that closes the shortfall (\% of permanent consumption)}}\\",
         f"Records cost nine months & {u[0]} & {s[0]} & {u[2]} & {s[2]}" + r"\\",
         r"Records cost the band's midpoint, \NZWinMidM{} or \NZWinMidSM{} months & " + f"{u[1]} & {s[1]} & {u[3]} & {s[3]}" + r"\\",
         r"\addlinespace[2pt]",
         r"\multicolumn{5}{@{}l}{\emph{B. Eight added hours a year per potential mentor (\% of permanent consumption)}}\\",
         "In 2025--2034 only & " + eight("8 hours 2025-2034") + r"\\",
         "From 2035 on & " + eight("8 hours from 2035") + r"\\",
         r"\addlinespace[2pt]",
         r"\multicolumn{5}{@{}l}{\emph{C. Share of the value of retention that records remove (\%), by half-life of know-how}}\\"]
    common, lapse = read("durability_common.csv"), read("durability_lapse.csv")
    for half_life, label in ((math.inf, "Nothing dates"), (50.0, "50 years"), (20.0, "20 years"), (10.0, "10 years")):
        share = []
        for h in (13.0, 12.0):
            if math.isinf(half_life):            # know-how that never dates: the benchmark
                x = common[(common["mode"] == "benchmark") & (common.continuation == "stationary") & (common.hours == h)]
            else:                                # records need upkeep and may lapse
                x = lapse[(lapse["mode"] == "lapse") & (lapse.continuation == "stationary") & (lapse.hours == h) & (lapse.half_life == half_life)]
            share.append(f1(x.iloc[0].share))
        L.append(rf"{label} & \multicolumn{{2}}{{c}}{{{share[0]}}} & \multicolumn{{2}}{{c}}{{{share[1]}}}\\")
    return L


def closures_counted(hours, col):
    """The sensitivity row in which measured handoffs include the positions that close: its own pair of solves."""
    s = pickle.load(open(RESULTS / "cell_runs" / "cells" / f"pair_net_stationary_{hours:g}h" / "result.pkl", "rb"))
    if col == "cstar":
        return float(s["cut"]["lp_dual"])
    V, W = s["values"], s["weight"]

    def gain(x, y):
        d = V[x]["lo"] - V[y]["lo"]
        return d, 100 * np.expm1(d / W)
    D, G0, G1, R = gain("V01", "V00"), gain("Va0", "V00"), gain("Va1", "V01"), gain("Va1", "Va0")
    return dict(G=G0[1], D=D[1], R=R[1], share=100 * (G0[0] - G1[0]) / D[0])[col]


SENSITIVITY = (("Reference", "Reference"), (r"Skilled output 25\% lower", "Skilled output p = 0.75"),
               (r"Skilled output 25\% higher", "Skilled output p = 1.25"), ("Value of a filled position halved", "Value of a filled position halved"),
               ("Successor's time 450 hours", "Successor's time 450 hours"), (r"Handoff share $f=0.25$", "Handoff share f = 0.25"),
               (r"Handoff share $f=0.75$", "Handoff share f = 0.75"), ("Handoffs include closures", None),
               ("Five-year dates", "Five-year dates"), ("Contracting workforce after 2070", "Reference"),
               ("Fixed 2025 age composition", "Fixed 2025 age composition"))
GROUPS = (("A. What is at stake", r"Skilled output 25\% lower", r"Skilled output 25\% higher", "Value of a filled position halved",
           "Successor's time 450 hours"),
          ("B. What handoffs count", r"Handoff share $f=0.25$", r"Handoff share $f=0.75$", "Handoffs include closures"),
          ("C. Time and demography", "Five-year dates", "Contracting workforce after 2070", "Fixed 2025 age composition"))


def sensitivity_rows(c: Cells):
    rows = {}
    for label, key in SENSITIVITY:
        if key is None:
            v = closures_counted
        else:
            contracting = label.startswith("Contracting")
            v = (lambda k, ct: lambda h, col: c.get("sensitivity", k, h, col, contracting=ct))(key, contracting)
        a = (r"\multicolumn{5}{c}{never short}" if label.startswith("Fixed")
             else " & ".join([mo(v(13.0, "cstar")), f3(v(13.0, "G")), f3(v(13.0, "D")), f3(v(13.0, "R")), f1(v(13.0, "share"))]))
        c12 = v(12.0, "cstar")
        rows[label] = f"{label} & {a} & & " + ("0 & --" if c12 < 5e-7 else f"{mo(c12)} & {f1(v(12.0, 'share'))}") + r"\\"
    L = [rows["Reference"]]
    for head, *labels in GROUPS:
        L += [r"\addlinespace[2pt]", rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{head}}}}}\\"] + [rows[x] for x in labels]
    return L


def tools_rows(hours):
    d = read("tools/tools_cells.csv")
    rows = []
    for half_life, label in ((math.inf, "nothing dates"), (20.0, "20 years"), (10.0, "10 years")):
        x = {v: d[(d.hours == hours) & (d.half_life == half_life) & (d.variant == v)].iloc[0]
             for v in ("reference", "half expert time", "half goods cost", "both halved")}
        rows.append(" & ".join([label, mo(x["reference"].cstar), mo(x["half expert time"].cstar)]
                               + [f1(x[v].share_removed) for v in ("reference", "half expert time", "half goods cost", "both halved")]) + r"\\")
    return rows


def fstar_rows():
    t = read("fstar.csv")

    def v(h, capacity, xi, a):
        return t[(t.hours == h) & (t.capacity == capacity) & np.isclose(t.xi, xi) & np.isclose(t.thR_theta, a) & np.isclose(t.lam, 1.0)].iloc[0]
    rule = 0.03 / (2 * demography.mu2025())                     # f* = rho chi / xbar, chi = 1, with xbar = mu_2025 / f
    L = [rf"Stationary rule, $f^*=\rho \kR/\bar x$ & {f3(rule)} & {f3(rule / 2)}\\",
         rf"12 hours, teaching pressure held at its reference path & {f3(v(12.0, 'scaled', 0.5, 1.0).fstar)} & {f3(v(12.0, 'scaled', 0.5, 0.5).fstar)}\\"]
    f13 = [float(v(13.0, "scaled", 0.5, a).fstar) for a in (1.0, 0.5)]
    if all(np.isfinite(f13)):
        L.append(rf"13 hours, teaching pressure held at its reference path & {f3(f13[0])} & {f3(f13[1])}\\")
    else:
        low = re.search(r"f = ([0-9.]+)", str(v(13.0, "scaled", 0.5, 1.0).note)).group(1)
        L.append(rf"13 hours, teaching pressure held at its reference path & \multicolumn{{2}}{{c}}{{records pay at every $f\ge{low}$}}\\")
    fixed = [v(h, "fixed", 0.5, a).fstar for h in (12.0, 13.0) for a in (1.0, 0.5)]
    if all(abs(a - b) < 5e-4 for a, b in zip(fixed[:2], fixed[2:])):
        L.append(rf"Capacity fixed, $\xi=0.5$ (12 and 13 hours) & {f3(fixed[0])} & {f3(fixed[1])}\\")
    else:
        L += [rf"Capacity fixed, $\xi=0.5$ (12 hours) & {f3(fixed[0])} & {f3(fixed[1])}\\",
              rf"Capacity fixed, $\xi=0.5$ (13 hours) & {f3(fixed[2])} & {f3(fixed[3])}\\"]
    z = [v(h, "fixed", 0.0, 1.0).fstar for h in (12.0, 13.0)]
    L.append(rf"Capacity fixed, $\xi=0$: where the shortage appears & \multicolumn{{2}}{{c}}{{{f3(z[0])} (12 hours), {f3(z[1])} (13 hours)}}\\")
    return L


def closure_rows(c: Cells):
    def row(label, values):
        return label + " & " + " & ".join(rf"\textbf{{{v}}}" if h == 13.0 else v for h, v in zip(HOURS, values)) + r"\\"

    def panel(d: Cells):
        return [row("Codification cutoff (months of output)", [mo(d.cutoff(h)) for h in HOURS]),
                row(r"\quad workforce shrinking after 2070", [mo(d.cutoff(h, contracting=True)) for h in HOURS]),
                row(r"Value of recording at nine months (\%)", [f3(d.get("headline", "Value of recording, c = 0.05", h)) for h in HOURS]),
                row(r"Value of added hours, no records (\%)", [f3(d.get("headline", "Value of added hours, no records", h)) for h in HOURS]),
                row(r"Share of that value records remove (\%)", [f1(d.get("headline", "Share removed", h)) for h in HOURS])]
    L = [r"\multicolumn{5}{@{}l}{\emph{A. Attrition (benchmark)}}\\"] + panel(c) + [r"\addlinespace[2pt]",
         r"\multicolumn{5}{@{}l}{\emph{B. Line closures}}\\"] + panel(Cells(RANDOM))
    L += [r"\midrule", r" & \multicolumn{2}{c}{Value of recording (\%)} & \multicolumn{2}{c}{Share removed (\%)}\\",
          r"\cmidrule(lr){2-3}\cmidrule(l){4-5}", r"\emph{C. Across manufacturing plants} & attrition & line closures & attrition & line closures\\"]
    I, R = read("plants.csv"), read("plants.csv", RANDOM)
    for s in (0.1, 0.2, 0.3):
        a, b = plants_row(I, MANUFACTURING, s), plants_row(R, MANUFACTURING, s)
        L.append(f"$s={s:g}$ & {f3(a.G)} & {f3(b.G)} & {f1(a.share_removed)} & {f1(b.share_removed)}" + r"\\")
    return L


def main():
    c = Cells()
    for name, rows in (("plants_rows", plants_rows()), ("plants_capped_rows", plants_capped_rows()), ("policy_rows", policy_rows(c)),
                       ("retention_rows", retention_rows(c)), ("sensitivity_rows", sensitivity_rows(c)),
                       ("tools_short_rows", tools_rows(12.0)), ("tools_reference_rows", tools_rows(13.0)), ("fstar_rows", fstar_rows()),
                       ("closure_rows", closure_rows(c))):
        write_tex(name, rows, "table_rows")


if __name__ == "__main__":
    main()
