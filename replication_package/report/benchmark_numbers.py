"""The numbers of the benchmark quoted in the text: manuscript/generated/numbers_benchmark.tex.

Reads the saved results of results/benchmark/ and of the two comparison runs (results/closures_at_random/,
results/records_held_unused/), the demographic inputs (report/demography.py), the JILPT tabulation by firm size and one table of
the Basic Survey of Human Resources Development. Nothing is solved here. Each function returns the macros of one part of the paper,
name -> text as printed; costs and cutoffs are in months of a skilled position's output unless the name says otherwise.

Plants: the plant not yet short spares 13 hours a year per potential mentor (teaching pressure in 2025 below one), the plant already
short 12 hours; 12.5 and 13.5 hours are the two other plants of the sensitivity rows. A suffix S marks the plant already short.
"""
from __future__ import annotations

import json
import math
import pickle

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

import demography
from common import (BETA, HOURS, INPUTS, MONTHS, RANDOM, RAW, RESULTS, SIGMA, UNUSED, Cells, f0, f1, f2, f3, f4, mo, pct, plants_row,
                    read, rng_to, sci, small2, spans, word, write_tex)
from solver_status import solver_status

MANUFACTURING = "manufacturing"
UPKEEP, BOTH_MEDIA = "b", "a"          # break-even runs: records need upkeep / the know-how dates in records and in people
WORDS0 = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


def contraction():
    return json.loads((RESULTS / "stockflow" / "contraction" / "summary.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- the headline: cutoff, values, mastery
def headline(c: Cells):
    M = {}
    for suf, h in (("", 13.0), ("S", 12.0)):
        M["NZG" + suf] = f3(c.get("headline", "Value of recording, c = 0.05", h))
        M["NZD" + suf] = f3(c.get("headline", "Value of added hours, no records", h))
        M["NZRem" + suf] = f3(c.get("headline", "Value of added hours, records", h))
        M["NZcstar" + suf + "M"] = mo(c.cutoff(h))
        M["NZcstarContr" + suf + "M"] = mo(c.cutoff(h, contracting=True))
        M["NZGContr" + suf] = f3(c.get("headline", "Value of recording, c = 0.05", h, contracting=True))
        M["NZOffsetContr" + suf] = f1(c.get("headline", "Share removed", h, contracting=True))
        M["NZWindow" + suf + "M"] = f"{mo(0.5 * c.cutoff(h))} to {mo(c.cutoff(h))}"
    M["NZOffsetExact"] = f1(c.get("headline", "Share removed", 13.0))
    M["NZOffsetS"] = f1(c.get("headline", "Share removed", 12.0))
    band = [c.cutoff(h) for h in (12.5, 13.0, 13.5)]
    M["NZcstarBandM"] = f"{mo(min(band))} to {mo(max(band))}"
    cuts = [MONTHS * c.cutoff(h) for h in HOURS]
    M["NZcstarRangeM"] = f"{f0(min(cuts))} to {f0(max(cuts))}"
    M["NZcstarShortHorizonM"] = mo(c.get("sensitivity", "Horizon 2025-2069", 13.0, "cstar"))
    M["NZFixedDS"] = f3(c.get("sensitivity", "Fixed 2025 age composition", 12.0, "D"))
    for suf, h in (("", 13.0), ("S", 12.0)):
        M["NZMcpf" + suf] = f2(c.get("policy", "Marginal cost of public funds below which the subsidy pays", h, "in_window"))
        M["NZWinMid" + suf + "M"] = f0(c.get("policy", "Recording cost per position (months)", h, "in_window"))
    for tag, row, cols in (("Front", "8 hours 2025-2034", ("D", "Rem", "G")), ("Back", "8 hours from 2035", ("D", "Rem"))):
        for b in cols:
            col = {"D": "value, no records", "Rem": "value, records", "G": "value of recording"}[b]
            M[f"NZ{tag}{b}"] = f3(c.get("retention", row, 12.0, col))
    M["NResYearsRefBench"] = spans(c.get("headline", "Records prepared in", 13.0))
    return M


# ---------------------------------------------------------------- what is at stake per skill, and the market's records
def stake(c: Cells, mu):
    """From the 2025 allocation without records at the plant not yet short: pi, the operating surplus of a filled position, and
    b = 180 (g + tau F_L), the successor's own cost of a handoff, both in months of output; Gamma = pi / (1 - beta (1 - mu)) - b, the
    full price of a lesson in the stationary benchmark."""
    raw = pickle.load(open(RESULTS / "out" / "headline_raw.pkl", "rb"))
    v = raw[("headline", 13.0)]["V00"]
    wage = v["ordinary_marginal_output_first"] / (1 / 15)
    pi = MONTHS * v["operating_surplus_first"]
    b = MONTHS * (0.05 + 0.1 * wage)
    gamma = pi / (1 - BETA * (1 - mu)) - b
    M = dict(NSPiM=f1(pi), NSbM=f0(b), NSLessonM=f0(gamma), NSLessonYears=word(gamma / 12))
    dmin = (1 - pi / b) / (BETA * (1 - mu))                      # a lesson repays its successor's cost if it survives at rate d > dmin
    M["NZLessonHLWords"] = word(math.log(2) / -math.log(dmin))
    M["NNineSurplusYears"] = f1(9 / pi)
    M["NNineWorkerYears"] = f2(9 / (12 * (b / MONTHS - 0.05) / 0.1))
    for suf, h in (("", 13.0), ("S", 12.0)):
        r = raw[("policy_reference", h)]
        M["NZMktRec" + suf] = f0(100 * r["market"][0.5]["rec"] / r["rec_planner"])
        M["NZMktRecLo" + suf] = f0(100 * r["market"][0.25]["rec"] / r["rec_planner"])
    return M


# ---------------------------------------------------------------- the stationary rule and the handoff rate
def stationary_rule(mu, mbar):
    """Largest preparation time chi that pays, mu / (1 - beta); the break-even half-life of a record in the stationary rule,
    ln 2 / (-ln(1 - mu)/chi - rho); and the cutoff's threshold f* = rho chi / xbar with xbar = mu / f."""
    rho = -math.log(BETA)

    def rule(k):
        return math.log(2) / (-math.log(1 - mbar) / k - rho)
    g = contraction()["shrink_rate"]["mean_2025_2069"]
    M = dict(NZkAnnual=f1(mu / (1 - BETA)), NZkAll=f1(mu / 0.5 / (1 - BETA)), NZPayback=f0(1 / mu),
             NZkClose=f1(mu / (1 - BETA * (1 - g))), NZfStarStat=f2(0.03 / (2 * mu)),
             NAMuVac=f1(100 * mbar), NZkVac=f1(mbar / (1 - BETA)), NRRuleHLVac=f1(rule(0.5)),
             NRRuleHLVacLo=f1(rule(0.25)), NRRuleHLVacHi=f1(rule(1.0)))
    bk = read("cells/breakeven_12h_1month.csv")
    up = bk[bk.variant == UPKEEP].set_index("k").breakeven_half_life
    M.update(NRBECheapSLo=f1(up[0.25]), NRBECheapS=f1(up[0.5]), NRBECheapSHi=f0(up[1.0]))
    be = read("breakeven.csv")                                    # the plant not yet short, a record costing one month, with upkeep
    be = be[(be.variant == UPKEEP) & (be.continuation == "stationary") & (be.who == "planner") & (be.hours == 13.0) & np.isclose(be.cost_months, 1.0)]
    assert be.k.is_unique, be
    up13 = be.set_index("k").breakeven_half_life
    M.update(NRBECheapLo=f1(up13[0.25]), NRBECheap=f1(up13[0.5]), NRBECheapHi=f1(up13[1.0]))
    mub = -math.log(1 - mbar)                                     # a record written ahead pays when mubar > dbar_R chi (Corollary 4)
    M.update(NRWinHLLo=f1(math.log(2) * 0.25 / mub), NRWinHL=f1(math.log(2) * 0.5 / mub), NRWinHLHi=f1(math.log(2) * 1.0 / mub))
    both = bk[bk.variant == BOTH_MEDIA].set_index("k").breakeven_half_life
    for name, k in (("NRuleVacBothQ", 0.125), ("NRuleVacBothH", 0.25), ("NRuleVacBothR", 0.5), ("NRuleVacBothHi", 1.0)):
        M[name] = f0(abs(100 * (rule(k) / both[k] - 1)))
    over = bk[(bk.variant == UPKEEP) & (bk.k <= 1.0)].rule_over_model_pct
    M.update(NRuleOverUpLo=f0(over.min()), NRuleOverUpHi=f0(over.max()))
    f = read("fstar.csv")
    f = f[(f.hours == 12.0) & (f.capacity == "scaled") & (f.xi == 0.5) & (f.thR_theta == 1.0) & (f.lam == 1.0)].iloc[0]
    M["NZfStarS"] = f2(f.fstar)
    return M


# ---------------------------------------------------------------- teaching pressure
def pressure():
    M = {}
    e = read("pressure.csv")
    named = e[(e.ic == "full") & (e.grid == "named")]
    for name, h in (("NZCross", 13.0), ("NZCrossLo", 12.5), ("NZCrossHi", 13.5)):
        M[name] = str(int(named[np.isclose(named.hours, h)].onset_requirement.iloc[0]))
    full = e[(e.ic == "full") & (e.Pi >= 1)]
    M.update(NZcstarNowLoM=f0(full.cstar_months.min()), NZcstarNowHiM=f0(full.cstar_months.max()))
    c = contraction()
    rf = c["rule_f"]
    rise = rf["peak"] / rf["required_2025"]
    M.update(NZPeakHours=f2(rf["peak"]), NRPeakRise=f1(100 * (rise - 1)), NRPiNever=f2(1 / rise))
    for tag, rule in (("FNet", "f_net"), ("MinusG", "minus_g")):         # the requirement's peak before 2070, its rise and year
        x = c[f"rule_{rule}"]
        M[f"NHRise{tag}"] = f1(x["rise_to_peak_2025_2069_pct"])
        M[f"NHPeakYear{tag}"] = str(x["peak_year_2025_2069"])
        for k, s in (("A", 0.1), ("C", 0.3)):
            M[f"NHShortPeak{tag}{k}"] = f0(x[f"short_peak_2025_2069_s{s:g}"])
    return M


# ---------------------------------------------------------------- plants
S0_MANUFACTURING = 0.844 * 0.640           # share of manufacturing plants with teaching pressure above one in 2025


class PlantDistribution:
    """log Psi_2025 normal with standard deviation s, truncated to [log 0.5, log 2], located so that a share S0 of plants has
    Psi_2025 > 1."""

    def __init__(self, S0, s, lo=0.5, hi=2.0):
        self.s, self.a, self.b = s, np.log(lo), np.log(hi)
        self.mu = brentq(lambda m: self._above(0.0, m) - S0, -2 * s, 2 * s, xtol=1e-13)

    def _bounds(self, m):
        return norm.cdf((self.a - m) / self.s), norm.cdf((self.b - m) / self.s)

    def _above(self, x, m):
        A, B = self._bounds(m)
        return (B - norm.cdf((np.clip(x, self.a, self.b) - m) / self.s)) / (B - A)

    def quantile(self, u):
        A, B = self._bounds(self.mu)
        return self.mu + self.s * norm.ppf(A + np.asarray(u) * (B - A))


def plants():
    M = {}
    isl, short = read("plants.csv"), read("plants_short_paths.csv")
    pooled = read("plants_pooled.csv")
    rows = [plants_row(isl, MANUFACTURING, s) for s in (0.1, 0.2, 0.3)]
    G, share = [r.G for r in rows], [r.share_removed for r in rows]
    M.update(NRAggGLo=f2(min(G)), NRAggGHi=f2(max(G)), NRAggShareLo=f0(min(share)), NRAggShareHi=f0(max(share)),
             NRAggGMid=f3(rows[1].G), NRAggShareMid=f1(rows[1].share_removed))
    full = [plants_row(isl, MANUFACTURING, s, ic="full").G for s in (0.1, 0.2, 0.3)]      # every plant mastered in 2025
    M.update(NRAggGFullLo=f2(min(full)), NRAggGFullHi=f2(max(full)))
    for name, s in (("NRShortPeakA", 0.1), ("NRShortPeakC", 0.3)):
        x = short[(short.trunc == "truncated") & (short.ic == "cov") & (short.S0_source == MANUFACTURING) & np.isclose(short.s, s)
                  & (short.year == 2040)]
        M[name] = f0(100 * float(x.share_short.iloc[0]))
    less = []
    for r, s in zip(rows, (0.1, 0.2, 0.3)):
        p = pooled[(pooled.trunc == "truncated") & (pooled.ic == "cov") & np.isclose(pooled.S0, S0_MANUFACTURING) & np.isclose(pooled.s, s)].iloc[0]
        less.append(100 * (1 - p.G_pooled_own / r.G))
    M.update(NZPooledLessLo=f0(min(less)), NZPooledLessHi=f0(max(less)))
    g = read("plants_groups.csv")

    def group(name, col):
        return g[(g.S0_source == MANUFACTURING) & (g.group == name)].sort_values("s")[col].tolist()
    M["NRAheadShare"] = f0(group("short later", "share_removed")[1])
    M["NRNowShare"] = f0(group("short from 2025", "share_removed")[1])
    gain = group("short from 2025", "share_of_G")
    M.update(NRNowGainLo=f0(min(gain)), NRNowGainHi=f0(max(gain)))
    for name, s in (("NPsiRatioA", 0.1), ("NPsiRatioB", 0.2), ("NPsiRatioC", 0.3)):
        q10, q90 = np.exp(PlantDistribution(S0_MANUFACTURING, s).quantile([0.1, 0.9]))
        M[name] = f2(q90 / q10)
    q10, q90 = np.exp(PlantDistribution(S0_MANUFACTURING, 0.2).quantile([0.1, 0.9]))
    M.update(NPsiTenB=f2(q10), NPsiNinetyB=f2(q90))
    fc = read("full_coverage.csv")
    fc = fc[(fc.sector == MANUFACTURING) & (fc.start != "1/Psi")]
    r = fc[np.isclose(fc.s, 0.2)].iloc[0]
    M.update(NZFullG=f3(r.G), NZFullShare=f1(r.share_removed))
    cap = read("capped/plants_cap_1pct.csv")
    x = cap[(cap.ic == "cov") & (cap.S0_source == MANUFACTURING)]
    M.update(NCapGLo=f2(x.G.min()), NCapGHi=f2(x.G.max()), NCapShareLo=f0(x.share_removed.min()), NCapShareHi=f0(x.share_removed.max()))
    a = read("capped/capped.csv")
    r, r0 = (a[(a.hours == 12.0) & np.isclose(a.rbar_pct, v)].iloc[0] for v in (1.0, 0.0))
    M.update(NCapInvS=pct(r.peak_outlay_pct_investment), NCapGS=f3(r.value_of_recording),
             NCapKeptS=f0(100 * r.value_of_recording / r0.value_of_recording))
    M["NJointDiffPct"] = f1(read("seven_types.csv").joint_vs_seven_pct.abs().max())
    return M


# ---------------------------------------------------------------- recording technologies and bought hours
def technology():
    e = read("technology.csv", dtype={"point": str})
    g = e.groupby(["point", "k"]).cstar_over_lam
    spread = (g.max() - g.min())[g.count() > 1]
    M = dict(NCkMapSpread=f3(MONTHS * spread.max()))
    x = e[e.point == "12h"].groupby("k").cstar_over_lam.mean() * MONTHS
    pos = x[x > 1e-9]
    (k1, k2), (y1, y2) = pos.index[-2:], pos.iloc[-2:]
    M["NZkZeroS"] = f1(k2 + y2 * (k2 - k1) / (y1 - y2))        # where c*/lambda reaches zero, linear between the last two positive points
    k = read("purchase/kstar.csv").set_index("hours")
    M.update(NKStar=f1(k.kstar[13.0]), NKStarS=f1(k.kstar[12.0]))
    cells = read("purchase/cells.csv")
    for kk, w in ((10.0, "Ten"), (20.0, "Twenty"), (50.0, "Fifty")):
        for suf, h in (("", 13.0), ("S", 12.0)):
            r = cells[(cells.hours == h) & np.isclose(cells.k, kk)].iloc[0]
            M[f"NKCut{w}{suf}"] = f0(r.cstar_months)
            M[f"NKCostCut{w}{suf}"] = f0(r.records_cut_pct)
    return M


# ---------------------------------------------------------------- durability, documentation and faster writing
def durability():
    M = {}
    t = read("breakeven_k.csv")
    for name, h, k, who in (("NRBEPlanS", 12.0, 0.5, "planner"), ("NRBEMktS", 12.0, 0.5, "market"), ("NRBEPlan", 13.0, 0.5, "planner"),
                            ("NRBEMkt", 13.0, 0.5, "market"), ("NRBEHalfK", 12.0, 0.25, "planner"), ("NRBEHalfKRef", 13.0, 0.25, "planner")):
        v = t[(t.variant == "upkeep") & (t.hours == h) & np.isclose(t.k, k) & (t.who == who) & np.isclose(t.cost, 0.05)].breakeven.iloc[0]
        M[name] = f1(v)
    lapse = read("durability_lapse.csv")
    for suf, h in (("", 13.0), ("S", 12.0)):
        x = lapse[(lapse["mode"] == "lapse") & (lapse.continuation == "stationary") & (lapse.hours == h) & np.isclose(lapse.half_life, 20.0)].iloc[0]
        M["NZWinTwentyHi" + suf] = f0(x.cstar_months)
        M["NZWinTwentyLo" + suf] = f0(0.5 * x.cstar_months)
    M["NUpkeepExactMax"] = f4(read("upkeep.csv").stop_minus_lp.abs().max())
    return M


def documentation():
    """Observed documentation read through durability (half-lives fitted to the share of firms that document) and through cost."""
    M = {}
    j = pd.read_csv(INPUTS / "jilpt_by_size.csv")
    M["NRDocShare"] = f1((j.firms_answering * j.document_or_visualize_pct).sum() / j.firms_answering.sum())
    cost = read("cost_reading.csv")
    cost = cost[(cost.S0_source == MANUFACTURING) & (cost.sigma == 0.5)]
    M.update(NRCostFitLo=f0(cost.median_months.min()), NRCostFitHi=f0(cost.median_months.max()))
    fit, fast = read("documentation_fit.csv"), read("documentation_fast.csv")

    def sel(d, variant, sigma):
        return d[(d.variant == variant) & (d.S0_source == MANUFACTURING) & np.isclose(d.sigma, sigma)]
    x = sel(fit, "upkeep", 0.5)
    M.update(NRHLFitLo=f0(x.median_half_life.min()), NRHLFitHi=f0(x.median_half_life.max()),
             NRHLWinLo=f0(100 * x.window.min()), NRHLWinHi=f0(100 * x.window.max()))
    for name, col, fmt in (("NDurPlanVal", "G_planner", f2), ("NRShareFit", "removed_subsidy", f0), ("NRShareFitMkt", "removed_market", f0),
                           ("NDurMktVal", "G_market", f2)):
        M[name + "Lo"], M[name + "Hi"] = fmt(x[col].min()), fmt(x[col].max())
    q = sel(fit, "upkeep", 0.25)
    M.update(NDurFitQLo=f1(q.median_half_life.min()), NDurFitQHi=f1(q.median_half_life.max()))
    y = sel(fast, "upkeep", 0.5)
    M.update(NDurMktValFastLo=f2(y.G_market.min()), NDurMktValFastHi=f2(y.G_market.max()),
             NRFastRecLo=f0(100 * y.market_records.min()), NRFastRecHi=f0(100 * y.market_records.max()))
    b = read("documentation_breakeven.csv")
    b = b[(b.variant == "upkeep") & np.isclose(b.k, 0.5)]
    later, now = b[(b.Pi >= 0.91) & (b.Pi < 1.0)], b[b.Pi >= 1.0]
    for tag, col in (("Plan", "be_planner"), ("Mkt", "be_05")):
        M[f"NDur{tag}LaterLo"], M[f"NDur{tag}LaterHi"] = f1(later[col].min()), f1(later[col].max())
        M[f"NDur{tag}Now"] = rng_to(now[col].min(), now[col].max())
    return M


def faster_writing():
    M = {}
    a = read("faster_writing_aggregate.csv")
    a = a[(a.S0_source == MANUFACTURING) & np.isclose(a.s, 0.2)]

    def agg(half_life, theta):
        x = a[(np.isclose(a.half_life, half_life) if math.isfinite(half_life) else ~np.isfinite(a.half_life)) & np.isclose(a.theta_R, theta)]
        return x.iloc[0]
    for half_life, w in ((20.0, "Twenty"), (math.inf, "NoDate")):
        for theta, tag in ((0.5, "Base"), (0.25, "Half")):
            r = agg(half_life, theta)
            M[f"NFastG{w}{tag}"], M[f"NFastS{w}{tag}"] = f2(r.G), f0(r.share_removed)
    for theta, tag in ((0.5, "Base"), (0.25, "Half")):
        M[f"NFastGTen{tag}"] = small2(agg(10.0, theta).G)
    v = read("faster_writing.csv")

    def short(mode, theta, c):
        z = v[(v.continuation == "stationary") & (v.hours == 12.0) & np.isclose(v.half_life, 10.0) & (v["mode"] == mode)
              & np.isclose(v.theta_R, theta) & np.isclose(v.c, c)]
        return f0(z.share_removed.iloc[0])
    M.update(NFastShortTenBase=short("upkeep", 0.5, 0.05), NFastShortTen=short("upkeep", 0.25, 0.05),
             NFastShortTenGoods=short("common", 0.5, 0.025), NFastShortTenBoth=short("common", 0.25, 0.025))
    return M


# ---------------------------------------------------------------- the market, prices and the transition
def market_and_transition():
    M = {}
    t = read("trainees.csv")

    def trainee(capacity, sigma):
        return t[(t.capacity == capacity) & np.isclose(t.sigma, sigma)].iloc[0]
    M["NTraineePctHalf"] = f0(trainee("13 hours", 0.5).ratio_pct)
    r = trainee("12 hours", 0.5)
    M.update(NTraineeCutS=f0(r.trainee_months), NTraineeCutSRef=f0(r.benchmark_months))
    M["NFixedPointDiff"] = sci(float(np.nanmax(np.abs(read("fixed_point.csv")["diff"]))))
    fp = read("transition/fixed_prices.csv").set_index("hours")
    M.update(NFPGainDiff=pct(abs(fp.loc[13.0].G_diff_ce_pct)), NFPGainDiffS=pct(abs(fp.loc[12.0].G_diff_ce_pct)),
             NFPOutlayInv=pct(fp.loc[13.0].outlay_peak_pct_of_investment),
             NFPCapital=pct(abs(fp.loc[13.0].capital_2040_pct)), NFPCapitalS=pct(abs(fp.loc[12.0].capital_2040_pct)))
    four = read("cells/four_plants.csv")
    four = four[four.cont == "stationary"].set_index("hours")
    M.update(NZPriceMentorThirtyFive=f0(four.loc[13.0, "price_2035"]), NZPriceMentorSeventy=f0(four.loc[13.0, "price_2070"]))
    o = read("cells/outlay_12h.csv").set_index("cont").loc["stationary"]
    M.update(NZOutlayOutS=f1(o.share_of_output_pct), NZOutlayInvS=f0(o.share_of_investment_pct))
    net = read("cells/closures_counted.csv")
    for cont, tag in (("stationary", ""), ("contracting", "Contr")):
        M[f"NZNetG{tag}"] = f3(net[(net.cont == cont) & (net.hours == 13.0) & (net.variant == "net")].iloc[0].G)
    rt = read("records_timing.csv")
    a13 = rt[(rt.hours == 13.0) & rt.records_thousand.notna()].iloc[0]
    a12 = rt[(rt.hours == 12.0) & rt.records_thousand.notna()].iloc[0]
    M.update(NZRecBefore=f0(a13.records_by_2034_pct), NZRecYears=a13.record_years.replace("-", "--"),
             NPrepShareS=f0(100 * a12.prep_hours_2025_millions / a12.avail_hours_2025_millions))
    p = read("transition/paths.csv")
    rec = p.records.astype(str).str.lower() == "true"
    for y, w in ((2025, "TwentyFive"), (2034, "ThirtyFour")):
        r = p[rec & np.isclose(p.hours, 12.0) & (p.year == y)].iloc[0]
        M[f"NTrTotal{w}S"] = f1(r.skills_in_people_pct + r.filled_from_records_pct)
    for suf, h in (("", 13.0), ("S", 12.0)):
        M["NTrRentMax" + suf] = f0(p[rec & np.isclose(p.hours, h)].scarcity_rent_hours.max())
    hz = json.loads((RESULTS / "runs" / "horizon" / "horizon_summary.json").read_text(encoding="utf-8"))["both"]
    M.update(NHzWelf=f3(hz["welfare_within_from_2199"]), NHzCut=f2(hz["change_2299_to_2499_cutoff_months"]),
             NHzWelfChange=f4(hz["change_2299_to_2499_welfare"]))
    hrd = pd.read_excel(RAW / "hrd" / "2025" / "hrd2025_e05.xlsx", header=None)
    row = hrd[hrd[0].astype(str).str.strip() == "製造業"]          # manufacturing: % with a training problem, % of those short of instructors
    share = float(row[2].iloc[0]) * float(row[6].iloc[0]) / 100
    M.update(NRSzero=f1(share), NRSzeroR=f0(share))
    return M


# ---------------------------------------------------------------- the two comparison runs
def closures_at_random(c: Cells):
    r = Cells(RANDOM)
    cuts = {h: MONTHS * r.cutoff(h) for h in HOURS}
    M = dict(NBRandCutM=f0(cuts[13.0]), NBRandCutSM=f0(cuts[12.0]), NBRandCutRangeM=f"{f0(min(cuts.values()))} to {f0(max(cuts.values()))}",
             NBRandOffset=f1(r.get("headline", "Share removed", 13.0)), NBRandOffsetS=f1(r.get("headline", "Share removed", 12.0)))
    isl = read("plants.csv", RANDOM)
    x = isl[(isl.trunc == "truncated") & (isl.ic == "cov") & (isl.S0_source == MANUFACTURING) & isl.s.isin([0.1, 0.2, 0.3])]
    M.update(NBRandGLo=f2(x.G.min()), NBRandGHi=f2(x.G.max()), NBRandShareLo=f0(x.share_removed.min()), NBRandShareHi=f0(x.share_removed.max()))
    y = isl[(isl.trunc == "truncated") & (isl.ic == "full") & (isl.S0_source == MANUFACTURING) & isl.s.isin([0.1, 0.2, 0.3])]
    M.update(NBRandGFullLo=f2(y.G.min()), NBRandGFullHi=f2(y.G.max()))          # every plant mastered in 2025
    return M


def records_held_unused(c: Cells):
    """Records may be kept without a position; the three plants that write ahead of their shortage (12.5, 13, 13.5 hours)."""
    r = Cells(UNUSED)
    later = (12.5, 13.0, 13.5)
    rise = [MONTHS * r.cutoff(h) - MONTHS * c.cutoff(h) for h in later]
    cs = [MONTHS * r.cutoff(h) for h in later]
    cc = [MONTHS * r.cutoff(h, contracting=True) for h in later]
    M = dict(NResRiseLoM=f0(min(rise)), NResRiseHiM=f0(max(rise)), NResCutLoM=f0(min(cs)), NResCutHiM=f0(max(cs)),
             NResCutAboutM=f0(10 * round(float(np.mean(cs)) / 10)), NResCutContrLoM=f0(min(cc)), NResCutContrHiM=f0(max(cc)))
    dG = [abs(r.get("headline", "Value of recording, c = 0.05", h, contracting=o) - c.get("headline", "Value of recording, c = 0.05", h, contracting=o))
          for h in HOURS for o in (False, True)]
    M["NResGMax"] = f3(max(dG))
    u = read("unused_records.csv", UNUSED)
    row = u[(u.continuation == "stationary") & np.isclose(u.hours, 13.0)].iloc[0]
    M.update(NResYearsRef=spans(row.records_written_years), NResUnusedMax=f0(row.max_unused_pct_of_records),
             NResUnusedYears=spans(row.years_unused_above_1e6))
    up = {h: r.get("headline", "Share removed", h) - c.get("headline", "Share removed", h) for h in later}
    M.update(NResShareUpRefWord=WORDS0[int(round(up[13.0]))], NResShareUpHi=f1(up[13.5]))
    return M


def macros():
    c = Cells()
    mu = demography.mu2025()
    M = dict(NSigma=f"{SIGMA:g}")
    for part in (headline(c), stake(c, mu), stationary_rule(mu, demography.mean_vacancy_rate()), pressure(), plants(), technology(),
                 durability(), documentation(), faster_writing(), market_and_transition(), closures_at_random(c), records_held_unused(c),
                 solver_status()):
        assert not set(part) & set(M), sorted(set(part) & set(M))
        M.update(part)
    return M


def main():
    M = macros()
    write_tex("numbers_benchmark", [rf"\newcommand{{\{k}}}{{{M[k]}}}" for k in sorted(M)], "benchmark_numbers")


if __name__ == "__main__":
    main()
