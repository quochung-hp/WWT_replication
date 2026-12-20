"""The annual economy of Japanese manufacturing: demographic paths and occupational shares (data/inputs/), designs,
and the welfare measures (permanent consumption) used throughout.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, replace, asdict
from itertools import product
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_DIR = ROOT / "data"
sys.path.insert(0, str(HERE))
from gmodel import Planner

INPUT = DATA_DIR / "inputs"
BASE = pd.read_csv(INPUT / "demographic_paths.csv")
OCC = pd.read_csv(INPUT / "occupational_proxies.csv").set_index("sector")
RHO = -np.log(.97)
K0 = .8 * ((.4 / .6) / 15 / (.97 ** (-1) - .97)) ** (1 / .6)
THETA = 200
H = 1800
E0, E1 = .06, .10
MU_RULES = ("f", "f_net", "minus_g")
MU_RULE = os.environ.get("WWT_MU_RULE", "f")
assert MU_RULE in MU_RULES, f"WWT_MU_RULE={MU_RULE!r}: must be one of {MU_RULES}"
CLOSURE_RULES = ("random", "chosen", "chosen_noreserve", "chosen_net", "chosen_idle", "random_noreserve")
RANDOM_RULES = ("random", "random_noreserve")
CLOSURE = os.environ.get("WWT_CLOSURE", "chosen_noreserve")
assert CLOSURE in CLOSURE_RULES, f"WWT_CLOSURE={CLOSURE!r}: must be one of {CLOSURE_RULES}"


def shrink_rate(W):
    W = np.asarray(W, float)
    g = np.r_[1 - W[1:] / W[:-1], 0.0]
    g[-1] = g[-2]
    return g


def handoff_rate(f, exposure, W, rule):
    x = np.asarray(exposure, float)
    if rule == "f":
        return f * x
    g = shrink_rate(W)
    return f * (x - g) if rule == "f_net" else f * x - g


def closure_rate(W):
    W = np.asarray(W, float)
    g = np.r_[0.0, 1 - W[1:] / W[:-1]]
    assert g.min() > -1e-12, "the workforce grows: the vacancy rate is defined for positions that close"
    return np.maximum(g, 0.0)


def vacancy_rate(fx, W):
    g = closure_rate(W)
    return g + (1 - g) * np.asarray(fx, float)


def net_closure_2025(W):
    W = np.asarray(W, float)
    g = 1 - (W[5] / W[0]) ** (1 / 5)
    assert g > -1e-12, "the workforce grows in 2025-30"
    return max(g, 0.0)


def profile(sector):
    cells = BASE[BASE.sector == sector]
    jobs = cells.pivot(index="year", columns="age_lo", values="employment_thousands")
    jobs = jobs.reindex(range(2025, 2071)).interpolate(method="index")
    exits = cells[cells.year == 2025].set_index("age_lo").separation_events_per_worker_year
    return pd.DataFrame(dict(W=jobs.sum(axis=1), M=jobs.loc[:, 45:60].sum(axis=1),
                             exposure=(jobs @ exits) / jobs.sum(axis=1)))


@dataclass(frozen=True)
class Design:
    half: int = 50
    a: float = .5
    c: float = .05
    chi: float = .5
    phi: float = 0
    p: float = 1
    tau: float = .1
    g: float = .05
    step: int = 1
    count: bool = False
    fixed: bool = False
    cap: bool = True
    end: int = 2070
    dR_half: float = math.inf
    dH_half: float = math.inf
    b: float = 0.0
    access: str = "pool"
    f: float = .5


def _rate(half, dt):
    return 0.0 if math.isinf(half) else 1 - 2 ** (-dt / half)


def profile_continued(sector, end, mode):
    base = profile(sector)
    if end <= 2071:
        return base
    assert mode in ("stationary", "contracting"), mode
    g = (base.W[2070] / base.W[2065]) ** (1 / 5) if mode == "contracting" else 1.0
    years = np.arange(2071, end)
    scale = g ** (years - 2070)
    ext = pd.DataFrame(dict(W=base.W[2070] * scale, M=base.M[2070] * scale,
                            exposure=np.full(len(years), base.exposure[2070])), index=years)
    return pd.concat([base, ext])


def planner(design, supply):
    cont = getattr(design, "continuation", "none")
    if cont == "none":
        assert design.end <= 2071, "the demographic profile ends in 2070; set a continuation to go further"
        path = profile("Manufacturing").loc[:design.end - 1]
    else:
        path = profile_continued("Manufacturing", design.end, cont).loc[:design.end - 1]
    pop = path.W.iloc[0]
    W = path.W.to_numpy() / pop
    M = path.M.to_numpy() / pop
    rule = getattr(design, "mu_rule", None) or MU_RULE
    assert rule in MU_RULES, rule
    closure = getattr(design, "closure", None) or CLOSURE
    assert closure in CLOSURE_RULES, closure
    if closure in RANDOM_RULES:
        mu = design.f * path.exposure.to_numpy() if rule == "f" else handoff_rate(design.f, path.exposure, path.W, rule)
        if design.fixed:
            M = W * M[0]
            mu = np.full_like(mu, mu[0])
        fx = mu
    else:
        assert rule == "f", "mu_rule belongs to random closure; chosen closure sets the handoff rate itself"
        fx = design.f * path.exposure.to_numpy()
        if design.fixed:
            M = W * M[0]
            fx = np.full_like(fx, fx[0])
        if closure == "chosen_net":
            g25 = net_closure_2025(path.W.to_numpy())
            fx = fx.copy()
            scale = (fx[0] - g25) / fx[0]
            fx[0] = fx[0] - g25
            supply = supply * scale
            mu = fx
        else:
            mu = vacancy_rate(fx, path.W.to_numpy())
    Q = OCC.loc["Manufacturing", "broad_share"] * W
    half = design.half
    if getattr(design, "no_decay", False):
        assert math.isinf(design.dH_half) and math.isinf(design.dR_half) and design.b == 0, design
        half = math.inf
    d = 2 ** (-1 / half)
    dt = design.step

    def blocks(x):
        return x.reshape(-1, dt)
    counts = blocks(mu).sum(axis=1)
    probability = -np.expm1(np.log1p(-blocks(mu)).sum(axis=1)) if dt > 1 else mu
    block_W = blocks(W).mean(axis=1)
    block_Q = blocks(Q).mean(axis=1)
    if dt > 1 and closure in ("chosen", "chosen_noreserve", "chosen_idle"):
        cov_k = np.minimum(block_Q, block_W) if design.cap else block_W
        g_k = np.maximum(0.0, 1 - cov_k / np.r_[Q[0], cov_k[:-1]])
        taught_k = blocks(fx).sum(axis=1) if design.count else -np.expm1(np.log1p(-blocks(fx)).sum(axis=1))
        counts = probability = g_k + (1 - g_k) * taught_k
    renewal = blocks((1 - d) * Q) @ (d ** np.arange(dt - 1, -1, -1))
    if getattr(design, "nu_off", False):
        renewal = np.zeros_like(renewal)
    dK = 0.0 if getattr(design, "dK_off", False) else 1 - d ** dt
    disc = getattr(design, "disc_extra", 1.0)
    weights = blocks(W * (.97 * disc) ** np.arange(len(W)) / 15).sum(axis=1)
    beta = np.exp(-RHO * dt)
    cover = np.minimum(block_Q, block_W) if design.cap else block_W
    buy_k = float(getattr(design, "buy_k", 0.0) or 0.0)
    extra = {} if buy_k <= 0 else dict(buy=buy_k * THETA / (H * dt))
    for key in ("law", "successor", "close_records"):
        if getattr(design, key, None) is not None:
            extra[key] = getattr(design, key)
    extra["closure"] = "random" if closure in RANDOM_RULES else "chosen"
    extra["reserve"] = closure not in ("chosen_noreserve", "chosen_idle", "random_noreserve")
    if closure == "chosen_idle":
        extra["idle"] = True
    rbar = float(getattr(design, "rbar", 0.0) or 0.0)
    if rbar > 0:
        extra["rcap"] = rbar * dt * block_Q
    P = Planner(block_W, blocks(supply * M).sum(axis=1), K0, counts if design.count else probability,
                a=design.a, beta=beta, cover=cover, lam=1 - design.phi, dK=dK,
                dH=_rate(design.dH_half, dt), dR=_rate(design.dR_half, dt), b=design.b, nu=renewal, U0=Q[0], R0=0.0,
                partial_access=design.access, s=dt / 15, kd=beta, weights=weights if (dt > 1 or disc != 1.0) else None,
                p=design.p, tau=design.tau, g=design.g, ell=.5, k=design.chi * THETA / (H * dt),
                mu_report=probability, Q=block_Q, **extra)
    if closure in RANDOM_RULES:
        P.taught = P.m.copy()
    else:
        P.taught = (blocks(fx).sum(axis=1) if design.count else -np.expm1(np.log1p(-blocks(fx)).sum(axis=1))) if dt > 1 else fx.copy()
    P.closure_rule = closure
    return P, np.arange(2025, design.end, dt), counts, pop * 1000, blocks(mu * Q).sum(axis=1)


def interval(a, b):
    return a["lo"] - b["hi"], a["hi"] - b["lo"]


def ce(difference, weight):
    return 100 * np.expm1(difference / weight)


class Audit:
    def __init__(self):
        self.cache, self.checks = {}, []

    def solve(self, design, supply):
        key = (design, supply)
        if key in self.cache:
            return self.cache[key]
        obj, years, counts, pop, demand = planner(design, supply)
        base = obj.solve(0, False)
        opt = obj.solve(design.c, True)
        dual, ratio = obj.cutoff(base["grad0"], base["lam"])
        cases = [("below", .8 * dual), ("above", 1.2 * dual + 1e-5)] if dual > 0 else [("positive", design.c)]
        for side, price in cases:
            trial = opt if price == design.c else obj.solve(price, True)
            tangent = obj.upper_gain(base, price)
            raw_lo, raw_hi = interval(trial, base)
            lo = max(raw_lo, base["lo"] - base["hi"])
            hi = min(raw_hi, base["hi"] - base["lo"] + max(0, tangent))
            self.checks.append(dict(**asdict(design), supply=supply, side=side, price=price, cutoff=dual, ratio=ratio,
                                    gain_lower=lo, gain_upper=hi, tangent_difference=tangent, status=trial["status"],
                                    bracket_resolved=lo > 0 if side == "below" else lo <= 0 and tangent < 1e-8,
                                    mass_error=trial["balance"], residual=trial["residual"]))
        self.cache[key] = (base, opt, dual, sum(obj.weight), obj)
        return self.cache[key]

    def pair(self, label, design):
        b0, a0, c0, den, obj = self.solve(design, E0)
        b1, a1, c1, den1, _ = self.solve(design, E1)
        assert den == den1
        _, years, counts, pop, demand = planner(design, E0)
        row = dict(case=label, **asdict(design), E0=E0, E1=E1, cstar0=c0, cstar1=c1, weight=den)
        for key, res in [("V00", b0), ("Va0", a0), ("V01", b1), ("Va1", a1)]:
            row[key] = res["lo"]
            row[key + "_hi"] = res["hi"]
            tr = res["trace"]
            row[key + "_mastery_pct_W"] = 100 * np.mean(tr["q"] / tr["W"])
            row[key + "_mastery_pct_Q"] = 100 * np.mean(tr["q"] / tr["Qbar"])
            row[key + "_output_annual"] = np.mean(tr["output"]) / design.step
            row[key + "_consumption_annual"] = np.mean(tr["C"]) / design.step
            row[key + "_new_records"] = sum(tr["r"])
            row[key + "_q_W_2025"] = tr["q"][0] / tr["W"][0]
            row[key + "_direct_hours_2025"] = tr["resource_handoffs"][0] * tr["u"][0] * THETA * pop
            row[key + "_prep_hours_2025"] = design.a * tr["r"][0] * THETA * pop
            row[key + "_available_hours_2025"] = tr["E"][0] * THETA * pop
        for key, x, y in [("D", b1, b0), ("G0", a0, b0), ("G1", a1, b1), ("Rgain", a1, a0)]:
            lo, hi = interval(x, y)
            assert hi >= -1e-10
            row[key] = x["lo"] - y["lo"]
            row[key + "_lo"] = max(0, lo)
            row[key + "_hi"] = max(0, hi)
            row[key + "_resolved"] = lo > 0
            for suffix in ("_lo", "_hi"):
                row[key + "_CE" + suffix] = ce(row[key + suffix], den)
        row["identity_error"] = abs(row["Rgain"] - (row["D"] - row["G0"] + row["G1"]))
        assert row["identity_error"] < 1e-10
        row["net_offset"] = np.nan
        if row["D_lo"] > 0:
            row["net_offset"] = (row["G0"] - row["G1"]) / row["D"]
            nums = (row["G0_lo"] - row["G1_hi"], row["G0_hi"] - row["G1_lo"])
            bounds = [v / dd for v, dd in product(nums, (row["D_lo"], row["D_hi"]))]
            row["offset_lo"], row["offset_hi"] = min(bounds), max(bounds)
        return row


MAIN_CASES = [("reference", {}), ("output_075", dict(p=.75)), ("output_125", dict(p=1.25)),
              ("learner_900", dict(tau=1 / 30)), ("learner_450", dict(tau=1 / 60)),
              ("reuse_1", dict(a=2, c=.20)), ("reuse_2", dict(a=1, c=.10)),
              ("half_life_20", dict(half=20)), ("supplement_50", dict(phi=.5)),
              ("fixed_composition", dict(fixed=True))]
CLOCK_CASES = [("annual", {}), ("block_probability", dict(step=5)), ("block_count", dict(step=5, count=True))]


def capacity_prices(reference, audit):
    brackets, policies, trials = [], [], []
    for name, design in [("reference", reference), ("half_life_20", replace(reference, half=20))]:
        base, recorded, _, weight, _ = audit.solve(design, E0)
        high, years, counts, pop, demand = planner(design, E1)
        low, *_ = planner(design, E0)
        extra = (high.E - low.E) * THETA

        def solve(rate, records, high=high, design=design, extra=extra):
            return high.solve(design.c if records else 0, records, extra * rate)
        ordinary = high.s * high.W ** .6 * (high.K0 * high.beta ** np.arange(high.t)) ** .4 / .6
        max_safe = .95 * min(ordinary / extra)
        upper_prices, lower_prices = [], []
        for records, at_low in [(False, base), (True, recorded)]:
            def gains(rate):
                return interval(solve(rate, records), at_low)
            initial = gains(0.)
            left, right = 0., min(.005, max_safe)
            right_result = gains(right)
            status = "bracketed"
            if initial[0] <= 0:
                status = "zero or unresolved at no charge"
            elif right_result[1] >= 0:
                status = "upper price unresolved inside feasible search"
            if right_result[1] < 0:
                while right - left > 1e-8:
                    mid = (right + left) / 2
                    lo, hi = gains(mid)
                    if lo > 0:
                        left = mid
                    elif hi < 0:
                        right = mid
                    else:
                        break
            upper = right if right_result[1] < 0 else np.nan
            lower_prices.append(left)
            upper_prices.append(upper)
            brackets.append(dict(case=name, records=records, lower=left, upper=upper, status=status,
                                 lower_gain_bound=gains(left)[0], upper_gain_bound=gains(right)[1],
                                 extra_hours_2025=extra[0] * pop, extra_hours_total=extra.sum() * pop))
        for row in brackets[-2:]:
            row["relative_fall_low"] = 1 - upper_prices[1] / lower_prices[0] if lower_prices[0] > 0 else np.nan
            row["relative_fall_high"] = 1 - lower_prices[1] / upper_prices[0] if upper_prices[0] > 0 else np.nan
        trials.append((name, design, base, recorded, weight, solve))
    without = [r for r in brackets if not r["records"]]
    with_records = [r for r in brackets if r["records"]]
    common_low = max(r["upper"] for r in with_records)
    common_high = min(r["lower"] for r in without)
    comparable = all(r["status"] == "bracketed" for r in brackets) and common_low < common_high
    for name, design, base, recorded, weight, solve in trials if comparable else []:
        rate = (common_low + common_high) / 2
        capacity = solve(rate, False)
        both = solve(rate, True)
        choices = {"neither": base, "records": recorded, "capacity": capacity, "both": both}
        for label, entry in choices.items():
            lo, hi = interval(entry, base) if label != "neither" else (0, 0)
            policies.append(dict(case=name, choice=label, supply_price=rate, value_lo=entry["lo"],
                                 value_hi=entry["hi"], CE_lo=ce(lo, weight), CE_hi=ce(hi, weight),
                                 status=entry["status"],
                                 possibly_best=entry["hi"] >= max(x["lo"] for x in choices.values())))
    return pd.DataFrame(brackets), pd.DataFrame(policies)


SENS_LABELS = [("reference", "Reference"), ("output_075", "Skilled output $p=0.75$"),
               ("output_125", "Skilled output $p=1.25$"), ("learner_900", "Successor's time 900 hours"),
               ("learner_450", "Successor's time 450 hours"), ("reuse_1", "A file serves one position"),
               ("reuse_2", "A file serves two positions"), ("half_life_20", "Knowledge half-life 20 years"),
               ("supplement_50", r"Half a lesson of help, $\lambda=1/2$"),
               ("fixed_composition", "Fixed 2025 age composition")]
CLOCK_LABEL = ("block_count", "Five-year dates, expected handoffs")


def f3(x):
    if abs(x) < 5e-4:
        return "0"
    s = f"{x:.3f}"
    return s[1:] if s.startswith("0.") else s


def sens_row(label, r):
    g0 = f3(r["G0_CE_lo"]) if r["G0_resolved"] else "--"
    off = f"{100 * r['net_offset']:.1f}" if r["G0_resolved"] else "--"
    return f"{label} & {f3(r['cstar0'])} & {f3(r['D_CE_lo'])} & {g0} & {f3(r['Rgain_CE_lo'])} & {off}\\\\"


def sens_rows(main, clock):
    m = main.set_index("case")
    rows = [sens_row(lab, m.loc[key]) for key, lab in SENS_LABELS]
    rows.append(sens_row(CLOCK_LABEL[1], clock.set_index("case").loc[CLOCK_LABEL[0]]))
    return rows


def run_27nov(prices=True):
    audit = Audit()
    ref = Design()
    main = pd.DataFrame([audit.pair(n, replace(ref, **ch)) for n, ch in MAIN_CASES])
    clock = pd.DataFrame([audit.pair(n, replace(ref, **ch)) for n, ch in CLOCK_CASES])
    out = dict(main=main, clock=clock, audit=audit)
    if prices:
        out["brackets"], out["policies"] = capacity_prices(ref, audit)
    return out
