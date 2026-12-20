"""Demographic inputs of the annual application: Japanese manufacturing, 2025-2070.

Inputs: data/inputs/demographic_paths.csv (employment by five-year age group at the projection nodes, and departures per
worker-year by age in 2025) and data/inputs/occupational_proxies.csv (the shares of manufacturing jobs that need a handoff,
broad and narrow scope).

At each node, W is employment, M the potential mentors (aged 45-64), x the departure rate of the workforce at the 2025
departure rates by age, and mu = f x with f = 0.5 the share of departures whose position needs a handoff. Required handoffs
are (share) W mu, and a handoff takes 200 hours of a mentor's time. The change in handoffs per potential mentor from 2025 to
2070 is split into the departure mix and the mentor mix by the symmetric (Shapley) decomposition.

Writes manuscript/generated/numbers_demography.tex and output/demography.json.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import INPUTS, OUTPUT, write_tex

SECTOR = "Manufacturing"
F = 0.5                  # share of departures whose position needs a handoff
HOURS_PER_HANDOFF = 200


def inputs():
    base = pd.read_csv(INPUTS / "demographic_paths.csv")
    occ = pd.read_csv(INPUTS / "occupational_proxies.csv").set_index("sector")
    return base[base.sector == SECTOR], occ.loc[SECTOR]


def nodes():
    """Employment, potential mentors and handoffs at the projection nodes."""
    base, occ = inputs()
    jobs = base.pivot(index="year", columns="age_lo", values="employment_thousands")
    exits = base[base.year == 2025].set_index("age_lo").separation_events_per_worker_year
    W = jobs.sum(axis=1)
    M = jobs.loc[:, 45:60].sum(axis=1)
    xbar = (jobs @ exits) / W
    mu = F * xbar
    broad = occ.broad_share * W * mu
    narrow = occ.narrow_share * W * mu
    return dict(W=W, M=M, xbar=xbar, mu=mu, broad=broad, narrow=narrow,
                hours_broad=HOURS_PER_HANDOFF * broad / M, hours_narrow=HOURS_PER_HANDOFF * narrow / M, broad_share=occ.broad_share)


def annual_path(end=2300):
    """Annual workforce and departure exposure, interpolated linearly between the nodes; after 2070 the workforce and its
    composition are held at their 2070 levels (the stationary continuation)."""
    base, _ = inputs()
    jobs = base.pivot(index="year", columns="age_lo", values="employment_thousands")
    jobs = jobs.reindex(range(2025, 2071)).interpolate(method="index")
    exits = base[base.year == 2025].set_index("age_lo").separation_events_per_worker_year
    path = pd.DataFrame(dict(W=jobs.sum(axis=1), exposure=(jobs @ exits) / jobs.sum(axis=1)))
    years = np.arange(2071, end)
    ext = pd.DataFrame(dict(W=np.full(len(years), path.W[2070]), exposure=np.full(len(years), path.exposure[2070])), index=years)
    return pd.concat([path, ext])


def vacancy_rate(end=2300):
    """mu_t = g_t + (1 - g_t) f x_t: the share of the positions held at t-1 that fall vacant at t, either because the position
    closes (g_t, the fall in positions, which are a fixed share of the workforce) or because its holder leaves and the successor
    needs teaching (f x_t)."""
    p = annual_path(end)
    W = (p.W / p.W.iloc[0]).to_numpy()
    g = np.maximum(np.r_[0.0, 1 - W[1:] / W[:-1]], 0.0)
    return pd.Series(g + (1 - g) * F * p.exposure.to_numpy(), index=p.index)


def mean_vacancy_rate(first=2026, last=2069):
    m = vacancy_rate()
    return float(np.mean(m[(m.index >= first) & (m.index <= last)]))


def thousands(x):
    return f"{int(round(x, -2)):,}".replace(",", "{,}")


def macros():
    n = nodes()
    W, M, xbar, mu, broad = n["W"], n["M"], n["xbar"], n["mu"], n["broad"]
    per100 = 100 * broad / M

    def per_mentor(x, m):                       # handoffs per 100 potential mentors
        return 100 * F * n["broad_share"] * x / m
    x0, x1, m0, m1 = xbar[2025], xbar[2070], M[2025] / W[2025], M[2070] / W[2070]
    dep = .5 * ((per_mentor(x1, m0) - per_mentor(x0, m0)) + (per_mentor(x1, m1) - per_mentor(x0, m1)))
    ment = .5 * ((per_mentor(x0, m1) - per_mentor(x0, m0)) + (per_mentor(x1, m1) - per_mentor(x1, m0)))
    return dict(NAWorkforce=f"{W[2025] / 1000:.3f}", NAMentorsA=f"{M[2025] / 1000:.2f}", NAMentorsB=f"{M[2070] / 1000:.2f}",
                NAHandA=thousands(1000 * broad[2025]), NAHandB=thousands(1000 * broad[2070]),
                NAHandFallPct=f"{100 * (1 - broad[2070] / broad[2025]):.0f}",
                NAPerMentorA=f"{per100[2025]:.2f}", NAPerMentorB=f"{per100[2070]:.2f}",
                NAPerMentorRisePct=f"{100 * (per100[2070] / per100[2025] - 1):.0f}",
                NADecompDep=f"{dep:.3f}", NADecompMent=f"{ment:.3f}",
                NAHoursA=f"{n['hours_broad'][2025]:.2f}", NAHoursB=f"{n['hours_broad'][2070]:.2f}",
                NAHoursNarrowA=f"{n['hours_narrow'][2025]:.2f}", NAMu=f"{100 * mu[2025]:.1f}")


def mu2025():
    return float(nodes()["mu"][2025])


def main():
    n = nodes()
    M = macros()
    write_tex("numbers_demography", [rf"\newcommand{{\{k}}}{{{M[k]}}}" for k in sorted(M)], "demography")
    out = dict(mu2025=float(n["mu"][2025]), mean_vacancy_rate_2026_2069=mean_vacancy_rate(),
               nodes={int(y): dict(W=float(n["W"][y]), M=float(n["M"][y]), mu=float(n["mu"][y]), broad=float(n["broad"][y]),
                                   narrow=float(n["narrow"][y]), hours_broad=float(n["hours_broad"][y]),
                                   hours_narrow=float(n["hours_narrow"][y])) for y in n["W"].index})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "demography.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
