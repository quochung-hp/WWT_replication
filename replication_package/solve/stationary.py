"""The stationary rule against the linear program and bisection in fixed-price economies
(results/benchmark/stockflow/stationary/stationary.csv). Reads output/demography.json.
"""
import stockflow_env
import json
import math
import time

import numpy as np
import pandas as pd

from fixedprice import FixedSF

OUT = stockflow_env.RESULTS / "stationary"
PI_M, B_M = 6.7, 24.9


def economy(mu, beta, T, pi, b, lam, chi, decline=1.0):
    t = np.arange(T)
    Lam = beta ** t
    E = 0.9 * mu * decline ** t
    return FixedSF(T, np.full(T, mu), E, pi * Lam, b * Lam, Lam, np.ones(T), np.full(T, 2.0), 1.0, theta=1.0, thR=chi * lam, lam=lam)


def formula(mu, beta, pi, b, lam, chi, T=math.inf):
    G = pi / (1 - beta * (1 - mu)) - b
    S = mu * ((1 - beta ** T) / (1 - beta) if math.isfinite(T) else 1 / (1 - beta))
    return max(0.0, lam * G * (S - chi)), G


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    xbar = json.loads((stockflow_env.PKG / "output" / "demography.json").read_text(encoding="utf-8"))["mu2025"] * 2
    cases = [("relay, every position changes hands each date", 1.0, 0.97 ** 15, 31, 15.0),
             (f"gradual, {50 * xbar:.2f}% a year (f = 0.5)", 0.5 * xbar, 0.97, 450, 1.0),
             (f"gradual, {100 * xbar:.2f}% a year (f = 1)", xbar, 0.97, 450, 1.0)]
    rows = []
    for name, mu, beta, T, years in cases:
        pi, b = PI_M / 180 * years, B_M / 180
        for lam, chi in ((1.0, 0.25), (1.0, 0.5), (1.0, 1.0), (0.5, 0.5)):
            for decline in ((1.0, 0.99) if mu == 1.0 else (1.0,)):
                F = economy(mu, beta, T, pi, b, lam, chi, decline)
                dual, primal = F.cstar_lp()
                f_T, G = formula(mu, beta, pi, b, lam, chi, T)
                f_inf, _ = formula(mu, beta, pi, b, lam, chi)
                bis = F.cstar_bisect(hi=max(4 * f_inf, 1.0), tol=1e-8)
                base = F.lp(0.0, records=False)
                untaught = F.mu * (np.r_[1.0, base["u"][:-1]]) - base["y"]
                rows.append(dict(economy=name, mu=mu, beta=beta, T=T, lam=lam, chi=chi, mentor_hours="constant" if decline == 1.0 else "falling 1% a date",
                                 Gamma_months=180 * G, lesson_price_date1_months=180 * base["gam"][0], formula_inf=f_inf, formula_T=f_T,
                                 lp=dual, lp_primal=primal, bisection=bis, months_lp=180 * dual, months_formula=180 * f_inf,
                                 gap_lp_formula_T=abs(dual - f_T), gap_lp_bisection=abs(dual - bis),
                                 untaught_every_date=bool((untaught[:-1] > 1e-10).all()), dates_all_taught=int(np.sum(untaught[:-1] <= 1e-10))))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "stationary.csv", index=False)
    pd.set_option("display.width", 250)
    print(df[["economy", "lam", "chi", "mentor_hours", "Gamma_months", "lesson_price_date1_months", "months_formula", "months_lp", "gap_lp_formula_T",
              "gap_lp_bisection", "untaught_every_date", "dates_all_taught"]].to_string())
    print(f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
