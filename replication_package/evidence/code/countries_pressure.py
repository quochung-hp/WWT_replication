"""Teaching pressure in seven countries from the UN population projections
(evidence/out/countries_*.csv).
"""
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
REPO = CODE.parents[1]
DATA, OUT = CODE.parent / "data", CODE.parent / "out"
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

C = {"Japan": "Japan", "Republic of Korea": "Korea", "China": "China", "Germany": "Germany", "Italy": "Italy", "France": "France", "United States of America": "United States"}
AGE = [20, 25, 30, 35, 40, 45, 50, 55, 60, 65]
F, THETA = 0.5, 200.0
INP = REPO / "data" / "inputs"
SLACK = 13.0 / 12.350787


def inputs():
    b = pd.read_csv(INP / "demographic_paths.csv")
    b = b[b.sector == "Manufacturing"]
    j = b[b.year == 2025].set_index("age_lo").loc[AGE]
    s = float(pd.read_csv(INP / "occupational_proxies.csv").set_index("sector").loc["Manufacturing", "broad_share"])
    return b, j.employment_per_resident.to_numpy(), j.separation_events_per_worker_year.to_numpy(), s


def load(folder):
    p = DATA / "wpp2024_seven_countries.csv"
    if not p.exists():
        x = pd.read_csv(Path(folder) / "wpp2024_5y_medium.csv.gz", usecols=["Location", "Variant", "Time", "AgeGrpStart", "PopTotal"], low_memory=False)
        x = x[x.Location.isin(C) & (x.Variant == "Medium") & x.Time.between(2025, 2070) & (x.AgeGrpStart >= 20)]
        x["age"] = np.minimum(x.AgeGrpStart.astype(int), 65)
        x = x.groupby(["Location", "Time", "age"]).PopTotal.sum().reset_index()
        x["country"] = x.Location.map(C)
        x[["country", "Time", "age", "PopTotal"]].rename(columns={"Time": "year", "PopTotal": "population_thousands"}).to_csv(p, index=False)
    return pd.read_csv(p)


def path(N, e, x, s):
    E = N * e
    W, M = E.sum(axis=1), E[:, 5:9].sum(axis=1)
    xbar, m = (E @ x) / W, M / W
    mu = F * xbar
    hand = mu * s * W
    return dict(workforce=W, mentors=M, handoff_rate=100 * mu, positions=s * W, handoffs=hand, per100=100 * hand / M, hours=THETA * hand / M, xbar=xbar, m=m)


def decompose(p, i, j, s):
    k = 100 * F * s
    x0, x1, m0, m1 = p["xbar"][i], p["xbar"][j], p["m"][i], p["m"][j]
    dep = k * 0.5 * ((x1 - x0) / m0 + (x1 - x0) / m1)
    men = k * 0.5 * (x0 * (1 / m1 - 1 / m0) + x1 * (1 / m1 - 1 / m0))
    return dep, men


def short_share(r, S0=0.844 * 0.640, sd=0.2, lo=0.5, hi=2.0):
    a, b = np.log(lo), np.log(hi)
    above = lambda x, mu: (norm.cdf((b - mu) / sd) - norm.cdf((np.clip(x, a, b) - mu) / sd)) / (norm.cdf((b - mu) / sd) - norm.cdf((a - mu) / sd))
    mu = brentq(lambda z: above(0.0, z) - S0, -1, 1)
    return np.array([above(-np.log(v), mu) for v in r])


def main(folder):
    b, e, x, s = inputs()
    P = load(folder)
    rows, summ = [], []
    ip = b.pivot(index="year", columns="age_lo", values="population_thousands")[AGE]
    emp = b.pivot(index="year", columns="age_lo", values="employment_thousands")[AGE]
    pj = path(ip.to_numpy(), e, x, s)
    print("IPSS check", [round(float(pj[k][0]), 3) for k in ("workforce", "mentors", "handoff_rate", "handoffs", "hours")], "2040", round(float(pj["hours"][3]), 3), "2070", round(float(pj["hours"][-1]), 3),
          "max |employment - file|", float(np.abs(ip.to_numpy() * e - emp.to_numpy()).max()))
    d0 = decompose(pj, 0, -1, s)
    print("decomposition 2025-2070, IPSS: departure mix", round(d0[0], 4), "mentor mix", round(d0[1], 4), "sum", round(sum(d0), 4))
    for c in C.values():
        g = P[P.country == c].pivot(index="year", columns="age", values="population_thousands")[AGE]
        yr = g.index.to_numpy()
        p = path(g.to_numpy(), e, x, s)
        q = path(g.to_numpy() * 7.3, e, x, s)
        assert np.abs(q["hours"] / p["hours"] - 1).max() < 1e-12
        idx = 100 * p["hours"] / p["hours"][0]
        sh = short_share(p["hours"] / p["hours"][0])
        rows += [dict(country=c, year=int(y), **{k: float(v[i]) for k, v in p.items()}, index=float(idx[i]), share_short_illustrative=100 * float(sh[i])) for i, y in enumerate(yr)]
        k = int(np.argmax(idx))
        i70, i40 = list(yr).index(2070), list(yr).index(2040)
        dp, mp = decompose(p, 0, k, s)
        d7, m7 = decompose(p, 0, i70, s)
        f = 100 / p["per100"][0]
        cross = [int(y) for y, v in zip(yr, idx) if v >= 100 * SLACK]
        summ.append(dict(country=c, hours_2025=p["hours"][0], mentor_share_2025=100 * p["m"][0], index_2030=idx[list(yr).index(2030)], index_2040=idx[i40], index_2050=idx[list(yr).index(2050)], peak=idx[k], peak_year=int(yr[k]), index_2070=idx[i70], trough_after=float(idx[1:].min()),
                         dep_to_peak=f * dp, mentor_to_peak=f * mp, dep_to_2070=f * d7, mentor_to_2070=f * m7, dep70_handoffs=d7, mentor70_handoffs=m7, first_year_above_slack=cross[0] if cross else np.nan, years_above_slack=len(cross),
                         short_2025=100 * sh[0], short_2040=100 * sh[i40], short_peak=100 * sh.max(), short_2070=100 * sh[i70]))
    D, T = pd.DataFrame(rows), pd.DataFrame(summ)
    D.to_csv(OUT / "countries_pressure.csv", index=False)
    T.to_csv(OUT / "countries_summary.csv", index=False)
    un = D[D.country == "Japan"].set_index("year")
    J = pd.DataFrame(dict(ipss_hours=pj["hours"], ipss_index=100 * pj["hours"] / pj["hours"][0]), index=ip.index)
    J["un_hours"], J["un_index"] = un.hours.reindex(J.index), un["index"].reindex(J.index)
    J["gap_index"] = J.un_index - J.ipss_index
    J["ipss_workforce"], J["un_workforce"] = pj["workforce"], un.workforce.reindex(J.index)
    J.to_csv(OUT / "countries_japan_check.csv")
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 40)
    print(T.round(2).T.to_string())
    print(J.round(3).to_string(), "\nlargest index gap", J.gap_index.abs().max())
    style = {"Japan": "thick,black,mark=*,mark size=1.0pt", "Korea": "thick,black,dashed", "China": "thick,black!55", "Germany": "black,densely dotted,thick", "Italy": "thick,black!55,dashed", "France": "black!35,thick", "United States": "black!35,thick,densely dotted"}
    L = ["% Generated by evidence/code/countries_pressure.py - do not edit.", r"\begin{tikzpicture}",
         r"\begin{axis}[width=0.62\textwidth,height=6.2cm,xmin=2023,xmax=2072," + f"ymin={5 * np.floor(D['index'].min() / 5):.0f},ymax={5 * np.ceil(D['index'].max() / 5):.0f}" + r",xtick={2025,2040,2055,2070},xticklabel style={/pgf/number format/1000 sep=},",
         r"  ylabel={hours needed per potential mentor, 2025 = 100},ylabel style={font=\footnotesize},tick label style={font=\footnotesize},legend style={font=\scriptsize,draw=none,at={(1.02,0.5)},anchor=west},legend cell align=left]"]
    for c in C.values():
        g = D[(D.country == c) & ((D.year - 2025) % 5 == 0)]
        L.append(rf"\addplot[{style[c]}] coordinates {{" + "".join(f"({int(y)},{v:.1f})" for y, v in zip(g.year, g["index"])) + "};")
    L += [r"\legend{" + ",".join(C.values()) + "}", r"\end{axis}", r"\end{tikzpicture}"]
    (OUT / "fig_pressure_countries.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
