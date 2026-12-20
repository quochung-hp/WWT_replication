"""Teaching pressure in seven countries under alternative assumptions
(evidence/out/countries_sensitivity*.csv).
"""
import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(CODE))
import countries_pressure as cp
import numpy as np
import pandas as pd

VARIANTS = ["Baseline: every gross departure counts (f = 0.5 at all ages)", "only departures at 55 and over need a handoff", "retirement five years earlier, mentors 45-59", "nobody works after 65"]


def hours(N, e, x, s, v):
    E = N * e
    if v == VARIANTS[1]:
        y = x.copy()
        y[:7] = 0
        return cp.THETA * cp.F * s * (E @ y) / E[:, 5:9].sum(axis=1)
    if v == VARIANTS[2]:
        y = x.copy()
        y[7] = x[8]
        return cp.THETA * cp.F * s * (E @ y) / E[:, 5:8].sum(axis=1)
    if v == VARIANTS[3]:
        f = e.copy()
        f[9] = 0
        E = N * f
        return cp.THETA * cp.F * s * (E @ x) / E[:, 5:9].sum(axis=1)
    return cp.path(N, e, x, s)["hours"]


def main():
    b, e, x, s = cp.inputs()
    P = cp.load(".")
    rows, paths = [], []
    for c in cp.C.values():
        g = P[P.country == c].pivot(index="year", columns="age", values="population_thousands")[cp.AGE]
        yr = g.index.to_numpy()
        for v in VARIANTS:
            h = hours(g.to_numpy(), e, x, s, v)
            i = 100 * h / h[0]
            rows.append(dict(variant=v, country=c, hours_2025=h[0], i2030=i[5], i2040=i[15], i2050=i[25], i2070=i[45], peak=i.max(), peak_year=int(yr[i.argmax()]), low=i.min(), low_year=int(yr[i.argmin()])))
            paths += [dict(variant=v, country=c, year=int(y), index=float(z)) for y, z in zip(yr, i)]
    ip = b.pivot(index="year", columns="age_lo", values="population_thousands")[cp.AGE]
    for v in VARIANTS[:2]:
        h = hours(ip.to_numpy(), e, x, s, v)
        paths += [dict(variant=v, country="Japan (IPSS)", year=int(y), index=float(100 * z / h[0])) for y, z in zip(ip.index, h)]
        print("Japan, IPSS,", v, dict(zip(ip.index.tolist(), (100 * h / h[0]).round(1).tolist())))
    d, p = pd.DataFrame(rows), pd.DataFrame(paths)
    d.to_csv(cp.OUT / "countries_sensitivity.csv", index=False)
    p.to_csv(cp.OUT / "countries_sensitivity_paths.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "0.92", "axes.axisbelow": True, "pdf.fonttype": 42})
    st = {"Japan": ("black", "-", 2.0), "Korea": ("#1f5fa8", "-", 1.8), "China": ("#b3401c", "-", 1.8), "Italy": ("black", "--", 1.2), "Germany": ("0.45", "-", 1.2), "France": ("0.45", "--", 1.2), "United States": ("0.45", ":", 1.4)}
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.5), sharex=True)
    for ax, v, t in zip(axs, VARIANTS[:2], ("(a) every departure counts (the paper's index)", "(b) only departures at 55 and over count")):
        ends = []
        for c, (col, ls, lw) in st.items():
            g = p[(p.variant == v) & (p.country == c)]
            ax.plot(g.year, g["index"], color=col, ls=ls, lw=lw)
            ends.append((g["index"].iloc[-1], c, col))
        g = p[(p.variant == v) & (p.country == "Japan (IPSS)")]
        ax.plot(g.year, g["index"], color="black", ls="none", marker="o", ms=3, mfc="white", mew=0.9)
        lo, hi = ax.get_ylim()
        gap, last = 0.052 * (hi - lo), -1e9
        for y, c, col in sorted(ends):
            yy = max(y, last + gap)
            ax.annotate(c, (2070, y), xytext=(2071.5, yy), textcoords="data", fontsize=7, color="0.15", va="center", annotation_clip=False)
            last = yy
        ax.set_title(t, loc="left", fontsize=8.5)
        ax.set_xlim(2024, 2071)
        ax.set_xticks([2025, 2040, 2055, 2070])
    axs[0].set_ylabel("hours needed per potential mentor, 2025 = 100")
    fig.text(0.01, 0.005, "Open circles: Japan with the paper's IPSS projection.", fontsize=7, color="0.3")
    fig.subplots_adjust(left=0.075, right=0.9, top=0.92, bottom=0.13, wspace=0.42)
    fig.savefig(cp.OUT / "fig_countries.pdf")
    fig.savefig(cp.OUT / "fig_countries.png", dpi=200)
    pd.set_option("display.width", 200)
    print(d.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
