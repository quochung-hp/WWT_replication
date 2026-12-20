"""Tables of the cell runs (results/benchmark/cell_tables/).

    python solve/cell_tables.py [--cells DIR]

Reads the cells of solve/cells.py (results/benchmark/cell_runs/cells/) and the break-even half-lives of solve/durability.py
(results/benchmark/out/breakeven.csv). Writes:
  closures_counted.csv    the four plants with handoffs that include the positions that close, beside the benchmark
  outlay_12h.csv          the plant already short: outlay on records as a share of gross investment and of output, by year
  four_plants.csv         the four plants without records: value of added hours, mastery, years mentor time is priced, its price
  lp_check.csv            the cutoff from the multiplier linear program, from the formula, and from bisection, every cell
  breakeven_12h_1month.csv  break-even half-lives of a record costing one month of output at the plant already short
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import closure_env  # noqa: F401
from closure_env import HOURS, CONTS, RESULTS
import jobs

OUT = RESULTS / "cell_tables"
MONTHS, HOURS_OUT, PRICED = 180.0, 15 * 1800 / 200, 1e-3


def ranges(ys):
    ys = sorted(int(y) for y in ys)
    if not ys:
        return "none"
    out, a, b = [], ys[0], ys[0]
    for y in ys[1:]:
        if y == b + 1:
            b = y
        else:
            out.append((a, b))
            a = b = y
    out.append((a, b))
    s = ", ".join(f"{x}-{y}" if x != y else f"{x}" for x, y in out)
    return s.replace("-2299", "-")


def four(r):
    W = r["weight"]
    V = {k: dict(lo=r[k]["lo"], hi=r[k]["hi"]) for k in ("V00", "Va0", "V01", "Va1")}
    D, G0, G1, Rg = (jobs.gain(V[x], V[y], W) for x, y in (("V01", "V00"), ("Va0", "V00"), ("Va1", "V01"), ("Va1", "Va0")))
    return dict(G=G0["ce"], D=D["ce"], R=Rg["ce"], share=100 * (G0["value"] - G1["value"]) / D["value"] if D["value"] > 1e-9 else np.nan)


def cell(cells, var, cont, h):
    d = cells / f"pair_{var}_{cont}_{h:g}h"
    s = pickle.load(open(d / "result.pkl", "rb"))
    r = dict(weight=s["weight"], cut=s["cut"], lpform=s["lpform"], extra=s["extra"])
    for e in ("V00", "Va0", "V01", "Va1"):
        r[e] = dict(s["values"][e], **s["summaries"][e])
    r["by_year"] = pd.read_csv(d / "by_year.csv")
    r["cutoffs"] = json.loads((d / "cutoffs.json").read_text(encoding="utf-8"))
    return r


def path(r, econ):
    p = r["by_year"]
    return p[p.economy == econ].set_index("year")


def record_years(r):
    p = path(r, "Va0")
    return ranges(p[p.records_made > 1e-6].index)


def priced(r, econ):
    p = path(r, econ)
    return ranges(p[p.rent_goods_per_lesson > PRICED].index)


def price_hours(r, econ, year):
    return HOURS_OUT * float(path(r, econ).rent_goods_per_lesson.loc[year])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=str(RESULTS / "cell_runs" / "cells"))
    cells = Path(ap.parse_args().cells)
    OUT.mkdir(parents=True, exist_ok=True)

    net = []
    for cont in CONTS:
        for h in HOURS:
            for var in ("benchmark", "net"):
                r = cell(cells, var, cont, h)
                f = four(r)
                net.append(dict(cont=cont, hours=h, variant=var, cstar_months=MONTHS * r["cut"]["lp_dual"], G=f["G"], D=f["D"], R=f["R"],
                                share=f["share"], mastery_no=r["V00"]["mastery_Q_window"], records=record_years(r)))
    pd.DataFrame(net).to_csv(OUT / "closures_counted.csv", index=False)

    oc = []
    for cont in CONTS:
        p = path(cell(cells, "benchmark", cont, 12.0), "Va0")
        p = p[p.records_made > 1e-6]
        for y, x in p.iterrows():
            oc.append(dict(cont=cont, year=int(y), outlay=x.record_outlay, share_of_investment_pct=100 * x.outlay_share_investment,
                           share_of_output_pct=100 * x.outlay_share_output))
    pd.DataFrame(oc).to_csv(OUT / "outlay_12h.csv", index=False)

    fp = []
    for cont in CONTS:
        for h in HOURS:
            r = cell(cells, "benchmark", cont, h)
            row = dict(cont=cont, hours=h, D=four(r)["D"], mastery=r["V00"]["mastery_Q_window"], priced=priced(r, "V00"))
            for y in (2035, 2050, 2070):
                row[f"price_{y}"] = price_hours(r, "V00", y)
            fp.append(row)
    pd.DataFrame(fp).to_csv(OUT / "four_plants.csv", index=False)

    lp = []
    for var in ("benchmark", "net"):
        for cont in CONTS:
            for h in HOURS:
                r = cell(cells, var, cont, h)
                c, e, mo = r["cut"], r["lpform"], r["cutoffs"]["months"]
                lp.append(dict(variant=var, cont=cont, hours=h, lp=mo["lp"], lp_primal=mo["lp_primal"], lpform_lp=mo["lpform_lp"],
                               lpform_clarabel=mo["lpform_clarabel"], lpform_minus_lp=mo["lpform_lp"] - mo["lp"], bisection=mo["bisection"],
                               bisection_minus_lp=mo["bisection"] - mo["lp"], bracket_ok=c["bracket_ok"], lpform_year=2025 + e["lp_date"],
                               kept_every_date=e["positions_kept_every_date"], lessons_every_date=e["lessons_every_date"],
                               users_worth_handoffs=e["record_users_worth_handoffs"]))
    pd.DataFrame(lp).to_csv(OUT / "lp_check.csv", index=False)

    x = pd.read_csv(RESULTS / "out" / "breakeven.csv")
    x = x[(x.who == "planner") & (x.hours == 12.0) & np.isclose(x.cost_months, 1.0) & (x.continuation == "stationary")]
    be = [dict(variant=r.variant, k=r.k, breakeven_half_life=r.breakeven_half_life, rule=r.stationary_rule_half_life,
               rule_over_model_pct=100 * (r.stationary_rule_half_life / r.breakeven_half_life - 1) if np.isfinite(r.breakeven_half_life) else np.nan,
               note=r.note) for _, r in x.iterrows()]
    pd.DataFrame(be).to_csv(OUT / "breakeven_12h_1month.csv", index=False)
    print(f"cell tables written to {OUT}")


if __name__ == "__main__":
    main()
