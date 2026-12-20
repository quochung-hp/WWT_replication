"""Retention schedules: eight added hours a year in different windows (results/benchmark/runs/timing/).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

import batch_env
from common import RESULTS, NDesign, LOG_FIELDS, write_csv
import jobs
import annual

OUT = RESULTS / "timing"
END = 2300
SCHED = (13.0, 12.0, 12.5, 13.5)
VARIANTS = ("a", "b", "c", "d")
LABEL = {"a": "(a) +8 h every year", "b": "(b) +8 h in 2025–34", "c": "(c) +8 h from 2035", "d": "(d) (b)'s discounted total, spread"}


def schedules(h, cont):
    prof = annual.profile_continued("Manufacturing", END, cont).loc[:END - 1]
    years = prof.index.to_numpy()
    M = prof.M.to_numpy()
    disc = 0.97 ** np.arange(len(years))
    early = years <= 2034
    x = 8.0 * np.sum(disc[early] * M[early]) / np.sum(disc * M)
    base = np.full(len(years), h)
    return dict(a=base + 8.0, b=base + 8.0 * early, c=base + 8.0 * (~early), d=base + x), x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    A = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    tasks, spread = [], {}
    for cont in ("contracting", "stationary"):
        for h in SCHED:
            E1s, x = schedules(h, cont)
            spread[(cont, h)] = x
            for v in VARIANTS:
                tasks.append(("pair", (cont, h, v), NDesign(continuation=cont, end=END), h, E1s[v],
                              dict(phase="6", paths=True, cut=(v == "a"))))
    R, LOG = jobs.run_pool(tasks, A.workers, "phase 6")
    write_csv(OUT / "solver_log.csv", LOG, LOG_FIELDS)
    rows, recs, hours = [], [], []
    for (cont, h, v), r in R.items():
        W = r["weight"]
        V = {k: dict(lo=r[k]["lo"], hi=r[k]["hi"]) for k in ("V00", "Va0", "V01", "Va1")}
        D_, G0, G1, Rg = (jobs.gain(V[a], V[b], W) for a, b in (("V01", "V00"), ("Va0", "V00"), ("Va1", "V01"), ("Va1", "Va0")))
        obj = {k: r[k]["obj"] for k in V}
        scs = {k: r[k]["scs_obj"] for k in V}
        lhs_scs = scs["Va1"] - scs["Va0"]
        rhs = (obj["V01"] - obj["V00"]) - (obj["Va0"] - obj["V00"]) + (obj["Va1"] - obj["V01"])
        rows.append(dict(continuation=cont, hours=h, variant=v, label=LABEL[v], spread_hours=spread[(cont, h)] if v == "d" else np.nan,
                         D_ce=D_["ce"], D_ce_lo=D_["ce_lo"], D_ce_hi=D_["ce_hi"], G_E_ce=G0["ce"], G_E_ce_lo=G0["ce_lo"], G_E_ce_hi=G0["ce_hi"],
                         G_E1_ce=G1["ce"], G_E1_ce_lo=G1["ce_lo"], G_E1_ce_hi=G1["ce_hi"], Va_gain_ce=Rg["ce"], Va_gain_ce_lo=Rg["ce_lo"],
                         Va_gain_ce_hi=Rg["ce_hi"],
                         identity_residual_clarabel=abs((obj["Va1"] - obj["Va0"]) - rhs),
                         identity_residual_cross_solver=abs(lhs_scs - rhs) if None not in scs.values() else np.nan,
                         identity_residual_cross_solver_rel=abs(lhs_scs - rhs) / max(abs(rhs), 1e-12) if None not in scs.values() else np.nan,
                         complements=G1["value"] > G0["value"],
                         relation=("complements" if G1["lo"] > G0["hi"] else "substitutes" if G0["lo"] > G1["hi"]
                                   else "not resolved"),
                         G_E1_minus_G_E=G1["value"] - G0["value"],
                         share_removed_pct=100 * (G0["value"] - G1["value"]) / D_["value"] if D_["value"] > 0 else np.nan,
                         records_E_thousand=r["Va0"]["records_total_thousand"], records_E1_thousand=r["Va1"]["records_total_thousand"],
                         cstar_E=r.get("cut", {}).get("lp_dual")))
        for p in r.get("paths", []):
            if p["economy"] in ("Va0", "Va1", "V00", "V01"):
                hours.append(dict(continuation=cont, hours_base=h, variant=v, economy=p["economy"], year=p["year"],
                                  records_thousand=p["records_positions"] / 1e3, teaching_hours_millions=p["teaching_hours"] / 1e6,
                                  preparation_hours_millions=p["preparation_hours"] / 1e6, help_hours_millions=p["help_hours"] / 1e6,
                                  available_hours_millions=p["available_hours"] / 1e6, mastery_pct_Q=p["mastery_pct_Q"]))
    Tb = pd.DataFrame(rows).sort_values(["continuation", "hours", "variant"])
    Tb.to_csv(OUT / "timing.csv", index=False)
    Hy = pd.DataFrame(hours)
    Hy.to_csv(OUT / "hours_by_year.csv", index=False)
    rec = Hy[(Hy.economy.isin(["Va0", "Va1"])) & (Hy.records_thousand > 1e-3)]
    rec.to_csv(OUT / "records_by_year.csv", index=False)
    summary = dict(seconds=time.time() - t0, jobs=len(tasks), problems_logged=len(LOG),
                   max_identity_residual_clarabel=float(Tb.identity_residual_clarabel.max()),
                   max_identity_residual_cross_solver=float(Tb.identity_residual_cross_solver.max()),
                   max_identity_residual_cross_solver_rel=float(Tb.identity_residual_cross_solver_rel.max()),
                   spread_hours={f"{k[0]}|{k[1]}": v for k, v in spread.items()})
    (OUT / "timing.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
