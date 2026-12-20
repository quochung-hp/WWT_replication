"""Market records when a file serves one or two positions (results/benchmark/stockflow/market_files/).

    python solve/market_files.py --market-only [--workers N]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / "solve"))
import stockflow_env

import argparse
import pickle
import time

import numpy as np
import pandas as pd

import headline
import bench
import jobpool
import jobs
from common import SDesign

OUT = stockflow_env.RESULTS / "market_files"
M = 180.0


def tasks(market_only=False):
    T = []
    for rule in (() if market_only else ("f_net", "minus_g")):
        k = headline.mu_ratio(rule)
        d = SDesign(continuation="contracting", end=bench.END, mu_rule=rule)
        for h in (13.0, 12.0):
            T.append(("pair", ("mu_contracting", rule, h), d, h * k, 20.0 * k, dict(phase="market_files")))
    ref = bench.nd("stationary")
    T.append(("market", ("market", "half_20", 12.0), bench.replace(bench.XDesign(continuation="stationary", end=bench.END, half=20.0), a=0.5, c=0.05),
              12.0, (0.5, 0.25), dict(phase="market_files", bisection=False)))
    T.append(("market", ("market", "reuse_1", 13.0), bench.replace(ref, a=2, c=0.20), 13.0, (0.5, 0.25), dict(phase="market_files", bisection=False)))
    T.append(("market", ("market", "reuse_2", 12.0), bench.replace(ref, a=1, c=0.10), 12.0, (0.5, 0.25), dict(phase="market_files", bisection=False)))
    return T


def four(r):
    W = r["weight"]
    V = {k: dict(lo=r[k]["lo"], hi=r[k]["hi"]) for k in ("V00", "Va0", "V01", "Va1")}
    D, G0, G1 = (jobs.gain(V[x], V[y], W) for x, y in (("V01", "V00"), ("Va0", "V00"), ("Va1", "V01")))
    return dict(G=G0["ce"], D=D["ce"], share=100 * (G0["value"] - G1["value"]) / D["value"] if D["value"] > 1e-9 else np.nan,
                status="|".join(r[k]["status"] for k in V))


def rows(out):
    L = []
    for key, r in sorted(out.items(), key=lambda kv: str(kv[0])):
        if key[0] == "mu_contracting":
            f = four(r)
            L.append(dict(cell=f"{key[1]} contracting", hours=key[2], cstar_months=M * r["cut"]["lp_dual"],
                          cstar_bisection_months=M * r["cut"].get("bisection", np.nan) if r["cut"].get("bisection") is not None else np.nan,
                          G=f["G"], D=f["D"], share=f["share"], status=f["status"]))
        else:
            W = r["weight"]
            g = lambda x, y: jobs.gain(x, y, W)["ce"]
            row = dict(cell=key[1], hours=key[2], cost_months=M * r["c"], cstar_months=M * r["cut"]["lp_dual"],
                       planner_value=g(r["Va"], r["V0"]), planner_records=r["rec_planner"],
                       planner_years=f"{min(r['rec_planner_years'])}-{max(r['rec_planner_years'])}" if r["rec_planner_years"] else "")
            for s, mk in r["market"].items():
                row[f"market_records_pct_s{s:g}"] = 100 * mk["rec"] / r["rec_planner"] if r["rec_planner"] > 0 else np.nan
                row[f"market_value_s{s:g}"] = g(mk, r["V0"])
                row[f"subsidy_value_s{s:g}"] = g(r["Va"], mk)
            L.append(row)
    return pd.DataFrame(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--market-only", action="store_true")
    ap.add_argument("--tag", default="")
    A = ap.parse_args()
    stockflow_env.keep_awake()
    OUT.mkdir(parents=True, exist_ok=True)
    (bench.OUT / "ckpt").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    out, log = headline.jobs_run(tasks(A.market_only), A.workers, "extra" + A.tag)
    sfx = f"_{A.tag}" if A.tag else ""
    with open(OUT / f"market_files_raw{sfx}.pkl", "wb") as fh:
        pickle.dump(out, fh)
    jobpool.save_log(OUT / f"market_files_solver_log{sfx}.csv", log)
    df = rows(out)
    df.to_csv(OUT / f"market_files{sfx}.csv", index=False)
    pd.set_option("display.width", 220)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(f"extra checks: {len(out)} cells, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
