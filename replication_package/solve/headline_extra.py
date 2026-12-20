"""Solves the headline cells under the contracting continuation, with refined solves where needed, and adds
them to results/benchmark/out/headline_raw.pkl.
"""
import batch_env
import argparse
import json
import pickle
from dataclasses import replace

import numpy as np
import pandas as pd

import bench
import jobs
from batch_env import OUTD, S2, backup, pair_refined, pool


def tasks():
    ref = bench.nd("stationary")
    T = [(("headline", 12.5), ref, 12.5, 20.0, dict(phase="headline_extra", paths=True)),
         (("headline_contracting", 12.5), bench.nd("contracting"), 12.5, 20.0, dict(phase="headline_extra", paths=True))]
    for h in (13.0, 12.0):
        T.append((("sensitivity", "block_count", h), replace(ref, step=5, count=True), h, 20.0, dict(phase="headline_extra")))
    return T


def brief(r):
    W = r["weight"]
    V = {k: dict(lo=r[k]["lo"], hi=r[k]["hi"]) for k in ("V00", "Va0", "V01", "Va1")}
    D, G0, G1, Rg = (jobs.gain(V[x], V[y], W) for x, y in (("V01", "V00"), ("Va0", "V00"), ("Va1", "V01"), ("Va1", "Va0")))
    out = dict(cstar_months=180 * r["cut"]["lp_dual"], bisection_months=180 * r["cut"].get("bisection", np.nan), G=G0["ce"], D=D["ce"], R=Rg["ce"],
               share=100 * (G0["value"] - G1["value"]) / D["value"], status="|".join(r[k]["status"] for k in V),
               widths=[r[k]["hi"] - r[k]["lo"] for k in V])
    if "paths" in r:
        p = pd.DataFrame([x for x in r["paths"] if x["economy"] == "Va0"])
        out["record_years_1e-6"] = sorted(int(y) for y in p[p.r > 1e-6].year)
        out["max_r_after_2069"] = float(p[p.year > 2069].r.max())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    A = ap.parse_args()
    src = OUTD / "headline_raw.pkl"
    backup(src)
    backup(OUTD / "headline.csv")
    backup(OUTD / "headline_solver_log.csv")
    raw = pickle.load(open(src, "rb"))
    out, logs, fails = pool(pair_refined, tasks(), A.workers, "headline contracting")
    assert not fails, fails
    report = {}
    for k, r in out.items():
        report[str(k)] = dict(old=brief(raw[k]) if k in raw else None, new=brief(r), refined=r.get("refined"))
        raw[k] = r
    with open(src, "wb") as fh:
        pickle.dump(raw, fh)
    log = OUTD / "headline_solver_log.csv"
    pd.concat([pd.read_csv(log, low_memory=False), pd.DataFrame(logs)], ignore_index=True).to_csv(log, index=False)
    (S2 / "headline_extra.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    for k, v in report.items():
        print(k, json.dumps({kk: (vv if not isinstance(vv, list) or len(vv) < 12 else f"{vv[:6]}...{len(vv)}") for kk, vv in v["new"].items()}, default=float))


if __name__ == "__main__":
    main()
