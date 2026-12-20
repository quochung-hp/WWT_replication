"""Adds grid points to the pressure runs.
"""
import batch_env
import argparse
import json
import pickle

import pandas as pd

import pressure as e2
import jobpool
from batch_env import OUTD, S2, backup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    A = ap.parse_args()
    for f in ("pressure_raw.pkl", "pressure.csv", "pressure_solver_log.csv"):
        backup(OUTD / f)
    raw = pickle.load(open(OUTD / "pressure_raw.pkl", "rb"))
    G = raw["grid"]
    todo = [k for k, _ in raw["fails"]]
    tasks = []
    for ic, Pi in todo:
        bis = not (Pi > 1 and ic == "cov" and G.get(Pi) == "extended")
        tasks.append(((ic, Pi), Pi, ic, bis))
    print("solving", todo, flush=True)
    out, log, fails = jobpool.pool(e2.job, tasks, A.workers, "pressure missing points")
    for k, v in out.items():
        raw["out"][k] = v
    raw["fails"] = [(k, e) for k, e in raw["fails"] if k not in out] + list(fails)
    pickle.dump(raw, open(OUTD / "pressure_raw.pkl", "wb"))
    lg = OUTD / "pressure_solver_log.csv"
    pd.concat([pd.read_csv(lg, low_memory=False), pd.DataFrame(log)], ignore_index=True).to_csv(lg, index=False)
    rows = []
    for (ic, Pi), r in sorted(raw["out"].items(), key=lambda kv: (kv[0][0], kv[0][1])):
        x = dict(r["row"])
        x["grid"] = G[Pi] if Pi in G else "named"
        rows.append(x)
    pd.DataFrame(rows).to_csv(OUTD / "pressure.csv", index=False)
    rep = {str(k): {c: out[k]["row"].get(c) for c in ("Pi", "ic", "hours", "cstar", "cstar_bisection", "G", "D", "R", "share", "status")}
           for k in out}
    rep["still_failed"] = [str(k) for k, _ in raw["fails"]]
    rep["grid_points"] = len(rows)
    (S2 / "pressure_extra.json").write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
    print(json.dumps(rep, indent=1, default=float))
    if raw["fails"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
