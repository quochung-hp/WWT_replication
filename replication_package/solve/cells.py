"""The cells of the four plants under both continuations: the benchmark, handoffs that include the positions that
close, records that may sit idle, and the price of an added hour (results/benchmark/cell_runs/cells/).

    python solve/cells.py [--only benchmark|net|price|idle] [--out DIR] [--workers N] [--smoke]
"""
import closure_env
import argparse
import json
import os
import pickle
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

import annual_design as an
import jobs
from closure_env import sd, VARIANTS, HOURS, CONTS, MONTHS, PKG
from common import solve_logged

HOURS_OUT = 15 * 1800 / 200
DEFAULT_OUT = PKG / "results" / "benchmark" / "cell_runs"


def tasks(only=None, smoke=False):
    if smoke:
        return [(("pair", "benchmark", "stationary", 13.0), dict(bisection=False, scs=False))]
    T = []
    for var in ("benchmark", "net"):
        for cont in CONTS:
            for h in HOURS:
                T.append((("pair", var, cont, h), {}))
    for h in HOURS:
        T.append((("price", "benchmark", "stationary", h), {}))
    if only == "idle":
        return [(("pair", "idle", cont, h), {}) for cont in CONTS for h in HOURS]
    if only:
        T = [t for t in T if (t[0][0] == "price" and only == "price") or (t[0][0] == "pair" and t[0][1] == only)]
    return T


def tag_of(key):
    kind, var, cont, h = key
    return f"{kind}_{var}_{cont}_{h:g}h"


def _json(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def by_year(P, R, years, design):
    rows = []
    for name, res in R.items():
        tr = res["trace"]
        K = tr["K"]
        invest = np.r_[K[1:] - P.kd * K[:-1], 0.0]
        unused = tr["R"] + tr["r"] - tr["v"]
        c = design.c if name.startswith("Va") else 0.0
        for j, y in enumerate(years):
            rows.append(dict(economy=name, year=int(y), price_mentor_hour_skilled_output_hours=HOURS_OUT * tr["rent"][j],
                             rent_goods_per_lesson=tr["rent"][j], mastery_pct=100 * tr["q"][j] / P.cover[j],
                             positions_in_records=tr["v"][j], records_made=tr["r"][j], records_carried=tr["R"][j],
                             records_unused=unused[j], records_unused_share=(unused[j] / (tr["R"][j] + tr["r"][j])
                                                                             if tr["R"][j] + tr["r"][j] > 1e-12 else 0.0),
                             record_outlay=c * tr["r"][j], gross_investment=invest[j], output=tr["output"][j],
                             outlay_share_investment=(c * tr["r"][j] / invest[j]) if invest[j] > 1e-12 else np.nan,
                             outlay_share_output=c * tr["r"][j] / tr["output"][j], consumption=tr["C"][j]))
    return rows


def pair_cell(key, opts, out_dir):
    kind, var, cont, h = key
    design = sd(cont, **VARIANTS[var])
    P0, years, pop = jobs.build(design, h)
    P1, _, _ = jobs.build(design, 20.0)
    R, logs = {}, []
    for name, P, rec in (("V00", P0, False), ("Va0", P0, True), ("V01", P1, False), ("Va1", P1, True)):
        res, row = solve_logged(P, design.c if rec else 0.0, rec, f"{key}|{name}", "cells", "annual/general", scs=opts.get("scs", True))
        R[name], _ = res, logs.append(row)
    status = {n: dict(status=r["status"], obj=r["obj"], lo=r["lo"], hi=r["hi"], width=r["hi"] - r["lo"],
                      scs_obj=next((x.get("second_objective") for x in logs if x["problem"].endswith("|" + n)), None),
                      scs_status=next((x.get("second_status") for x in logs if x["problem"].endswith("|" + n)), None))
              for n, r in R.items()}
    if opts.get("bisection", True):
        cut = an.cutoff_full(P0, R["V00"], f"{key}|c*")
    else:
        g = P0.gradients(R["V00"]["lam"], R["V00"]["trace"]["F_L"])[1]
        d, p = P0.cutoff(g, R["V00"]["lam"])
        cut = dict(lp_dual=d, lp_primal=p)
    import stockflow_annual
    e12 = stockflow_annual.lpform(P0, R["V00"])
    if getattr(P0, "idle", False):
        import idle_formula
        e12["record_block"] = idle_formula.lp_block_residuals(P0, R["V00"], cut["lp_dual"], P0.last_cutoff_multipliers)
        e12["closed_form"] = idle_formula.all_forms(P0, R["V00"])
    cutoffs = dict(cut={k: v for k, v in cut.items()}, lpform_without_weights=e12,
                   months=dict(lp=MONTHS * cut["lp_dual"], lp_primal=MONTHS * cut["lp_primal"],
                               bisection=MONTHS * cut["bisection"] if "bisection" in cut else None,
                               lpform_clarabel=MONTHS * e12["clarabel"], lpform_lp=MONTHS * e12["lp"]),
                   weights_all_one=bool(np.all(P0.cont == 1)))
    rows = by_year(P0, {k: R[k] for k in ("V00", "Va0")}, years, design) + by_year(P1, {k: R[k] for k in ("V01", "Va1")}, years, design)
    summ = dict(key=key, design=asdict(design), pop=pop, T=P0.t, weight=float(np.sum(P0.weight)),
                values={n: dict(lo=r["lo"], hi=r["hi"], obj=r["obj"], status=r["status"]) for n, r in R.items()},
                summaries={n: jobs.summaries(P0 if n.endswith("0") else P1, r, years, pop, design.step) for n, r in R.items()},
                cut=cut, lpform=e12, extra=dict(taught=np.asarray(P0.taught), m=np.asarray(P0.m), cover=np.asarray(P0.cover),
                                                   E=np.asarray(P0.E), W=np.asarray(P0.W), years=np.asarray(years)))
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "by_year.csv", index=False)
    (out_dir / "cutoffs.json").write_text(json.dumps(cutoffs, indent=1, default=_json), encoding="utf-8")
    (out_dir / "status.json").write_text(json.dumps(status, indent=1, default=_json), encoding="utf-8")
    with open(out_dir / "result.pkl", "wb") as fh:
        pickle.dump(summ, fh)
    return logs


def price_cell(key, opts, out_dir):
    kind, var, cont, h = key
    design = sd(cont, **VARIANTS[var])
    k, out, logs = an.price_job((key, design, h, 20.0, "cells"))
    if "error" in out:
        raise RuntimeError(out["error"] + "\n" + out.get("tb", ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "result.pkl", "wb") as fh:
        pickle.dump(out, fh)
    (out_dir / "price.json").write_text(json.dumps(out, indent=1, default=_json), encoding="utf-8")
    return logs


def run_one(task, out_root):
    key, opts = task
    out_dir = Path(out_root) / "cells" / tag_of(key)
    t0 = time.time()
    try:
        logs = (pair_cell if key[0] == "pair" else price_cell)(key, opts, out_dir)
        sec = time.time() - t0
        (out_dir / "solver_log.json").write_text(json.dumps(logs, indent=1, default=_json), encoding="utf-8")
        (out_dir / "done.json").write_text(json.dumps(dict(key=list(key), seconds=sec, finished=time.strftime("%Y-%m-%d %H:%M:%S")),
                                                      default=_json), encoding="utf-8")
        return key, True, sec, ""
    except Exception as exc:
        return key, False, time.time() - t0, repr(exc) + "\n" + traceback.format_exc()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", choices=("benchmark", "net", "price", "idle"))
    ap.add_argument("--smoke", action="store_true")
    A = ap.parse_args(argv)
    out_root = Path(A.out) if A.out else DEFAULT_OUT
    out_root.mkdir(parents=True, exist_ok=True)
    T = tasks(A.only, A.smoke)
    todo = [t for t in T if not (out_root / "cells" / tag_of(t[0]) / "done.json").exists()]
    for t in T:
        if t not in todo:
            print(f"skip {tag_of(t[0])} (done)", flush=True)
    fails = []
    with ProcessPoolExecutor(max_workers=max(1, min(A.workers, len(todo) or 1))) as ex:
        futs = [ex.submit(run_one, t, str(out_root)) for t in todo]
        for f in as_completed(futs):
            key, ok, sec, err = f.result()
            print(f"{time.strftime('%H:%M:%S')} {'ok  ' if ok else 'FAIL'} {tag_of(key)} ({sec / 60:.1f} min)", flush=True)
            if not ok:
                fails.append((tag_of(key), err))
                print(err[-3000:], flush=True)
    rows = []
    for t in T:
        d = out_root / "cells" / tag_of(t[0]) / "done.json"
        if d.exists():
            rows.append(dict(cell=tag_of(t[0]), **{k: v for k, v in json.loads(d.read_text(encoding="utf-8")).items() if k != "key"}))
    pd.DataFrame(rows).to_csv(out_root / "runtime.csv", index=False)
    print(f"cell_runs: {len(rows)} of {len(T)} cells done, {len(fails)} failed", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
