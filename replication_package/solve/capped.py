"""Outlays on records capped at 2, 1 and 0.5 percent (results/benchmark/extensions/capped/).
"""
import closure_env
import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

import numpy as np
import pandas as pd

import jobs
from closure_env import PKG, MONTHS, HOURS, sd
from common import solve_logged, G_REC_TOL, REC_TOL, BRACKET

from batch_env import refine, WIDTH

OUT = PKG / "results" / "benchmark" / "extensions" / "capped"
CAPS = (0.0, 0.02, 0.01, 0.005)
WINDOW = 2069
SPAN_MIN = 1e-4


def design(rbar):
    return replace(sd("stationary", closure="chosen_noreserve"), rbar=rbar)


def summ(P, res, years, c):
    tr = res["trace"]
    K = tr["K"]
    invest = np.r_[K[1:] - P.kd * K[:-1], 0.0]
    outlay = c * tr["r"]
    pos = tr["r"] > 1e-6
    w = years <= WINDOW
    pw = pos & w
    share_out = np.where(pw, outlay / tr["output"], 0.0)
    share_inv = np.where(pw & (invest > 1e-12), outlay / np.maximum(invest, 1e-300), 0.0)
    yrs = [int(y) for y in years[pos]]
    share = dict(zip(yrs, (tr["r"] / P.cover)[pos].tolist()))
    kept = [y for part in spans_of(yrs) if max(share[x] for x in part) >= SPAN_MIN for y in part]
    return dict(record_years=kept, record_years_all=yrs, records_total=float(np.sum(tr["r"])), records_first_year=float(tr["r"][0]),
                records_after_2069=float(np.sum(tr["r"][~w])), max_record_after_2069=float(np.max(tr["r"][~w])),
                peak_outlay_share_output=float(share_out.max()) if pos.any() else 0.0,
                peak_outlay_year=int(years[np.argmax(share_out)]) if pos.any() else None,
                peak_outlay_share_investment=float(share_inv.max()) if pos.any() else 0.0,
                peak_investment_year=int(years[np.argmax(share_inv)]) if pos.any() else None,
                mastery_window=float(np.mean(tr["q"][w] / P.cover[w]) * 100),
                max_r_over_cap=float(np.max(tr["r"] / P.rcap)) if P.rcap is not None else np.nan)


def spans_of(yrs):
    out = []
    for y in yrs:
        if out and y == out[-1][-1] + 1:
            out[-1].append(y)
        else:
            out.append([y])
    return out


def spans(yrs):
    if not yrs:
        return "none"
    return ", ".join(f"{p[0]}" if len(p) == 1 else f"{p[0]}-{p[-1]}" for p in spans_of(list(yrs)))


def job(task):
    h, rbar = task
    t0 = time.time()
    d = design(rbar)
    P0, years, pop = jobs.build(d, h)
    P1, _, _ = jobs.build(d, 20.0)
    years = np.asarray(years)
    out, logs, R = dict(hours=h, rbar=rbar), [], {}
    names = (("V00", P0, False), ("V01", P1, False)) if rbar == 0 else ()
    names += (("Va0", P0, True), ("Va1", P1, True))
    for name, P, rec in names:
        res, row = solve_logged(P, d.c if rec else 0.0, rec, f"('capped', {h}, {rbar})|{name}", "capped", "annual/general")
        first = dict(status=res["status"], width=res["hi"] - res["lo"])
        if res["hi"] - res["lo"] > WIDTH:
            res = refine(P, d.c if rec else 0.0, rec, res)
            row["flag"] = ((row.get("flag") or "") + " | refine: " + res["refined"]).lstrip(" |")
            row.update(lower_bound=res["lo"], upper_bound=res["hi"])
        R[name] = res
        logs.append(row)
        out[name] = dict(lo=res["lo"], hi=res["hi"], obj=res["obj"], status=res["status"], scs_obj=row.get("second_objective"),
                         scs_status=row.get("second_status"), scs_gap_rel=row.get("gap_rel"), first_status=first["status"],
                         first_width=first["width"], refined=res.get("refined", ""))
    out["Va0_summary"] = summ(P0, R["Va0"], years, d.c)
    out["Va1_summary"] = summ(P1, R["Va1"], years, d.c)
    if rbar == 0:
        g = P0.gradients(R["V00"]["lam"], R["V00"]["trace"]["F_L"])[1]
        out["cstar_lp"], out["cstar_primal"] = P0.cutoff(g, R["V00"]["lam"])
    out["seconds"] = time.time() - t0
    return task, out, logs


def bracket(task):
    h, rbar, cstar = task
    d = design(rbar)
    P0, _, _ = jobs.build(d, h)
    T = P0.t
    eps = max(BRACKET * cstar, 1e-5)
    lo = P0.solve(cstar - eps, True)
    hi = P0.solve(cstar + eps, True)
    below, above = float(np.max(lo["raw"]["r"][:T - 1])), float(np.max(hi["raw"]["r"][:T - 1]))
    out = dict(below_max_record=below, above_max_record=above, below_status=lo["status"], above_status=hi["status"],
               bracket_ok=bool(below > G_REC_TOL and above < REC_TOL))
    if not out["bracket_ok"] and above >= REC_TOL:
        q = P0.solve(cstar + eps, True, solver="SCS")
        out.update(above_status_scs=q["status"], above_width_scs=q["hi"] - q["lo"], above_width=hi["hi"] - hi["lo"],
                   above_max_record_scs=float(np.max(q["raw"]["r"][:T - 1])))
        out["bracket_ok_with_scs"] = bool(below > G_REC_TOL and out["above_max_record_scs"] < REC_TOL)
    return task, out, []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    A = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res, logs = {}, []
    tasks = [(h, rb) for h in HOURS for rb in CAPS]
    with ProcessPoolExecutor(max_workers=A.workers) as ex:
        for f in as_completed([ex.submit(job, t) for t in tasks]):
            k, o, lg = f.result()
            res[k] = o
            logs += lg
            print(f"{time.strftime('%H:%M:%S')} {k} {o['seconds']:.0f} s", flush=True)
    cuts = {h: res[(h, 0.0)]["cstar_lp"] for h in HOURS}
    br = {}
    with ProcessPoolExecutor(max_workers=A.workers) as ex:
        for f in as_completed([ex.submit(bracket, (h, rb, cuts[h])) for h in HOURS for rb in CAPS if rb > 0]):
            k, o, _ = f.result()
            br[k[:2]] = o
    rows = []
    for h in HOURS:
        base = res[(h, 0.0)]
        W = None
        for rb in CAPS:
            o = res[(h, rb)]
            P0, _, _ = jobs.build(design(rb), h)
            W = float(np.sum(P0.weight))
            V = dict(V00=base["V00"], V01=base["V01"], Va0=o["Va0"], Va1=o["Va1"])
            D, G0, G1, Rg = (jobs.gain(V[x], V[y], W) for x, y in (("V01", "V00"), ("Va0", "V00"), ("Va1", "V01"), ("Va1", "Va0")))
            s = o["Va0_summary"]
            b = br.get((h, rb), {})
            rows.append(dict(hours=h, rbar_pct=100 * rb, value_of_recording=G0["ce"], value_of_recording_lo=G0["ce_lo"],
                             value_added_hours_no_records=D["ce"], value_added_hours_records=Rg["ce"],
                             share_removed=100 * (G0["value"] - G1["value"]) / D["value"],
                             record_years=spans(s["record_years"]), n_record_years=len(s["record_years"]),
                             record_years_1e6=spans(s["record_years_all"]),
                             records_total=s["records_total"], records_2025=s["records_first_year"],
                             peak_outlay_pct_output=100 * s["peak_outlay_share_output"], peak_outlay_year=s["peak_outlay_year"],
                             peak_outlay_pct_investment=100 * s["peak_outlay_share_investment"], peak_investment_year=s["peak_investment_year"],
                             mastery_2025_2069_records=s["mastery_window"], max_r_over_cap=s["max_r_over_cap"],
                             cstar_months=MONTHS * cuts[h], bracket_ok=b.get("bracket_ok", np.nan),
                             bracket_below_max_record=b.get("below_max_record", np.nan), bracket_above_max_record=b.get("above_max_record", np.nan),
                             bracket_above_status=b.get("above_status"), bracket_above_width=b.get("above_width", np.nan),
                             bracket_above_scs_status=b.get("above_status_scs"), bracket_above_scs_width=b.get("above_width_scs", np.nan),
                             bracket_above_scs_max_record=b.get("above_max_record_scs", np.nan), bracket_ok_with_scs=b.get("bracket_ok_with_scs", np.nan),
                             records_after_2069=s["records_after_2069"], max_record_after_2069=s["max_record_after_2069"],
                             status_Va0=o["Va0"]["status"], status_Va1=o["Va1"]["status"], scs_gap_rel_Va0=o["Va0"]["scs_gap_rel"],
                             scs_gap_rel_Va1=o["Va1"]["scs_gap_rel"], width_Va0=o["Va0"]["hi"] - o["Va0"]["lo"],
                             width_Va1=o["Va1"]["hi"] - o["Va1"]["lo"],
                             refined="; ".join(f"{k}: {base[k]['refined'] if k in ('V00', 'V01') else o[k]['refined']}"
                                               for k in ("V00", "V01", "Va0", "Va1")
                                               if (base[k] if k in ("V00", "V01") else o[k]).get("refined"))))
    df = pd.DataFrame(rows)
    if (OUT / "capped.csv").exists() and not (OUT / "capped_part_a.csv").exists():
        shutil.copy2(OUT / "capped.csv", OUT / "capped_part_a.csv")
    df.to_csv(OUT / "capped.csv", index=False)
    pd.DataFrame(logs).to_csv(OUT / "solver_log.csv", index=False)
    (OUT / "raw.json").write_text(json.dumps({str(k): v for k, v in res.items()}, indent=1, default=str), encoding="utf-8")
    print(df.to_string())
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
