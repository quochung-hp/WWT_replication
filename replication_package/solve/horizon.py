"""Convergence in the horizon: cutoffs and values with the last year from 2069 to 2499 (results/benchmark/runs/horizon/).
"""
import batch_env
import argparse
import json
from dataclasses import replace

import numpy as np
import pandas as pd

import jobs
from closure_env import sd, PKG, MONTHS
from batch_env import WIDTH, refine, pool

OUT = PKG / "results" / "benchmark" / "runs" / "horizon"
ENDS = (2070, 2100, 2150, 2200, 2300, 2400, 2500)
CONTS = ("contracting", "stationary")
HOURS = (12.0, 12.5, 13.0, 13.5)


def design(cont, end):
    return replace(sd("none" if end == 2070 else cont, closure="chosen_noreserve"), end=end)


def solve(P, c, rec, notes, name):
    r = P.solve(c, rec)
    if r["hi"] - r["lo"] > WIDTH:
        r = refine(P, c, rec, r)
        notes[name] = r["refined"]
    return r


def job(task):
    key, cont, end, h = task
    try:
        d = design(cont, end)
        P0, years, pop = jobs.build(d, h)
        P1, _, _ = jobs.build(d, 20.0)
        notes, R = {}, {}
        for name, P, rec in (("V00", P0, False), ("Va0", P0, True), ("V01", P1, False), ("Va1", P1, True)):
            R[name] = solve(P, d.c if rec else 0.0, rec, notes, name)
        W = float(np.sum(P0.weight))
        V = {k: dict(lo=r["lo"], hi=r["hi"]) for k, r in R.items()}
        D, G0, G1, Rg = (jobs.gain(V[x], V[y], W) for x, y in (("V01", "V00"), ("Va0", "V00"), ("Va1", "V01"), ("Va1", "Va0")))
        g = P0.gradients(R["V00"]["lam"], R["V00"]["trace"]["F_L"])[1]
        cs, cp = P0.cutoff(g, R["V00"]["lam"])
        out = dict(continuation=cont if end > 2070 else "none", end=end, last_year=int(years[-1]), hours=h, cstar=cs, cstar_primal=cp,
                   G_ce=G0["ce"], D_ce=D["ce"], Rgain_ce=Rg["ce"], share_removed_pct=100 * (G0["value"] - G1["value"]) / D["value"] if D["value"] > 1e-12 else np.nan,
                   status="|".join(R[k]["status"] for k in R), width_max=max(R[k]["hi"] - R[k]["lo"] for k in R),
                   refined="; ".join(f"{k}: {v}" for k, v in notes.items()))
        if h == 12.0:
            for a, tag in ((2.0, "cstar_thR2"), (1.0, "cstar_thR1")):
                Pa = P0.with_records(a=a)
                out[tag] = Pa.cutoff(Pa.gradients(R["V00"]["lam"], R["V00"]["trace"]["F_L"])[1], R["V00"]["lam"])[0]
        return key, out, []
    except Exception as exc:
        import traceback
        return key, dict(error=repr(exc), tb=traceback.format_exc()), []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    A = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    T = []
    for end in ENDS:
        for cont in (("none",) if end == 2070 else CONTS):
            for h in HOURS:
                T.append(((cont, end, h), cont, end, h))
    T.sort(key=lambda t: -t[2])
    out, _, fails = pool(job, T, A.workers, "horizon")
    assert not fails, fails
    cells = pd.DataFrame([out[k] for k in sorted(out, key=str)])
    cells.to_csv(OUT / "horizon_cells.csv", index=False)
    summ = {}
    for cont in CONTS:
        rows = []
        for end in ENDS:
            c_ = "none" if end == 2070 else cont
            sub = cells[(cells.continuation == c_) & (cells.end == end)].set_index("hours")
            r12 = sub.loc[12.0]
            row = dict(end=end, last_year=int(r12.last_year), cstar=r12.cstar, D=r12.D_ce, G0=r12.G_ce, Rgain=r12.Rgain_ce, share=r12.share_removed_pct,
                       cstar_file1=r12.cstar_thR2, cstar_file2=r12.cstar_thR1, cstar_file4=r12.cstar)
            for h in (12.5, 13.0, 13.5):
                x, tag = sub.loc[h], f"{h:g}"
                row.update({f"cstar_{tag}": x.cstar, f"G_{tag}": x.G_ce, f"D_{tag}": x.D_ce, f"Rgain_{tag}": x.Rgain_ce, f"share_{tag}": x.share_removed_pct})
            rows.append(row)
        C = pd.DataFrame(rows)
        C.to_csv(OUT / f"convergence_{cont}.csv", index=False)
        welfare = ["D", "G0", "Rgain"] + [f"{k}_{h:g}" for h in (12.5, 13.0, 13.5) for k in ("G", "D", "Rgain")]
        cut = ["cstar", "cstar_file1", "cstar_file2", "cstar_file4"] + [f"cstar_{h:g}" for h in (12.5, 13.0, 13.5)]
        last = C[C.end == 2500].iloc[0]
        w_from_2200 = float(max((C[C.end >= 2200][c] - last[c]).abs().max() for c in welfare))
        c_from_2300 = float(MONTHS * max((C[C.end >= 2300][c] - last[c]).abs().max() for c in cut))
        r23 = C[C.end == 2300].iloc[0]
        summ[cont] = dict(welfare_within_from_2199=w_from_2200, cutoff_within_from_2299_months=c_from_2300,
                          change_2299_to_2499_cutoff_months=float(MONTHS * max(abs(last[c] - r23[c]) for c in cut)),
                          change_2299_to_2499_welfare=float(max(abs(last[c] - r23[c]) for c in welfare)),
                          cutoff_within_one_month_from=int(next(int(C.iloc[i].last_year) for i in range(len(C))
                                                                if all(MONTHS * (C.iloc[i:][c] - last[c]).abs().max() < 1.0 for c in cut))),
                          welfare_within_0p006_from=int(next(int(C.iloc[i].last_year) for i in range(len(C))
                                                             if all((C.iloc[i:][c] - last[c]).abs().max() < 0.006 for c in welfare))))
    summ["both"] = {k: max(summ[c][k] for c in CONTS) for k in summ["stationary"]}
    summ["max_width"] = float(cells.width_max.max())
    summ["refined_cells"] = int((cells.refined.fillna("") != "").sum())
    (OUT / "horizon_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
