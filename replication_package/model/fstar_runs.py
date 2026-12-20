"""Cutoffs against the handoff share f and the preparation time per position served, at fixed and scaled capacity.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from common import RESULTS, ROOT, NDesign, LOG_FIELDS, NUMBERS_FIELDS, numbers_row, write_csv, GAIN_TOL, REC_TOL
import jobs
from annual_design import build, cutoff_full
import relay_numbers as mp

OUT = RESULTS / "fstar"
FIG = RESULTS / "figures"
END = 2300
HOURS = (13.0, 12.0)
COMBOS = ((0.5, 0.5), (0.5, 1.0), (1.0, 0.5), (1.0, 1.0))
CPOS = 1e-9
F_TOL = 1e-4
GRID = np.round(np.arange(0.025, 1.0001, 0.025), 4)
LAMS = (0.5, 0.75, 1.0)
FILE_T = (0.25, 0.5, 1.0, 2.0)
MS = (1, 2, 4)


def nd(f=0.5, chi=0.5):
    return NDesign(continuation="contracting", end=END, f=f, chi=chi)


def cap(hours, f, mode):
    return hours * (f / 0.5 if mode == "scaled" else 1.0)


def cstars(hours, f, mode, chi, combos):
    P, _, _ = build(nd(f, chi), cap(hours, f, mode))
    base = P.solve(0.0, False)
    out = {}
    for a, lam in combos:
        Pa = P.with_records(a=a, lam=lam)
        g = Pa.gradients(base["lam"], base["trace"]["F_L"])[1]
        out[(a, lam)] = Pa.cutoff(g, base["lam"])[0]
    return out


def fstar_job(task):
    key, hours, mode, chi = task
    t0 = time.time()
    grid = {float(f): cstars(hours, f, mode, chi, COMBOS) for f in GRID}
    res = {}
    for combo in COMBOS:
        vals = np.array([grid[float(f)][combo] for f in GRID])
        pos = vals > CPOS
        switches = int(np.sum(pos[1:] != pos[:-1]))
        r = dict(curve=vals.tolist(), switches=switches)
        if pos.all():
            lo, hi = 0.002, float(GRID[0])
        elif not pos.any():
            r.update(fstar=None, note="c* = 0 for every f <= 1")
            res[combo] = r
            continue
        else:
            i = int(np.argmax(pos))
            lo, hi = float(GRID[i - 1]), float(GRID[i])
        if cstars(hours, lo, mode, chi, [combo])[combo] > CPOS:
            r.update(fstar=None, note=f"c* > 0 already at f = {lo}")
            res[combo] = r
            continue
        while hi - lo > F_TOL:
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if cstars(hours, mid, mode, chi, [combo])[combo] > CPOS else (mid, hi)
        r.update(fstar=0.5 * (lo + hi), f_lo=lo, f_hi=hi)
        a, lam = combo
        fu = min(1.0, r["fstar"] + 0.05)
        P, _, _ = build(nd(fu, chi), cap(hours, fu, mode))
        base = P.solve(0.0, False)
        cu = cutoff_full(P.with_records(a=a, lam=lam), base, f"{key}|f={fu:.4f}")
        r.update(check_above_f=fu, check_above_lp=cu["lp_dual"], check_above_bisection=cu["bisection"],
                 check_above_bracket=cu["bracket_ok"])
        fd = r["fstar"] - 0.05
        if fd > 0:
            P, _, _ = build(nd(fd, chi), cap(hours, fd, mode))
            base = P.solve(0.0, False)
            Pa = P.with_records(a=a, lam=lam)
            g = Pa.gradients(base["lam"], base["trace"]["F_L"])[1]
            s = Pa.solve(1e-6, True)
            r.update(check_below_f=fd, check_below_lp=Pa.cutoff(g, base["lam"])[0],
                     check_below_gain_at_c1e6=s["lo"] - base["lo"], check_below_max_record=float(np.max(s["raw"]["r"][:-1])))
        res[combo] = r
    return key, dict(grid=GRID.tolist(), res=res, seconds=time.time() - t0), []


def dispatch(task):
    if task[0] == "fstar":
        return fstar_job(task[1:])
    return jobs.dispatch(task)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    A = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    tasks = []
    for h in HOURS:
        for mode in ("fixed", "scaled"):
            for chi in (0.5, 0.0):
                tasks.append(("fstar", ("fstar", h, mode, chi), h, mode, chi))
            for f in (0.25, 0.5, 0.75, 1.0):
                if f == 0.5 and mode == "scaled":
                    continue
                tasks.append(("pair", ("pair", h, mode, f), nd(f), cap(h, f, mode), cap(20.0, f, mode), dict(phase="4")))
    keyset = {}
    for h in HOURS:
        for lam in LAMS:
            for a in sorted({t / m for t in FILE_T for m in MS}):
                keyset[("k", "annual", h, a, lam)] = ("cut", ("k", "annual", h, a, lam), "annual", (nd(), h), a, lam, {})
    survey = {k: e for k, _, e in mp.relay_rows("exact") if e is not None}["survey"]
    for lam in LAMS:
        for a in sorted({t / m for t in FILE_T for m in MS}):
            keyset[("k", "relay", 0.0, a, lam)] = ("cut", ("k", "relay", 0.0, a, lam), "relay", survey, a, lam, {})
    tasks += list(keyset.values())
    tasks.sort(key=lambda t: 0 if t[0] == "fstar" else 1)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    R, LOG = {}, []
    with ProcessPoolExecutor(max_workers=A.workers) as ex:
        futs = [ex.submit(dispatch, t) for t in tasks]
        for fu in as_completed(futs):
            key, res, rows = fu.result()
            if "error" in res:
                raise RuntimeError(f"job {key} failed: {res['error']}\n{res.get('tb', '')}")
            R[key] = res
            LOG.extend(rows)
    print(f"phase 4: {len(tasks)} jobs in {time.time() - t0:.0f}s", flush=True)
    write_csv(OUT / "solver_log_4.csv", LOG, LOG_FIELDS)

    rows = []
    for key, r in R.items():
        if key[0] != "pair":
            continue
        _, h, mode, f = key
        W = r["weight"]
        V = {k: dict(lo=r[k]["lo"], hi=r[k]["hi"]) for k in ("V00", "Va0", "V01", "Va1")}
        D_, G0, G1, Rg = (jobs.gain(V[a], V[b], W) for a, b in (("V01", "V00"), ("Va0", "V00"), ("Va1", "V01"), ("Va1", "Va0")))
        rows.append(dict(hours=h, capacity=mode, f=f, hours_E=cap(h, f, mode), hours_E1=cap(20.0, f, mode),
                         cstar=r["cut"]["lp_dual"], cstar_bisection=r["cut"]["bisection"], bracket_ok=r["cut"]["bracket_ok"],
                         D_ce=D_["ce"], G0_ce=G0["ce"], G0_ce_lo=G0["ce_lo"], G0_ce_hi=G0["ce_hi"], G1_ce=G1["ce"],
                         Rgain_ce=Rg["ce"], share_removed_pct=100 * (G0["value"] - G1["value"]) / D_["value"] if D_["value"] > 0 else np.nan,
                         mastery_no_records=r["V00"]["mastery_Q_window"], mastery_records=r["Va0"]["mastery_Q_window"]))
    Fg = pd.DataFrame(rows).sort_values(["hours", "capacity", "f"])
    Fg.to_csv(OUT / "f_grid.csv", index=False)

    mu = json.loads((ROOT / "output" / "demography.json").read_text(encoding="utf-8"))["mu2025"]
    xbar = 2 * mu
    frows, curves = [], []
    for key, r in R.items():
        if key[0] != "fstar":
            continue
        _, h, mode, chi = key
        for (a, lam), x in r["res"].items():
            frows.append(dict(hours=h, capacity=mode, xi=chi, thR_theta=a, lam=lam, fstar=x.get("fstar"), f_lo=x.get("f_lo"),
                              f_hi=x.get("f_hi"), note=x.get("note", ""), switches=x["switches"],
                              stationary_fstar=0.03 * a / (lam * xbar),
                              check_above_f=x.get("check_above_f"), check_above_lp=x.get("check_above_lp"),
                              check_above_bisection=x.get("check_above_bisection"), check_above_bracket=x.get("check_above_bracket"),
                              check_below_f=x.get("check_below_f"), check_below_lp=x.get("check_below_lp"),
                              check_below_gain_at_c1e6=x.get("check_below_gain_at_c1e6"),
                              check_below_max_record=x.get("check_below_max_record")))
            for f, v in zip(r["grid"], x["curve"]):
                curves.append(dict(hours=h, capacity=mode, xi=chi, thR_theta=a, lam=lam, f=f, cstar=v))
    Fs = pd.DataFrame(frows).sort_values(["hours", "capacity", "xi", "thR_theta", "lam"])
    Fs.to_csv(OUT / "fstar.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT / "cstar_by_f.csv", index=False)

    krows = []
    for h_label, h in (("annual 13 h", 13.0), ("annual 12 h", 12.0), ("relay", 0.0)):
        kind = "relay" if h == 0.0 else "annual"
        for lam in LAMS:
            for t in FILE_T:
                for m in MS:
                    a = t / m
                    r = R[("k", kind, h, a, lam)]["cut"]
                    krows.append(dict(economy=h_label, lam=lam, file_thR_theta=t, m=m, thR_theta_per_position=a, k=a / lam,
                                      cstar=r["lp_dual"], cstar_primal=r["lp_primal"], cstar_bisection=r["bisection"],
                                      bracket_ok=r["bracket_ok"], cstar_over_lam=r["lp_dual"] / lam))
    K = pd.DataFrame(krows)
    K.to_csv(OUT / "k_grid.csv", index=False)
    dev = []
    for econ, g in K.groupby("economy"):
        for k, gk in g.groupby(g.k.round(12)):
            lams = sorted(gk.lam.unique())
            if len(lams) < 2:
                continue
            x = gk.cstar_over_lam
            dev.append(dict(economy=econ, k=k, lambdas=",".join(f"{l:g}" for l in lams), min=x.min(), max=x.max(),
                            abs_dev=x.max() - x.min(), rel_dev_pct=100 * (x.max() - x.min()) / x.max() if x.max() > 0 else 0.0))
    Kd = pd.DataFrame(dev).sort_values(["economy", "k"])
    Kd.to_csv(OUT / "k_deviation.csv", index=False)
    fig_k(K)

    summary = dict(seconds=time.time() - t0, jobs=len(tasks), problems_logged=len(LOG), xbar_2025=xbar,
                   k_max_abs_dev={e: float(g.abs_dev.max()) for e, g in Kd.groupby("economy")},
                   k_max_rel_dev_pct={e: float(g.rel_dev_pct.max()) for e, g in Kd.groupby("economy")},
                   k_brackets_failed=[f"{r.economy}|{r.lam}|{r.thR_theta_per_position}" for r in K.drop_duplicates(
                       ["economy", "lam", "thR_theta_per_position"]).itertuples() if r.bracket_ok is False],
                   k_max_lp_minus_bisection=float((K.cstar - K.cstar_bisection).abs().max()),
                   f_grid_max_lp_minus_bisection=float((Fg.cstar - Fg.cstar_bisection).abs().max()))
    (OUT / "fstar.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=1, default=str))


def fig_k(K):
    marks = {0.5: "mark=o", 0.75: "mark=square", 1.0: "mark=triangle"}
    tex = ["% Generated by model/fstar_runs.py - do not edit. c*/lambda against k = (thR/theta)/lambda,",
           "% thR per position (file time / m). One marker per lambda. no_decay, 2025-2299, contracting; relay survey scenario.",
           r"\begin{tikzpicture}"]
    prev = None
    for i, econ in enumerate(("annual 13 h", "annual 12 h", "relay")):
        g = K[K.economy == econ].drop_duplicates(["lam", "thR_theta_per_position"])
        ymax = 1.1 * max(g.cstar_over_lam.max(), 1e-3)
        pos = "" if prev is None else f"at={{({prev}.east)}},anchor=west,xshift=1.1cm,"
        tex.append(r"\begin{axis}[" + pos + f"name=k{i},width=0.34\\textwidth,height=5cm,xmode=log,xmin=0.05,xmax=5,ymin=0,ymax={ymax:.4g},")
        tex.append(r"  xlabel={$k=(\theta_R/\theta)/\lambda$},ylabel={$c_*/\lambda$},label style={font=\footnotesize},"
                   r"tick label style={font=\scriptsize},title={\footnotesize " + econ + "},")
        tex.append(r"  legend style={font=\scriptsize,draw=none,fill=none,at={(0.03,0.03)},anchor=south west},legend cell align=left]")
        for lam in LAMS:
            gl = g[g.lam == lam].sort_values("k")
            tex.append(r"\addplot[only marks,black," + marks[lam] + ",mark size=1.6pt] coordinates {"
                       + "".join(f"({k:.6g},{v:.6g})" for k, v in zip(gl.k, gl.cstar_over_lam)) + "};")
        if i == 0:
            tex.append(r"\legend{$\lambda=0.5$,$\lambda=0.75$,$\lambda=1$}")
        tex.append(r"\end{axis}")
        prev = f"k{i}"
    tex.append(r"\end{tikzpicture}")
    (FIG / "fig_k.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
