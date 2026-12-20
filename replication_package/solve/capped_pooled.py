"""The pooled firm with outlays on records capped (results/benchmark/extensions/capped_pooled.csv).
"""
import batch_env
import argparse
from dataclasses import replace

import numpy as np
import pandas as pd

import plants
import pressure as e2
import bench
import jobs
from closure_env import sd, MONTHS, HOURS, CONTS
from common import G_REC_TOL, REC_TOL, BRACKET
from batch_env import OUTD, S2, WIDTH, refine, pool


def build(h, share0, rbar, cont="stationary"):
    d = replace(sd(cont, closure="chosen_noreserve"), rbar=rbar)
    P, years, pop = jobs.build(d, h)
    if share0 != 1.0:
        P.U0 = P.U0 * share0
        P._matrix()
        P._caps()
    return P, d


def pooled_job(task):
    key, hbar, own, rbar = task
    try:
        P0, d = build(hbar, own, rbar)
        P1, _ = build(bench.E1H, own, rbar)
        V, notes = {}, {}
        for name, P, rec in (("V00", P0, False), ("Va0", P0, True), ("V01", P1, False), ("Va1", P1, True)):
            c = d.c if rec else 0.0
            r = P.solve(c, rec)
            if r["hi"] - r["lo"] > WIDTH:
                r = refine(P, c, rec, r)
                notes[name] = r["refined"]
            V[name] = dict(lo=r["lo"], hi=r["hi"], status=r["status"])
        W = float(np.sum(P0.weight))
        D, G0, G1, R = (jobs.gain(V[x], V[y], W) for x, y in (("V01", "V00"), ("Va0", "V00"), ("Va1", "V01"), ("Va1", "Va0")))
        return key, dict(G=G0["ce"], D=D["ce"], R=R["ce"], share=100 * (G0["value"] - G1["value"]) / D["value"],
                         status="|".join(V[k]["status"] for k in V), width_max=max(V[k]["hi"] - V[k]["lo"] for k in V),
                         refined="; ".join(f"{k}: {v}" for k, v in notes.items())), []
    except Exception as exc:
        import traceback
        return key, dict(error=repr(exc), tb=traceback.format_exc()), []


def bracket_job(task):
    key, cont, h, rbar = task
    try:
        P, d = build(h, 1.0, 0.0, cont)
        b = P.solve(0.0, False)
        g = P.gradients(b["lam"], b["trace"]["F_L"])[1]
        cstar, _ = P.cutoff(g, b["lam"])
        Pc, _ = build(h, 1.0, rbar, cont)
        T = Pc.t
        eps = max(BRACKET * cstar, 1e-5)
        lo, hi = Pc.solve(cstar - eps, True), Pc.solve(cstar + eps, True)
        below, above = float(np.max(lo["raw"]["r"][:T - 1])), float(np.max(hi["raw"]["r"][:T - 1]))
        out = dict(continuation=cont, hours=h, rbar_pct=100 * rbar, cstar_months=MONTHS * cstar, below_max_record=below, above_max_record=above,
                   below_status=lo["status"], above_status=hi["status"], above_width=hi["hi"] - hi["lo"])
        if above >= REC_TOL:
            try:
                q = Pc.solve(cstar + eps, True, solver="SCS")
                tag = "SCS"
            except AssertionError:
                import annual_design as an
                Pc.tol = an.TIGHT_TOL
                q = Pc.solve(cstar + eps, True)
                tag = "CLARABEL tight (SCS failed the feasibility check)"
            out.update(above_second=tag, above_scs_status=q["status"], above_scs_width=q["hi"] - q["lo"],
                       above_scs_max_record=float(np.max(q["raw"]["r"][:T - 1])))
            above = out["above_scs_max_record"]
        out["bracket_ok"] = bool(below > G_REC_TOL and above < REC_TOL)
        return key, out, []
    except Exception as exc:
        import traceback
        return key, dict(error=repr(exc), tb=traceback.format_exc()), []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    A = ap.parse_args()
    T = []
    for nm, S0 in plants.S0S.items():
        for s in (0.1, 0.2, 0.3):
            Pi, hs = plants.type_points(plants.Dist(S0, s, "truncated"))
            hbar = float(np.mean(hs))
            own = min(1.0, 1.0 / (e2.req() / hbar))
            for rbar in (0.0, 0.01):
                T.append(((nm, s, rbar), hbar, own, rbar))
    out, _, fails = pool(pooled_job, T, A.workers, "pooled firm under the cap")
    assert not fails, fails
    J = pd.read_csv(OUTD / "plants_pooled.csv")
    rows = []
    for (nm, s, rbar), r in sorted(out.items()):
        jj = J[(J.trunc == "truncated") & (J.ic == "cov") & np.isclose(J.S0, plants.S0S[nm]) & np.isclose(J.s, s)].iloc[0]
        rows.append(dict(S0_source=nm, s=s, rbar_pct=100 * rbar, **r, stage1_G_pooled_own=float(jj.G_pooled_own)))
    pd.DataFrame(rows).to_csv(S2 / "capped_pooled.csv", index=False)
    B = [((cont, h, rb), cont, h, rb) for cont in CONTS for h in HOURS for rb in (0.02, 0.01, 0.005)]
    bo, _, bf = pool(bracket_job, B, A.workers, "cutoff under the cap")
    assert not bf, bf
    df = pd.DataFrame([bo[k] for k in sorted(bo)])
    df.to_csv(S2 / "cap_brackets.csv", index=False)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).to_string(index=False))
    print(df.to_string(index=False))
    print("all brackets hold:", bool(df.bracket_ok.all()))


if __name__ == "__main__":
    main()
