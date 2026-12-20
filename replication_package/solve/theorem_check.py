"""The cutoff formula against the multiplier linear program at the four plants, at the minimizing prices
(results/benchmark/extensions/theorem_check.csv).
"""
import batch_env
import argparse

import numpy as np
import pandas as pd

import jobs
from closure_env import sd, MONTHS, HOURS, CONTS
from batch_env import S2, pool


def eq14(P, base, gam):
    lam, wage = base["lam"], base["trace"]["F_L"]
    full = np.maximum(gam, 0) + lam * (P.s * wage * P.k + P.xibar)
    tail = np.cumsum((P.m * full)[::-1])[::-1]
    v = (P.lam * tail - P.a * full) / lam
    return max(0.0, float(v.max())), int(np.argmax(v)), full


def job(task):
    key, cont, h = task
    try:
        out = dict(continuation=cont, hours=h)
        Pn, _, _ = jobs.build(sd(cont, closure="chosen_noreserve"), h)
        bn = Pn.solve(0.0, False)
        cn, _ = Pn.cutoff(Pn.gradients(bn["lam"], bn["trace"]["F_L"])[1], bn["lam"])
        mult_n = Pn.last_cutoff_multipliers[:Pn.nrb * Pn.t] * np.tile(bn["lam"], Pn.nrb)
        P, _, _ = jobs.build(sd(cont, closure="chosen_idle"), h)
        b = P.solve(0.0, False)
        lam = b["lam"]
        g = P.gradients(lam, b["trace"]["F_L"])[1]
        c, _ = P.cutoff(g, lam)
        d_lp = P.last_cutoff_multipliers[:P.nrb * P.t] * np.tile(lam, P.nrb)
        lpv, _ = P.tangent(g, "none")
        d_vx = np.maximum(0, -lpv.ineqlin.marginals)
        d_cl = np.maximum(0, np.asarray(b["cap_duals"], float))
        rows = P.rows
        out.update(cstar_lp_months=MONTHS * c, cstar_lp_noreserve_months=MONTHS * cn, status=b["status"])
        G = {}
        for tag, d in (("clarabel", d_cl), ("lp_own", d_lp), ("highs_vertex", d_vx), ("lp_own_noreserve", mult_n)):
            PP = Pn if tag.endswith("noreserve") else P
            v, s, full = eq14(PP, b if tag != "lp_own_noreserve" else bn, d[PP.rows["mentor"]])
            out[f"eq14_{tag}_months"] = MONTHS * v
            out[f"eq14_{tag}_year"] = 2025 + s
            G[tag] = full / (bn["lam"] if tag.endswith("noreserve") else lam)
        out["gt_max_diff_clarabel_lp"] = float(np.max(np.abs(G["clarabel"] - G["lp_own"])))
        out["gt_max_diff_vertex_lp"] = float(np.max(np.abs(G["highs_vertex"] - G["lp_own"])))
        out["gt_max_level"] = float(np.max(G["lp_own"]))
        gam = d_lp[rows["mentor"]]
        psi = g[2 * P.t:3 * P.t] - P.phi * P.m * gam
        iota = d_lp[rows["positions"]]
        tail = np.cumsum((psi - iota)[::-1])[::-1]
        out.update(psi_min_over_lambda=float(np.min(psi / lam)), psi_nonneg=bool(np.all(psi / lam >= -1e-10)),
                   tail_min_over_lambda=float(np.min(tail / lam)), tail_nonneg=bool(np.all(tail / lam >= -1e-10)),
                   tail_argmin_year=2025 + int(np.argmin(tail / lam)), iota_positive_years=int(np.sum(iota / lam > 1e-9)))
        wage = b["trace"]["F_L"]
        full = np.maximum(gam, 0) + lam * (P.s * wage * P.k + P.xibar)
        Theta = full + P.successor_cost(lam, wage)
        h_t = np.maximum(0, lam * P.s * (P.p - P.ell * wage)) - iota
        A_step4 = np.cumsum((h_t - P.m * Theta)[::-1])[::-1]
        A_mult = (1 - P.m) * d_lp[rows["keep"]] + P.m * d_lp[rows["teach"]]
        num = P.lam * np.cumsum((P.m * full)[::-1])[::-1] - P.a * full
        absent = [2025 + j for j in np.flatnonzero(b["trace"]["y"] <= 1e-9)]
        out.update(lessons_absent_years=", ".join(map(str, absent)) or "none",
                   eq14_lp_own_actual_A_months=MONTHS * max(0.0, float(np.max((num + A_step4 - A_mult) / lam))))
        return key, out, []
    except Exception as exc:
        import traceback
        return key, dict(error=repr(exc), tb=traceback.format_exc()), []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    A = ap.parse_args()
    out, _, fails = pool(job, [((c, h), c, h) for c in CONTS for h in HOURS], A.workers, "Theorem 1 at the minimizing prices")
    assert not fails, fails
    df = pd.DataFrame([out[k] for k in sorted(out)])
    df.to_csv(S2 / "theorem_check.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.6g}"))


if __name__ == "__main__":
    main()
