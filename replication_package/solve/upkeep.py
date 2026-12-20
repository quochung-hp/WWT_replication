"""Records that need upkeep: the extended planner against the fast solver, and the cutoff formula against the linear
program (results/benchmark/upkeep/).
"""
import os
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG / "solve"))
import batch_env  # noqa: E402,F401
os.chdir(PKG)
import stockflow_env
import closure_env
import time

import numpy as np
import pandas as pd

import bench
import fast
import jobpool
import jobs
import stockflow_annual

OUT = PKG / "results" / "benchmark" / "upkeep"
HALVES = (20.0, 10.0, 5.0)
lines = []


def say(s):
    print(s, flush=True)
    lines.append(s)


def delta_of(half):
    return 1 - 2 ** (-1 / half)


def theory(P, base, delta):
    lam = base["lam"]
    wage = base["trace"]["F_L"]
    price = lam * (P.s * wage * P.k + P.xibar)
    lp, _ = P.tangent(base["grad0"], "none")
    gam = np.maximum(0, -lp.ineqlin.marginals)[P.rows["mentor"]]
    G = gam + price
    m, a, lm, T = P.m, P.a, P.lam, P.t
    keep = 1 - delta
    best_c2, best_st = -np.inf, -np.inf
    for s in range(T):
        disc = keep ** np.arange(T - s)
        c2 = (lm * np.sum(disc * m[s:] * G[s:]) - a * G[s]) / lam[s]
        best_c2 = max(best_c2, c2)
        ben = lm * np.cumsum(m[s:] * G[s:])
        up_m = a * delta * np.r_[0.0, np.cumsum(G[s + 1:])]
        up_g = delta * np.r_[0.0, np.cumsum(lam[s + 1:])]
        num = ben - a * G[s] - up_m
        den = lam[s] + up_g
        best_st = max(best_st, float(np.max(num / den)))
    return max(0.0, best_c2), max(0.0, best_st)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    assert os.environ["WWT_CLOSURE"] == "chosen_noreserve"
    agree, theo = [], []
    for cont in ("stationary", "contracting"):
        for h in (12.0, 13.0):
            design = bench.nd(cont)
            P, years, pop = jobs.build(design, h)
            base = P.solve(0.0, False)
            flags = stockflow_annual.lpform(P, base)
            for half in HALVES:
                d = delta_of(half)
                X, _, _, _ = jobpool.xbuild(design, h, upkeep=d, upkeep_mode="lapse")
                for rec in (False, True):
                    c = 0.05 if rec else 0.0
                    xr = X.solve(c, rec)
                    fz = fast.solve(h, c, rec, cont=cont, upkeep=d, law="stockflow", closure="chosen_noreserve")
                    diff = abs(xr["obj"] - fz["V"])
                    agree.append(dict(continuation=cont, hours=h, half_life=half, delta=d, records=rec, xp=xr["obj"], fast=fz["V"],
                                      abs_diff=diff, ok=diff <= 1e-8, xp_status=xr["status"], fast_status=fz["status"],
                                      xp_records_total=float(np.sum(xr["trace"]["r"])), fast_records_total=float(np.sum(fz["r"]))))
                    say(f"[{'ok' if diff <= 1e-8 else 'FAIL'}] {cont:11s} {h:g} h half-life {half:g} {'records' if rec else 'none   '}: "
                        f"XP {xr['obj']:.12f} fast {fz['V']:.12f} |diff| {diff:.1e} ({xr['status']}/{fz['status']})")
                Xa = jobpool.XP(P, [dict(E=P.E, cover=P.cover, U0=P.U0, nu=P.nu)], upkeep=d, upkeep_mode="lapse")
                cut, prim = Xa.cutoff(Xa.gradients(base["lam"], base["trace"]["F_L"])[1], base["lam"])
                c2, st = theory(P, base, d)
                theo.append(dict(continuation=cont, hours=h, half_life=half, delta=d, lp_months=bench.MONTHS * cut, lp_primal_months=bench.MONTHS * prim,
                                 user_cost_months=bench.MONTHS * c2, stop_months=bench.MONTHS * st, user_cost_minus_lp=bench.MONTHS * (c2 - cut),
                                 stop_minus_lp=bench.MONTHS * (st - cut), **{k: flags[k] for k in ("positions_kept_every_date", "lessons_every_date",
                                                                                                   "record_users_worth_handoffs")}))
                say(f"      theory: LP {bench.MONTHS * cut:9.4f} mo | user-cost form {bench.MONTHS * c2:9.4f} ({bench.MONTHS * (c2 - cut):+.4f}) | "
                    f"exact stopping form {bench.MONTHS * st:9.4f} ({bench.MONTHS * (st - cut):+.4f}) | conditions: kept {flags['positions_kept_every_date']}, "
                    f"lessons {flags['lessons_every_date']}, users worth handoffs {flags['record_users_worth_handoffs']}")
    A, Th = pd.DataFrame(agree), pd.DataFrame(theo)
    A.to_csv(OUT / "agreement.csv", index=False)
    Th.to_csv(OUT / "theory.csv", index=False)
    say(f"\nagreement: {int(A.ok.sum())} of {len(A)} within 1e-8 (largest |diff| {A.abs_diff.max():.1e}); "
        f"theory: largest |user-cost form - LP| {Th.user_cost_minus_lp.abs().max():.4f} months, largest |stopping form - LP| "
        f"{Th.stop_minus_lp.abs().max():.4f} months; {time.time() - t0:.0f} s")
    (OUT / "console.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return bool(A.ok.all())


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
