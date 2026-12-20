"""The cutoff against the preparation time when trainees cannot pay for their training.
"""
import argparse
import pickle

import bench
from bench import np, pd
import jobpool
from jobpool import xbuild
import pressure as e2
from technology import pts, SIGMAS, A_GRID
from wedge import wedge_eq, with_tq, with_charge

LAMS_V = (1.0, 0.5)


def firm_grad(X, b, sigma):
    lam, wage = b["lam"], b["trace"]["F_L"]
    g = X.gradients(lam, wage)[1]
    if getattr(X, "law", "capacity") == "stockflow":
        return g - X.Hm.T @ (((1 - sigma) / sigma) * lam * (X.g + X.tau * wage))
    extra = ((1 - sigma) / sigma) * lam * X.m * (X.g + X.tau * wage)
    return g - X.Qm.T @ extra


def lp_bisect(X, grad, lam, hi):
    def rec(c):
        lp, _ = X.tangent(grad - c * (X.Rg.T @ lam), "free")
        return float(sum(lp.x[k["r"]].sum() for k in X.col)) > 1e-9
    if not rec(0.0):
        return 0.0
    lo, hi = 0.0, max(hi * 1.5, 0.1)
    while rec(hi):
        hi *= 2
        if hi > 1e3:
            return float("inf")
    while hi - lo > 1e-6:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if rec(mid) else (lo, mid)
    return 0.5 * (lo + hi)


def job(task):
    key, name, Pi, sigma = task
    h = e2.req() / Pi
    X, years, pop, P = xbuild(bench.nd("stationary"), h)
    b = X.solve(0.0, False)
    W = float(np.sum(X.weight))
    eq = wedge_eq(X, 0.0, sigma, training_tax=True, with_records=False)
    logs = [dict(phase="technology_trainees", problem=f"{name}|sigma={sigma}|no records", model="annual/xp", T=X.t, c=0.0, records=False, objective=b["obj"],
                 lower_bound=b["lo"], upper_bound=b["hi"], status=b["status"], iterations=b["iters"], max_violation=b["raw_violation"]),
            dict(phase="technology_trainees", problem=f"{name}|sigma={sigma}|trainee-wedge equilibrium, no records", model="annual/xp", T=X.t, c=0.0, records=False,
                 objective=eq["res"]["obj"], lower_bound=eq["res"]["lo"], upper_bound=eq["res"]["hi"], status=eq["res"]["status"],
                 iterations=eq["iters"], max_violation=eq["delta"], flag="" if eq["converged"] else "fixed point not converged")]
    k_share = float(np.sum(b["lam"] * X.m * (X.g + X.tau * b["trace"]["F_L"]) * b["trace"]["q"]) / np.sum(b["h"] * b["trace"]["q"]))
    rows = []
    for lam in LAMS_V:
        for a in A_GRID:
            Xa, _, _, _ = xbuild(bench.nd("stationary"), h, lam=lam, a=a)
            cp = Xa.cutoff(Xa.gradients(b["lam"], b["trace"]["F_L"])[1], b["lam"])[0]
            gf = firm_grad(Xa, b, sigma)
            cf = Xa.cutoff(gf, b["lam"])[0]
            cfb = lp_bisect(Xa, gf, b["lam"], cf)
            Xt = with_charge(Xa, eq["tq"])
            ge = Xt.gradients(eq["res"]["lam"], eq["res"]["trace"]["F_L"])[1]
            ce_ = Xt.cutoff(ge, eq["res"]["lam"])[0]
            rows.append(dict(point=name, Pi=Pi, hours=h, sigma=sigma, a=a, lam=lam, k=a / lam, cstar_planner=cp, market_s2=sigma * cp,
                             market_fixed=sigma * cf, market_fixed_bisection=sigma * cfb, market_production=sigma * ce_,
                             fixed_positions_dropped=float(np.sum(np.minimum(0, np.sign(gf[Xa.col[0]["u"]])) != 0)),
                             months_s2=bench.MONTHS * sigma * cp, months_fixed=bench.MONTHS * sigma * cf, months_production=bench.MONTHS * sigma * ce_,
                             welfare_cost_trainee_wedge_ce=bench.ce(eq["value"] - b["lo"], W), eq_iters=eq["iters"], eq_delta=eq["delta"],
                             eq_converged=eq["converged"], k_over_pi=k_share))
            if a == 0.5 and lam == 1.0 and sigma == 0.5 and name in ("12h", "13h"):
                cm = sigma * ce_
                for tag, f in (("below", 0.98), ("above", 1.02)):
                    w = wedge_eq(Xa, f * cm, sigma, training_tax=True)
                    rows[-1][f"check_{tag}_records"] = float(w["r"].sum())
                    rows[-1][f"check_{tag}_converged"] = w["converged"]
                    rows[-1][f"check_{tag}_delta"] = w["delta"]
    return (name, sigma), rows, logs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    A = ap.parse_args()
    tasks = [((n, s), n, Pi, s) for n, Pi in pts().items() for s in SIGMAS]
    out, log, fails = jobpool.pool(job, tasks, A.workers, "technology trainees cannot pay")
    pickle.dump(dict(out=out, fails=fails), open(bench.OUT / "technology_trainees_raw.pkl", "wb"))
    jobpool.save_log(bench.OUT / "technology_trainees_solver_log.csv", log)
    df = pd.DataFrame([r for v in out.values() for r in v]).sort_values(["point", "sigma", "lam", "a"])
    df.to_csv(bench.OUT / "technology_trainees.csv", index=False)
    print(df[(df.a == 0.5) & (df.lam == 1.0)][["point", "sigma", "cstar_planner", "market_s2", "market_fixed", "market_fixed_bisection",
                                               "market_production", "eq_converged", "eq_delta"]].to_string())


if __name__ == "__main__":
    main()
