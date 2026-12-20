"""The cutoff against the preparation time of a record, for three values of lambda, at the two plants
(results/benchmark/out/technology.csv).

    python solve/technology.py [--workers N]
"""
import argparse
import itertools

import bench
from bench import np, pd, replace
import jobpool
from jobpool import xbuild, gain
from common import solve_logged
import jobs
import pressure as e2

A_GRID = (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 1.5, 1.75, 2.0, 3.0, 4.0)
LAMS = (0.25, 0.5, 0.75, 1.0)
SIGMAS = (0.25, 0.4, 0.5, 0.6, 0.75)
CS_LO = 0.05
REF_CHECK = [(0.5, 1.0)]


def pts():
    q = e2.req()
    return {"12h": q / 12.0, "13h": q / 13.0, "1.06": 1.06, "1.12": 1.12, "1.20": 1.20}


def base_for(Pi):
    h = e2.req() / Pi
    X, years, pop, P = xbuild(bench.nd("stationary"), h)
    b, row = solve_logged(X, 0.0, False, f"technology|Pi={Pi:g}|no records", "technology", "annual/xp")
    return X, years, pop, P, b, row


def cell_job(task):
    key, name, Pi, a, lam = task
    h = e2.req() / Pi
    X, years, pop, P = xbuild(bench.nd("stationary"), h)
    Xa, _, _, _ = xbuild(bench.nd("stationary"), h, lam=lam, a=a)
    logs = []
    b, row0 = solve_logged(X, 0.0, False, f"technology|{name}|no records", "technology", "annual/xp", scs=False)
    logs.append(row0)
    g = Xa.gradients(b["lam"], b["trace"]["F_L"])[1]
    cstar, primal = Xa.cutoff(g, b["lam"])
    W = float(np.sum(X.weight))
    V0 = dict(lo=b["lo"], hi=b["hi"])
    out = dict(point=name, Pi=Pi, hours=h, a=a, lam=lam, k=a / lam, cstar=cstar, cstar_over_lam=cstar / lam, cstar_primal=primal, cells=[])
    if cstar > 1e-6:
        pl, r1 = solve_logged(Xa, CS_LO, True, f"technology|{name}|a={a:g}|lam={lam}|planner c=.05", "technology", "annual/xp", scs=False)
        logs.append(r1)
        G05 = gain(pl, V0, W)
        outlay_pl = float(CS_LO * np.dot(pl["lam"], pl["trace"]["r"]))
        for s in SIGMAS:
            rp = Xa.solve(CS_LO / s, True)
            logs.append(dict(phase="technology", problem=f"{name}|a={a:g}|lam={lam}|planner c=.05/sigma {s}", model="annual/xp", T=Xa.t, c=CS_LO / s,
                             records=True, objective=rp["obj"], lower_bound=rp["lo"], upper_bound=rp["hi"], status=rp["status"], iterations=rp["iters"]))
            mk, r2 = solve_logged(Xa, CS_LO, True, f"technology|{name}|a={a:g}|lam={lam}|market sigma={s}", "technology", "annual/xp", fix_r=rp["raw"]["r"], scs=False)
            logs.append(r2)
            Gm = gain(mk, V0, W)
            Sb = gain(pl, mk, W)
            rm = float(np.sum(mk["trace"]["r"]))
            rpn = float(np.sum(pl["trace"]["r"]))
            outlay = bench.ce((1 - s) * outlay_pl, W)
            mid = 0.5 * (1 + s) * cstar
            pm, r3 = solve_logged(Xa, mid, True, f"technology|{name}|a={a:g}|lam={lam}|planner mid sigma={s}", "technology", "annual/xp", scs=False)
            logs.append(r3)
            Gmid = gain(pm, V0, W)
            out_mid = float(mid * np.dot(pm["lam"], pm["trace"]["r"]))
            c_out = bench.ce((1 - s) * out_mid, W)
            out["cells"].append(dict(sigma=s, cstar=cstar, lower=s * cstar, upper=cstar, lower_months=bench.MONTHS * s * cstar, upper_months=bench.MONTHS * cstar,
                                     c=CS_LO, G_planner=G05["ce"], G_market=Gm["ce"], subsidy=Sb["ce"], market_records_pct=100 * rm / rpn if rpn > 1e-9 else np.nan,
                                     outlay_ce=outlay, mcpf=1 + Sb["ce"] / outlay if outlay > 1e-12 else np.nan,
                                     c_mid=mid, mid_months=bench.MONTHS * mid, Gmid_planner=Gmid["ce"], Gmid_market=0.0, subsidy_mid=Gmid["ce"],
                                     market_records_mid_pct=0.0, mcpf_mid=1 + Gmid["ce"] / c_out if c_out > 1e-12 else np.nan))
    return (name, a, lam), out, logs


def check_job(task):
    _, name, Pi, a, lam = task
    h = e2.req() / Pi
    Xa, years, pop, P = xbuild(bench.nd("stationary"), h, lam=lam, a=a)
    X, _, _, _ = xbuild(bench.nd("stationary"), h)
    b = X.solve(0.0, False)
    import annual_design as an
    cf = an.cutoff_full(Xa, b, f"technology check {name}")
    cstar = cf["lp_dual"]
    rows = []
    for s in (0.25, 0.5, 0.75):
        mid = 0.5 * (1 + s) * cstar
        rp = Xa.solve(mid / s, True)
        mk = Xa.solve(mid, True, fix_r=rp["raw"]["r"])
        rows.append((s, float(np.sum(rp["trace"]["r"])), float(np.sum(mk["trace"]["r"])), mk["lo"] - b["lo"]))
    return (name, a, lam), dict(lp=cstar, bis=cf["bisection"], ok=cf["bracket_ok"], mid=rows), []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    A = ap.parse_args()
    import pickle
    P = pts()
    tasks = [(("cell", n, a, l), n, Pi, a, l) for n, Pi in P.items() for a in A_GRID for l in LAMS]
    out, log, fails = jobpool.pool(cell_job, tasks, A.workers, "technology cells")
    pickle.dump(dict(out=out, fails=fails), open(bench.OUT / "technology_raw.pkl", "wb"))
    jobpool.save_log(bench.OUT / "technology_solver_log.csv", log)
    chk, _, f2 = jobpool.pool(check_job, [(("chk", n, a, l), n, Pi, a, l) for n, Pi in P.items() for a, l in REF_CHECK] , A.workers, "technology checks")
    pickle.dump(chk, open(bench.OUT / "technology_checks.pkl", "wb"))
    print(chk)


if __name__ == "__main__":
    main()
