"""Plants distributed around the reference plant: shares short, the value of recording across plants, and the pooled
firm (results/benchmark/out/plants*.csv).

    python solve/plants.py [--islands-only] [--workers N]
"""
import argparse
import pickle

import bench
from bench import np, pd
from scipy.optimize import brentq
from scipy.stats import norm
import jobpool
from jobpool import gain, econ_pair, xbuild
from xplanner import XP
from common import solve_logged
import pressure as e2

S0S = {"manufacturing": 0.844 * 0.640, "all industries": 0.477}
SDS = (0.1, 0.2, 0.3, 0.5)
TRUNC = {"truncated": (0.5, 2.0), "untruncated": (0.0, np.inf)}
NQ = 20001


class Dist:

    def __init__(self, S0, s, trunc):
        lo, hi = TRUNC[trunc]
        self.S0, self.s, self.trunc = S0, s, trunc
        self.a = np.log(lo) if lo > 0 else -np.inf
        self.b = np.log(hi) if np.isfinite(hi) else np.inf
        self.mu = brentq(lambda m: self._above(0.0, m) - S0, -2 * s, 2 * s, xtol=1e-13)

    def _bounds(self, m):
        return norm.cdf((self.a - m) / self.s), norm.cdf((self.b - m) / self.s)

    def _above(self, x, m):
        A, B = self._bounds(m)
        return (B - norm.cdf((np.clip(x, self.a, self.b) - m) / self.s)) / (B - A)

    def above(self, x):
        return self._above(x, self.mu)

    def quantile(self, u):
        A, B = self._bounds(self.mu)
        return self.mu + self.s * norm.ppf(A + np.asarray(u) * (B - A))


def functions(ic):
    d = pd.read_csv(bench.OUT / "pressure.csv")
    full = d[d.ic == "full"]
    return (full if ic == "full" else pd.concat([full[full.Pi <= 1], d[d.ic == "cov"]])).sort_values("Pi").reset_index(drop=True)


def demand_path():
    X, years, pop, P = xbuild(bench.nd("stationary"), 13.0)
    req = getattr(P, "taught", P.m) * P.cover / P.E
    return years, req / req[0]


def islands(D, ic, rho):
    f = functions(ic)
    lpi, W = np.log(f.Pi.to_numpy()), float(f.weight.iloc[0])
    x = D.quantile((np.arange(NQ) + 0.5) / NQ)
    inside = float(np.mean((x >= lpi[0]) & (x <= lpi[-1])))
    x = np.clip(x, lpi[0], lpi[-1])
    m = {c: float(np.mean(np.interp(x, lpi, f[c].to_numpy()))) for c in ("G_value", "D_value", "G1_value", "mastery_no", "mastery_rec")}
    years, r = rho
    rmax = float(r.max())
    out = dict(G=bench.ce(m["G_value"], W), D=bench.ce(m["D_value"], W), R=bench.ce(m["D_value"] - m["G_value"] + m["G1_value"], W),
               share_removed=100 * (m["G_value"] - m["G1_value"]) / m["D_value"], mastery_no=m["mastery_no"], mastery_rec=m["mastery_rec"],
               share_short_2025=float(D.above(0.0)), share_never_short=float(1 - D.above(-np.log(rmax))),
               share_inside_grid=inside)
    out["share_short_later"] = 1 - out["share_short_2025"] - out["share_never_short"]
    path = {int(y): float(D.above(-np.log(z))) for y, z in zip(years, r) if y <= 2070}
    return out, path


def type_points(D):
    Pi = np.exp(D.quantile((np.arange(7) + 0.5) / 7))
    return Pi, e2.req() / Pi


def types_from(P, hours, U0_shares):
    m = 1.0 / len(hours)
    return [dict(E=m * P.E * h / 13.0, cover=m * P.cover, U0=m * P.U0 * u, nu=m * P.nu) for h, u in zip(hours, U0_shares)]


def joint_job(task):
    key, S0, s, trunc, ic = task
    P, years, pop = bench.an.build(bench.nd("stationary"), 13.0)
    Pi, hs = type_points(Dist(S0, s, trunc))
    u0 = np.ones(7) if ic == "full" else np.minimum(1.0, 1.0 / Pi)
    scs = __import__("os").environ.get("WWT_JOINT_SCS", "1") != "0" and trunc == "truncated" and ic == "cov" and s == 0.2
    logs, res, X0 = [], {}, XP(P, types_from(P, hs, u0))
    X1 = XP(P, types_from(P, np.full(7, 20.0), u0))
    for name, X in (("V00", X0), ("Va0", X0), ("V01", X1), ("Va1", X1)):
        r, row = solve_logged(X, 0.05 if name[1] == "a" else 0.0, name[1] == "a", f"plants_joint|{S0:.4f}|{s}|{trunc}|{ic}|{name}", "plants",
                              "annual/xp joint", scs=scs)
        logs.append(row)
        res[name] = r
    b, W = res["V00"], float(np.sum(X0.weight))
    cstar = X0.cutoff(X0.gradients(b["lam"], b["trace"]["F_L"])[1], b["lam"])
    so, o = {k: next((l.get("second_objective") for l in logs if l["problem"].endswith("|" + k)), None) for k in res}, {k: r["obj"] for k, r in res.items()}
    ident = (abs((so["Va1"] - so["Va0"]) - ((o["V01"] - o["V00"]) - (o["Va0"] - o["V00"]) + (o["Va1"] - o["V01"])))
             if all(isinstance(v, float) for v in so.values()) else np.nan)
    D, G0, G1, R = (gain(res[x], res[y], W) for x, y in (("V01", "V00"), ("Va0", "V00"), ("Va1", "V01"), ("Va1", "Va0")))
    w = years <= 2069
    by_type = [dict(Pi=float(p), hours=float(h), G_records=float(t["r"].sum() * 7), mastery_rec=100 * float(np.mean(t["q"][w] / t["cover"][w])),
                    mastery_no=100 * float(np.mean(t0["q"][w] / t0["cover"][w])))
               for p, h, t, t0 in zip(Pi, hs, res["Va0"]["trace"]["types"], b["trace"]["types"])]
    return key, dict(S0=S0, s=s, trunc=trunc, ic=ic, Pi=Pi.tolist(), hours=hs.tolist(), weight=W, G=G0["ce"], D=D["ce"], R=R["ce"], G1=G1["ce"],
                     share_removed=100 * (G0["value"] - G1["value"]) / D["value"], identity_cross_solver=ident, cstar=cstar[0],
                     status="|".join(r["status"] for r in res.values()), certified_gap_max=max(r["hi"] - r["lo"] for r in res.values()),
                     residual_max=max(r["residual"] for r in res.values()), mastery_no=float(np.mean([x["mastery_no"] for x in by_type])),
                     mastery_rec=float(np.mean([x["mastery_rec"] for x in by_type])), by_type=by_type), logs


def pooled_job(task):
    key, S0, s, trunc, ic = task
    Pi, hs = type_points(Dist(S0, s, trunc))
    hbar = float(np.mean(hs))
    Pibar = e2.req() / hbar
    u0 = np.ones(7) if ic == "full" else np.minimum(1.0, 1.0 / Pi)
    own = 1.0 if ic == "full" else min(1.0, 1.0 / Pibar)
    f = functions(ic)
    lpi = np.log(f.Pi.to_numpy())
    isl = {c: float(np.mean(np.interp(np.log(Pi), lpi, f[c].to_numpy()))) for c in ("G_value", "D_value", "G1_value")}
    W = float(f.weight.iloc[0])
    out, logs = dict(S0=S0, s=s, trunc=trunc, ic=ic, hbar=hbar, Pibar=Pibar, coverage_pooled_own=own, coverage_mean_types=float(u0.mean()),
                     G_mean_of_islands=bench.ce(isl["G_value"], W), D_mean_of_islands=bench.ce(isl["D_value"], W),
                     share_mean_of_islands=100 * (isl["G_value"] - isl["G1_value"]) / isl["D_value"]), []
    for tag, cov in (("own", own), ("mean", float(u0.mean()))):
        row, obj, lg = econ_pair(bench.nd("stationary"), hbar, bench.E1H, U0_share=cov, cut=(tag == "own"), label=f"plants_pooled|{S0:.4f}|{s}|{trunc}|{ic}|{tag}",
                                 phase="plants", c=0.05)
        logs += lg
        out.update({f"G_pooled_{tag}": row["G"], f"D_pooled_{tag}": row["D"], f"R_pooled_{tag}": row["R"], f"share_pooled_{tag}": row["share"]})
    return key, out, logs


def dispatch(task):
    return joint_job(task[1:]) if task[0] == "joint" else pooled_job(task[1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--islands-only", action="store_true")
    A = ap.parse_args()
    rho = demand_path()
    rows, paths = [], []
    for trunc in TRUNC:
        for ic in ("cov", "full"):
            for nm, S0 in S0S.items():
                for s in SDS:
                    D = Dist(S0, s, trunc)
                    o, p = islands(D, ic, rho)
                    key = dict(trunc=trunc, ic=ic, S0_source=nm, S0=S0, s=s, mu=D.mu, main=(trunc == "truncated" and ic == "cov" and s < 0.4))
                    rows.append(dict(key, **o))
                    paths += [dict(key, year=y, share_short=v) for y, v in p.items()]
    df = pd.DataFrame(rows)
    df.to_csv(bench.OUT / "plants.csv", index=False)
    pd.DataFrame(paths).to_csv(bench.OUT / "plants_short_paths.csv", index=False)
    print(df.to_string())
    if A.islands_only:
        return
    cases = [(S0, s, "truncated", ic) for ic in ("cov", "full") for S0 in S0S.values() for s in SDS]
    cases += [(S0, s, "untruncated", "cov") for S0 in S0S.values() for s in (0.3, 0.5)]
    tasks = [(k, (k,) + c, *c) for k in ("joint", "pooled") for c in cases]
    out, log, fails = jobpool.pool(dispatch, tasks, min(A.workers, 4), "plants joint and pooled")
    pickle.dump(dict(out=out, fails=fails), open(bench.OUT / "plants_raw.pkl", "wb"))
    jobpool.save_log(bench.OUT / "plants_solver_log.csv", log)
    J = pd.DataFrame([{k: v for k, v in r.items() if k not in ("Pi", "hours", "by_type")} for kk, r in out.items() if kk[0] == "joint"])
    J.to_csv(bench.OUT / "plants_joint.csv", index=False)
    pd.DataFrame([dict(S0=r["S0"], s=r["s"], trunc=r["trunc"], ic=r["ic"], **x) for kk, r in out.items() if kk[0] == "joint" for x in r["by_type"]]).to_csv(
        bench.OUT / "plants_joint_types.csv", index=False)
    C = pd.DataFrame([r for kk, r in out.items() if kk[0] == "pooled"])
    M = C.merge(J[["S0", "s", "trunc", "ic", "G", "D", "share_removed"]].rename(columns=dict(G="G_joint", D="D_joint", share_removed="share_joint")),
                on=["S0", "s", "trunc", "ic"], how="left")
    M.to_csv(bench.OUT / "plants_pooled.csv", index=False)
    print(J.to_string())
    print(M.to_string())


if __name__ == "__main__":
    main()
