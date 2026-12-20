"""Summaries of the documentation and cost-reading runs (results/benchmark/out/documentation_fit.csv,
cost_reading.csv).

    python solve/extensions_post.py documentation|cost_reading
"""
import argparse
import math
import pickle

import bench
from bench import np, pd
from scipy.interpolate import PchipInterpolator
from scipy.stats import norm
import plants as e3
import fast as F
import extensions as V

OUT, CE = bench.OUT, F.ce
NP, NC = 4001, 2000
XG = np.linspace(0.0, 1.0, 2001)
LG = np.linspace(0.0, math.log(100.0), 2001)
TARGET = 0.312


class Seg:

    def __init__(self, Pi):
        self.Pi = np.asarray(Pi)
        self.lo, self.hi = np.flatnonzero(self.Pi < 1), np.flatnonzero(self.Pi >= 1)

    def weights(self, x):
        j, k, w = np.zeros(len(x), int), np.zeros(len(x), int), np.zeros(len(x))
        for idx, m in ((self.lo, x < 0), (self.hi, x >= 0)):
            lp = np.log(self.Pi[idx])
            y = np.clip(x[m], lp[0], lp[-1])
            a = np.clip(np.searchsorted(lp, y, side="right") - 1, 0, len(lp) - 2)
            j[m], k[m], w[m] = idx[a], idx[a + 1], (y - lp[a]) / (lp[a + 1] - lp[a])
        return j, k, w


def plants(src, s):
    x = e3.Dist(e3.S0S[src], s, "truncated").quantile((np.arange(NP) + 0.5) / NP)
    return x, np.exp(x) >= V.PIS[0]


def solve_median(share, lo=1e-6, hi=1e9):
    up = share(hi) > share(lo)
    if (share(hi) if up else share(lo)) <= TARGET:
        return np.nan
    while hi / lo > 1 + 1e-10:
        m = math.sqrt(lo * hi)
        lo, hi = (lo, m) if (share(m) > TARGET) == up else (m, hi)
    return math.sqrt(lo * hi)


def cost_reading():
    o = pickle.load(open(OUT / "cost_reading_nodes.pkl", "rb"))
    nodes = [o[(p,)] for p in V.PIS]
    seg, cs = Seg(V.PIS), np.array([n["cstar"] if n["cstar"] > 0.02 else 0.0 for n in nodes])
    D, W = np.array([n["D"] for n in nodes]), nodes[0]["W"]
    xd = np.r_[V.XD, 1.0]

    def curve(y):
        return PchipInterpolator(xd, np.r_[y, 0.0])(np.maximum(XG, V.XD[0])) if len(y) else np.zeros_like(XG)
    tab = {("p", v): np.array([curve(n["Gp" + v]) for n in nodes]) for v in ("", "2")} | {(s, v): np.array([curve(n["Gm" + v][s]) for n in nodes]) for s in V.SIG5 for v in ("", "2")}
    rows = []
    for src in e3.S0S:
        for s in (0.1, 0.2, 0.3):
            x, on = plants(src, s)
            j, k, w = seg.weights(x[on])
            c_ = (1 - w) * cs[j] + w * cs[k]
            c_[(cs[j] == 0) | (cs[k] == 0)] = 0.0
            Dm = float(((1 - w) * D[j] + w * D[k]).sum() / NP)
            for sg in V.SIG5:
                for sd in (0.5, 1.0, 1.5):
                    pos = c_ > 0
                    lc = np.log(c_[pos])
                    m = solve_median(lambda m: norm.cdf((lc + math.log(sg) - math.log(m)) / sd).sum() / NP)
                    c = m * np.exp(sd * norm.ppf((np.arange(NC) + 0.5) / NC))
                    E = {}
                    for v in ("", "2"):
                        for name, key, top in (("p", "p", 1.0), ("m", sg, sg)):
                            T, acc = tab[(key, v)], 0.0
                            for a, b, q, z in zip(j[pos], k[pos], w[pos], c_[pos]):
                                r = c / (top * z)
                                y = np.interp(r, XG, (1 - q) * T[a] + q * T[b], right=0.0)
                                acc += float(np.where(r < 1, y, 0.0).mean())
                            E[name + v] = acc / NP
                    g = lambda u: CE(u, W)
                    pr = norm.cdf((lc - math.log(m)) / sd).sum() / NP
                    rows.append(dict(S0_source=src, s=s, sigma=sg, sd_log_cost=sd, median_goods=m, median_months=180 * m, planner_records=pr, window=pr - TARGET, G_planner=g(E["p"]), G_market=g(E["m"]),
                                     subsidy=g(E["p"] - E["m"]), hours_none=g(Dm), hours_market=g(Dm - E["m"]), hours_subsidy=g(Dm - E["p"]), removed_market=100 * E["m"] / Dm, removed_subsidy=100 * E["p"] / Dm,
                                     G_planner_scs=g(E["p2"]), G_market_scs=g(E["m2"]), subsidy_scs=g(E["p2"] - E["m2"])))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cost_reading.csv", index=False)
    pd.set_option("display.width", 260)
    show = ["S0_source", "s", "sigma", "sd_log_cost", "median_months", "window", "G_planner", "G_market", "subsidy", "removed_market"]
    print(df[[c for c in show if c in df.columns]].round(4).to_string())


def documentation():
    o = pickle.load(open(OUT / "documentation_nodes.pkl", "rb"))
    df = pd.DataFrame(documentation_rows(o))
    df[df.k == 0.5].to_csv(OUT / "documentation_fit.csv", index=False)
    df[df.k == 0.25].to_csv(OUT / "documentation_fast.csv", index=False)
    pd.set_option("display.width", 260)
    print(df.round(3).to_string())


def documentation_rows(o, variants=("upkeep", "common"), sources=None, sigmas=None):
    sources = list(e3.S0S) if sources is None else list(sources)
    sigmas = V.SIG5 if sigmas is None else tuple(sigmas)
    seg, rows = Seg(V.PIS), []
    xg = np.r_[0.0, np.log(V.X5)]
    for variant in variants:
        for src in sources:
            for s in (0.1, 0.2, 0.3):
                x, on = plants(src, s)
                j, kk, w = seg.weights(x[on])
                med = {}
                for k in (0.5, 0.25):
                    N = [o[(variant, k, p)] for p in V.PIS]
                    W, D = N[0]["W"], np.array([n["D"] for n in N])
                    Dm = float(((1 - w) * D[j] + w * D[kk]).sum() / NP)
                    lb = {}
                    for key, col in (("p", "be_planner"), (0.5, "be_05"), (0.25, "be_025")):
                        b = np.array([n[col] for n in N], float)
                        l = np.where(np.isfinite(b), np.log(np.where(np.isfinite(b), b, 1.0)), np.inf)
                        bad = ~np.isfinite(l[j]) | ~np.isfinite(l[kk])
                        lb[key] = np.where(bad, np.inf, (1 - w) * np.where(bad, 0, l[j]) + w * np.where(bad, 0, l[kk]))

                    def curve(y):
                        return np.zeros_like(LG) if not y else PchipInterpolator(xg, np.r_[0.0, [y[q] for q in V.X5]])(LG)
                    T = {"p": np.array([curve(n["G"]) for n in N])} | {sg: np.array([curve(n["M"][sg]) for n in N]) for sg in sigmas}
                    for sg in sigmas:
                        for sd in (0.5, 0.7, 1.0):
                            sh = lambda m, key: float(norm.cdf((math.log(m) - lb[key][np.isfinite(lb[key])]) / sd).sum() / NP)
                            if k == 0.5:
                                med[(sg, sd)] = solve_median(lambda m: sh(m, sg), 1e-3, 1e7)
                            m = med[(sg, sd)]
                            if not np.isfinite(m):
                                continue
                            lh = math.log(m) + sd * norm.ppf((np.arange(NC) + 0.5) / NC)
                            E = {}
                            for name, key in (("p", "p"), ("m", sg)):
                                acc = 0.0
                                for a, b, q, l0 in zip(j, kk, w, lb[key]):
                                    if np.isfinite(l0):
                                        r = lh - l0
                                        acc += float(np.where(r > 0, np.interp(r, LG, (1 - q) * T[key][a] + q * T[key][b]), 0.0).mean())
                                E[name] = acc / NP
                            g = lambda u: CE(u, W)
                            rows.append(dict(variant=variant, S0_source=src, s=s, k=k, sigma=sg, sd_log_half_life=sd, median_half_life=m, market_records=sh(m, sg), planner_records=sh(m, "p"), window=sh(m, "p") - sh(m, sg), G_planner=g(E["p"]), G_market=g(E["m"]),
                                             subsidy=g(E["p"] - E["m"]), hours_none=g(Dm), hours_market=g(Dm - E["m"]), hours_subsidy=g(Dm - E["p"]), removed_market=100 * E["m"] / Dm, removed_subsidy=100 * E["p"] / Dm))
    return rows


def direct(args):
    Pi, c, u0, sg = args
    h = F.REQ / Pi
    b = F.solve(h, 0.0, False, U0=u0)["V"]
    p = F.solve(h, c, True, U0=u0)["V"] - b
    r = np.maximum(F.solve(h, c / sg, True, U0=u0)["r"], 0) * (1 - 1e-7)
    return p, F.solve(h, c, True, U0=u0, fix_r=r)["V"] - b


def direct9(args):
    Pi, hl, u0, sg, variant = args
    h, kw = F.REQ / Pi, V.kw_half(variant, hl)
    b = F.solve(h, 0.0, False, U0=u0, **({} if variant == "upkeep" else kw))["V"]
    p = F.solve(h, 0.05, True, U0=u0, **kw)["V"] - b
    r = np.maximum(F.solve(h, 0.05 / sg, True, U0=u0, **kw)["r"], 0) * (1 - 1e-7)
    return p, F.solve(h, 0.05, True, U0=u0, fix_r=r, **kw)["V"] - b


def check():
    from concurrent.futures import ProcessPoolExecutor
    out, n, rng = [], 900, np.random.default_rng(5)
    for kind, f, fn in (("cost", "cost_reading.csv", direct), ("half-life", "documentation_fit.csv", direct9)):
        d = pd.read_csv(OUT / f)
        d = d[(d.S0_source == "manufacturing") & (d.s == 0.2) & (d.sigma == 0.5)]
        d = d[d.sd_log_cost == 1.0] if kind == "cost" else d[(d.sd_log_half_life == 0.7) & (d.variant == "upkeep")]
        r = d.iloc[0]
        u = (np.arange(n) + rng.random(n)) / n
        Pi = np.exp(e3.Dist(e3.S0S["manufacturing"], 0.2, "truncated").quantile(rng.permutation(u)))
        z = norm.ppf((np.arange(n) + rng.random(n)) / n)
        v = r.median_goods * np.exp(r.sd_log_cost * z) if kind == "cost" else r.median_half_life * np.exp(r.sd_log_half_life * z)
        keep = Pi >= V.PIS[0]
        pts = [(float(p), float(q), min(1, 1 / p), 0.5) + (() if kind == "cost" else ("upkeep",)) for p, q in zip(Pi[keep], v[keep])]
        with ProcessPoolExecutor(5) as ex:
            R = np.array(list(ex.map(fn, pts, chunksize=10)))
        z = np.zeros((n, 2))
        z[keep] = R
        z = 100 * z / 1.7764003584554733
        se = z.std(0) / math.sqrt(n)
        sub = z[:, 0] - z[:, 1]
        out.append(dict(experiment=kind, draws=n, planner_direct=z[:, 0].mean(), planner_interp=r.G_planner, se_planner=se[0], market_direct=z[:, 1].mean(), market_interp=r.G_market, se_market=se[1], subsidy_direct=sub.mean(), subsidy_interp=r.subsidy, se_subsidy=sub.std() / math.sqrt(n),
                        share_market_direct=float((z[:, 1] > 1e-6).mean()), share_planner_direct=float((z[:, 0] > 1e-6).mean()), share_planner_interp=r.planner_records))
    pd.DataFrame(out).to_csv(OUT / "extensions_check.csv", index=False)
    print(pd.DataFrame(out).T.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+")
    for w in ap.parse_args().what:
        globals()[w]()
