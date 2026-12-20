"""The industry regressions from evidence/data/industry_panel.csv (evidence/out/industry_*.csv).
"""
import itertools
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
DATA, OUT = CODE.parent / "data", CODE.parent / "out"
PKG = CODE.parents[1]
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

RNG = np.random.default_rng(20261201)
IND = ["con", "mfg", "util", "ict", "trans", "trade", "fin", "realest", "prof", "hotel", "living", "edu", "health", "compound", "othsvc"]
U18 = [i for i in IND if i not in ("mfg", "trade")] + ["mfg_cons", "mfg_mat", "mfg_mach", "sub_whole", "sub_retail"]
MU = {"mu55": "departures at 55+ (main)", "mu_ret": "mandatory retirement and contract expiry at 60+", "quit_u45": "quits under 45 (placebo)", "sep": "all separations (placebo)"}
DE = {"waste": "technical change makes training pointless (main)", "obsol_c": "know-how dates too fast to hand down (FY2018, 2025)", "jip_delta": "depreciation of equipment, software, R&D (JIP)"}
Y = {"docu": "documentation, % of establishments", "ln_rel": "100 ln(documentation / rehiring)"}
z = lambda x: (x - x.mean()) / x.std(ddof=1)


def load():
    d = pd.read_csv(DATA / "industry_panel.csv")
    d["ln_rel"] = 100 * d.ln_rel.replace([np.inf, -np.inf], np.nan)
    return d


def means(d, units):
    m = d[d.ind.isin(units)].groupby("ind")[["docu", "rehire", "ln_rel", "docu_c", *MU, "teinen", "old_share", "waste", "obsol_c", "jip_delta", "big", "it_share"]].mean()
    m["ln_rel"] = 100 * np.log(m.docu / m.rehire)
    return m


def perm_p(y, X, k, n=20000):
    Z = np.delete(X, k, axis=1)
    H = Z @ np.linalg.pinv(Z)
    ry = y - H @ y
    rx = X[:, k] - H @ X[:, k]
    b = abs(rx @ ry)
    c = 0
    for _ in range(n):
        p = RNG.permutation(len(y))
        rp = rx[p] - H @ rx[p]
        c += abs(rp @ ry) / np.sqrt((rp @ rp) / (rx @ rx)) >= b - 1e-12
    return (c + 1) / (n + 1)


def between(d, units, label):
    m = means(d, units)
    rows = []
    for y, mu, de, size in itertools.product(Y, MU, [None, *DE], (False, True)):
        cols = [mu] + ([de] if de else []) + (["big"] if size else [])
        s = m[[y, *cols]].dropna()
        if len(s) < len(cols) + 4:
            continue
        X = sm.add_constant(s[cols].apply(z))
        r = sm.OLS(s[y], X).fit()
        hc = r.get_robustcov_results("HC3")
        A = X.to_numpy()
        row = dict(sample=label, outcome=y, mu=mu, delta=de or "none", size=size, n=len(s), r2=r.rsquared, b_mu=r.params[mu], se_mu=hc.bse[1], p_mu_hc3=hc.pvalues[1], p_mu_perm=perm_p(s[y].to_numpy(), A, 1))
        if de:
            row.update(b_delta=r.params[de], se_delta=hc.bse[2], p_delta_hc3=hc.pvalues[2], p_delta_perm=perm_p(s[y].to_numpy(), A, 2))
        if size:
            row.update(b_size=r.params["big"], p_size_hc3=hc.pvalues[-1])
        rows.append(row)
    return rows


def wild(y, X, k, g, B=4999):
    ids = np.unique(g)
    G = len(ids)
    idx = [np.flatnonzero(g == i) for i in ids]

    def tstat(yy):
        XtX = np.linalg.pinv(X.T @ X)
        b = XtX @ X.T @ yy
        u = yy - X @ b
        M = sum(np.outer(X[i].T @ u[i], X[i].T @ u[i]) for i in idx)
        V = XtX @ M @ XtX * G / (G - 1)
        return b, np.sqrt(np.diag(V))
    b, se = tstat(y)
    t0 = b[k] / se[k]
    Z = np.delete(X, k, axis=1)
    f0 = Z @ np.linalg.lstsq(Z, y, rcond=None)[0] if Z.shape[1] else np.zeros_like(y)
    u0 = y - f0
    W = np.array([-np.sqrt(1.5), -1, -np.sqrt(.5), np.sqrt(.5), 1, np.sqrt(1.5)])
    c = 0
    for _ in range(B):
        w = RNG.choice(W, G)
        ys = f0.copy()
        for j, i in enumerate(idx):
            ys[i] += u0[i] * w[j]
        bb, ss = tstat(ys)
        c += abs(bb[k] / ss[k]) >= abs(t0)
    return b[k], se[k], (c + 1) / (B + 1)


def demean(a, keys):
    a = a.astype(float).copy()
    for _ in range(200):
        prev = a.copy()
        for k in keys:
            a = a - pd.DataFrame(a).groupby(k).transform("mean").to_numpy()
        if np.abs(a - prev).max() < 1e-12:
            break
    return a


def pooled(d, units, label):
    rows = []
    for y, mu, de, size, fe in itertools.product(Y, MU, ("waste", "jip_delta"), (False, True), ("year", "industry and year")):
        if fe != "year" and de == "jip_delta":
            continue
        cols = [mu, de] + (["big"] if size else [])
        s = d[d.ind.isin(units)][["ind", "fy", y, *cols]].dropna()
        sd = s.groupby("ind")[cols].mean().std(ddof=1)
        A = demean(np.column_stack([s[y], s[cols] / sd]), [s.fy.to_numpy()] + ([s.ind.to_numpy()] if fe != "year" else []))
        g = s.ind.to_numpy()
        b, se, p = wild(A[:, 0], A[:, 1:], 0, g)
        bd, sed, pd_ = wild(A[:, 0], A[:, 1:], 1, g)
        rows.append(dict(sample=label, outcome=y, mu=mu, delta=de, size=size, fe=fe, n=len(s), clusters=s.ind.nunique(), b_mu=b, se_mu=se, p_mu_wild=p, b_delta=bd, se_delta=sed, p_delta_wild=pd_))
    return rows


def robust(d):
    rows = []
    m = means(d, IND)
    for y, x in itertools.product(Y, [*MU, *DE, "big", "old_share"]):
        s = m[[y, x]].dropna()
        r, p = spearmanr(s[y], s[x])
        rows.append(dict(kind="Spearman", outcome=y, x=x, n=len(s), value=r, p=p))
    for y, de in itertools.product(Y, DE):
        for size in (False, True):
            b = []
            cols = ["mu55", de] + (["big"] if size else [])
            s0 = m[[y, *cols]].dropna()
            for i in s0.index:
                s = s0.drop(i)
                r = sm.OLS(s[y], sm.add_constant(s[cols].apply(z))).fit()
                b.append((i, r.params["mu55"], r.params[de]))
            b = pd.DataFrame(b, columns=["out", "bm", "bd"])
            rows.append(dict(kind="leave one out, mu55", outcome=y, x=f"with {de}{', size' if size else ''}", n=len(s0), value=b.bm.min(), p=b.bm.max()))
            rows.append(dict(kind=f"leave one out, {de}", outcome=y, x=f"with mu55{', size' if size else ''}", n=len(s0), value=b.bd.min(), p=b.bd.max()))
    return rows


def size_turn():
    L = pd.read_csv(PKG / "data" / "hrd_long.csv")
    L = L[(L["pop"] == "all") & L["var"].isin(["docu", "docu_c", "rehire", "any"])]
    out = {}
    for dim in ("firm", "est", "turn", "regshare"):
        x = L[L.dim == dim].pivot_table(index=["fy", "unit"], columns="var", values="value").reset_index()
        x = x[(x.fy >= (2009 if dim in ("firm", "est") else 2018)) & (x.fy <= 2025)]
        if dim in ("firm", "est"):
            keep = [f"{dim[0]}{s}" for s in ("30_49", "50_99", "100_299", "300_999", "1000p")]
            x = x[x.unit.isin(keep)]
        if dim == "regshare":
            x = x[x.unit.str.contains("％")]
        x["rel"] = x.docu / x.rehire
        a = x.groupby("unit").agg(docu=("docu", "mean"), docu_sd=("docu", "std"), rehire=("rehire", "mean"), rel=("rel", "mean"), years=("fy", "nunique"), docu_c=("docu_c", "mean"))
        out[dim] = a.reset_index().assign(dim=dim)
        if dim in ("firm", "est"):
            lo, hi = x[x.unit == f"{dim[0]}30_49"].set_index("fy"), x[x.unit == f"{dim[0]}1000p"].set_index("fy")
            out[dim].attrs["higher"] = int((hi.docu > lo.docu).sum()), int((hi.rel > lo.rel).sum()), len(lo)
            print(dim, "largest above smallest in", out[dim].attrs["higher"])
    return pd.concat([out["firm"], out["est"]]), pd.concat([out["turn"], out["regshare"]])


def jilpt():
    Q = pd.DataFrame([("plastics", "m18", 548, 49.3, 31.4, [55]), ("iron and steel", "m22", 159, 48.4, 22.6, [29, 30]), ("non-ferrous metals", "m23", 191, 49.2, 37.2, [31, 32]), ("fabricated metal", "m24", 1162, 53.1, 28.2, [33, 34]),
                      ("general machinery", "m25", 199, 62.8, 29.1, [35]), ("production machinery", "m26", 446, 62.3, 32.5, [36]), ("business machinery", "m27", 198, 61.6, 31.3, [37, 38]), ("electronic components", "m28", 250, 49.6, 35.2, [40, 41]),
                      ("electrical machinery", "m29", 501, 55.5, 36.1, [42, 43, 44, 45]), ("ICT equipment", "m30", 21, 52.4, 47.6, [46, 47, 48]), ("transport equipment", "m31", 579, 58.0, 30.4, [49, 50, 51])],
                     columns=["industry", "code", "firms", "rehire", "docu", "jip"])
    dd, ss = pd.read_csv(DATA / "et_departures.csv"), pd.read_csv(DATA / "et_stock.csv")
    yrs = range(2021, 2026)
    old = ["55～59歳", "60～64歳", "65歳以上"]
    x = pd.read_csv(DATA / "jip_sector_delta.csv").set_index("sec")
    for i, r in Q.iterrows():
        D, S = dd[(dd.ind == r.code) & dd.year.isin(yrs)], ss[(ss.ind == r.code) & ss.year.isin(yrs) & (ss.age == "計")]
        assert len(S) == 5, r.industry
        Q.loc[i, "mu55"] = 100 * D[D.age.isin(old)].total.sum() / S.employees.sum()
        Q.loc[i, "sep"] = 100 * D[D.age == "計"].total.sum() / S.employees.sum()
        w = x.loc[r.jip, "w"]
        Q.loc[i, "jip_delta"] = float((w * x.loc[r.jip, "delta"]).sum() / w.sum())
    Q["ln_rel"] = 100 * np.log(Q.docu / Q.rehire)
    rows = []
    for y in Y:
        for cols in (["mu55"], ["jip_delta"], ["mu55", "jip_delta"], ["sep"]):
            for w, lab in ((None, "unweighted, 11"), ("firms", "weighted by firms"), ("no21", "without ICT equipment (21 firms)")):
                s = Q if w != "no21" else Q[Q.firms > 30]
                X = sm.add_constant(s[cols].apply(z))
                r = sm.WLS(s[y], X, weights=s.firms).fit() if w == "firms" else sm.OLS(s[y], X).fit()
                hc = r.get_robustcov_results("HC3")
                for k, c in enumerate(cols, 1):
                    rows.append(dict(outcome=y, regressors=" + ".join(cols), x=c, weighting=lab, n=len(s), b=r.params[c], se=hc.bse[k], p=hc.pvalues[k], p_perm=perm_p(s[y].to_numpy(), X.to_numpy(), k) if w != "firms" else np.nan))
    return Q, pd.DataFrame(rows)


def main():
    d = load()
    m = means(d, IND)
    m.round(3).to_csv(OUT / "industry_means.csv")
    B = pd.DataFrame(between(d, IND, "15 industries") + between(d, U18, "18 units (no size control)") if False else between(d, IND, "15 industries"))
    d18 = d.copy()
    B18 = pd.DataFrame([r for r in between(d18, U18, "18 units")if not r["size"]])
    B = pd.concat([B, B18])
    B.to_csv(OUT / "industry_between.csv", index=False)
    P = pd.DataFrame(pooled(d, IND, "15 industries"))
    P.to_csv(OUT / "industry_pooled.csv", index=False)
    R = pd.DataFrame(robust(d))
    R.to_csv(OUT / "industry_robust.csv", index=False)
    S, T = size_turn()
    S.to_csv(OUT / "industry_size.csv", index=False)
    T.to_csv(OUT / "industry_turn.csv", index=False)
    Q, J = jilpt()
    Q.drop(columns="jip").to_csv(OUT / "industry_jilpt_data.csv", index=False)
    J.to_csv(OUT / "industry_jilpt.csv", index=False)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 400)
    pd.set_option("display.max_columns", 40)
    print(m.round(2).sort_values("docu").to_string())
    print(B.round(3).to_string())
    print(P.round(3).to_string())
    print(R.round(3).to_string())
    print(S.round(2).to_string())
    print(T.round(2).to_string())
    print(Q.round(2).to_string())
    print(J.round(3).to_string())


if __name__ == "__main__":
    main()
