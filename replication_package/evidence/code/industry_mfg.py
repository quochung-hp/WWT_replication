"""Manufacturing sub-industries from the downloaded workbooks.
"""
import re
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
REPO = CODE.parents[1]
DATA, OUT = CODE.parent / "data", CODE.parent / "out"
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO / "survey"))
sys.path.insert(0, str(CODE))
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr
from xlread import sheets
import industry_fetch as F

z = lambda x: (x - x.mean()) / x.std(ddof=1)
RNG = np.random.default_rng(20261201)
J25 = [("plastics", "m18", 548, 49.3, 31.4, [55]), ("iron and steel", "m22", 159, 48.4, 22.6, [29, 30]), ("non-ferrous metals", "m23", 191, 49.2, 37.2, [31, 32]), ("fabricated metal", "m24", 1162, 53.1, 28.2, [33, 34]),
       ("general machinery", "m25", 199, 62.8, 29.1, [35]), ("production machinery", "m26", 446, 62.3, 32.5, [36]), ("business machinery", "m27", 198, 61.6, 31.3, [37, 38]), ("electronic components", "m28", 250, 49.6, 35.2, [40, 41]),
       ("electrical machinery", "m29", 501, 55.5, 36.1, [42, 43, 44, 45]), ("ICT equipment", "m30", 21, 52.4, 47.6, [46, 47, 48]), ("transport equipment", "m31", 579, 58.0, 30.4, [49, 50, 51])]
N18 = [("textiles", "m11", 334, 241, 113, [13]), ("pulp and paper", "m14", 213, 142, 112, [15, 16]), ("printing", "m15", 369, 222, 180, [52]), ("chemicals and petroleum", "m16,17", 242 + 20, 167 + 15, 172 + 11, list(range(17, 25))), ("plastics", "m18", 496, 306, 266, [55]),
       ("rubber", "m19", 98, 59, 58, [56]), ("ceramics, stone, clay", "m21", 268, 203, 95, [25, 26, 27, 28]), ("iron and steel", "m22", 219, 161, 127, [29, 30]), ("non-ferrous metals", "m23", 173, 117, 90, [31, 32]), ("fabricated metal", "m24", 547, 362, 243, [33, 34]),
       ("general machinery", "m25", 285, 213, 123, [35]), ("production machinery", "m26", 583, 435, 269, [36]), ("business machinery", "m27", 148, 108, 77, [37, 38]), ("electronic components", "m28", 246, 147, 158, [40, 41]), ("electrical machinery", "m29", 586, 422, 336, [42, 43, 44, 45]),
       ("ICT equipment", "m30", 39, 29, 19, [46, 47, 48]), ("transport equipment", "m31", 680, 502, 340, [49, 50, 51]), ("other, with leather", "m32,20", 301 + 17, 205 + 10, 132 + 6, [57, 58, 59])]


def sizes(dl):
    rows = []
    for y in range(2012, 2026):
        p = next(dl.glob(f"et_{y}_3.*"))
        for _, g in sheets(p):
            for i, r0 in enumerate(g):
                r = [F.s(c) for c in r0]
                if "単位" in "".join(r) and next((x for x in r[1:3] if x), "") == "計":
                    lab = next((x for x in r[3:8] if x), "")
                    if lab not in ("計", "1,000人以上", "300～999人", "１,０００人以上"):
                        continue
                    k = i + 1
                    while k < len(g) and "単位" not in "".join(F.s(x) for x in g[k]):
                        code = F.code_of(g[k])
                        if code:
                            first = next((c for c in range(3, len(g[k])) if F.num(g[k][c]) is not None), None)
                            if first:
                                rows.append(dict(year=y, ind=code, size=lab, n=F.num(g[k][first])))
                        k += 1
            break
    d = pd.DataFrame(rows).drop_duplicates(["year", "ind", "size"])
    w = d.pivot_table(index=["year", "ind"], columns="size", values="n").reset_index()
    w["big300"] = 100 * (w["1,000人以上"] + w["300～999人"]) / w["計"]
    w.to_csv(DATA / "et_size.csv", index=False)
    return w


def data(rows, yrs, w, pct):
    Q = pd.DataFrame(rows, columns=["industry", "code", "firms", "rehire", "docu", "jip"])
    if not pct:
        Q["rehire"], Q["docu"] = 100 * Q.rehire / Q.firms, 100 * Q.docu / Q.firms
    dd, ss, x = pd.read_csv(DATA / "et_departures.csv"), pd.read_csv(DATA / "et_stock.csv"), pd.read_csv(DATA / "jip_sector_delta.csv").set_index("sec")
    for i, r in Q.iterrows():
        D, S = dd[(dd.ind == r.code) & dd.year.isin(yrs)], ss[(ss.ind == r.code) & ss.year.isin(yrs)]
        tot = S[S.age == "計"].employees.sum()
        assert S.year.nunique() == len(yrs) and D.year.nunique() == len(yrs), (r.industry, S.year.nunique())
        o = D[D.age.isin(F.AGES[9:])]
        Q.loc[i, "mu55"] = 100 * o.total.sum() / tot
        Q.loc[i, "mu_ret"] = 100 * (D[D.age == "計"].teinen.sum() + D[D.age.isin(F.AGES[10:])].contract.sum()) / tot
        Q.loc[i, "employer55"] = 100 * o.employer.sum() / tot
        Q.loc[i, "sep"] = 100 * D[D.age == "計"].total.sum() / tot
        Q.loc[i, "quit_u45"] = 100 * D[D.age.isin(F.AGES[1:7])].personal.sum() / tot
        Q.loc[i, "old_share"] = 100 * S[S.age.isin(F.AGES[9:])].employees.sum() / tot
        Q.loc[i, "big300"] = w[(w.ind == r.code) & w.year.isin(yrs)].big300.mean()
        wt = x.loc[r.jip, "w"]
        Q.loc[i, "jip_delta"] = float((wt * x.loc[r.jip, "delta"]).sum() / wt.sum())
    Q["ln_rel"] = 100 * np.log(Q.docu / Q.rehire)
    return Q


def perm_p(y, X, k, n=20000):
    Z = np.delete(X, k, axis=1)
    H = Z @ np.linalg.pinv(Z)
    ry, rx = y - H @ y, X[:, k] - H @ X[:, k]
    b, c = abs(rx @ ry), 0
    for _ in range(n):
        p = RNG.permutation(len(y))
        rp = rx[p] - H @ rx[p]
        c += abs(rp @ ry) / np.sqrt((rp @ rp) / (rx @ rx)) >= b - 1e-12
    return (c + 1) / (n + 1)


def regress(Q, label):
    out = []
    for y in ("docu", "ln_rel"):
        for cols in (["mu55"], ["mu55", "big300"], ["mu_ret"], ["mu_ret", "big300"], ["employer55", "big300"], ["sep"], ["quit_u45"], ["mu55", "quit_u45"], ["old_share"], ["jip_delta"], ["mu55", "big300", "jip_delta"], ["big300"]):
            for w in ("unweighted", "weighted by firms", "without industries under 50 firms"):
                s = Q if w != "without industries under 50 firms" else Q[Q.firms >= 50]
                X = sm.add_constant(s[cols].apply(z))
                r = sm.WLS(s[y], X, weights=s.firms).fit() if w == "weighted by firms" else sm.OLS(s[y], X).fit()
                hc = r.get_robustcov_results("HC3")
                for k, c in enumerate(cols, 1):
                    out.append(dict(survey=label, outcome=y, spec=" + ".join(cols), x=c, sample=w, n=len(s), b=r.params[c], p_hc3=hc.pvalues[k], p_perm=perm_p(s[y].to_numpy(), X.to_numpy(), k, 10000) if w != "weighted by firms" else np.nan))
        for c in ("mu55", "mu_ret", "big300", "quit_u45", "jip_delta"):
            r, p = spearmanr(Q[y], Q[c])
            out.append(dict(survey=label, outcome=y, spec="Spearman", x=c, sample="unweighted", n=len(Q), b=r, p_hc3=p))
    return out


def main(dl):
    w = sizes(Path(dl))
    a, b = data(J25, range(2021, 2026), w, True), data(N18, range(2014, 2019), w, False)
    a.insert(0, "survey", "JILPT 2025"), b.insert(0, "survey", "JILPT 2018")
    pd.concat([a, b]).drop(columns="jip").to_csv(OUT / "industry_mfg_data.csv", index=False)
    R = pd.DataFrame(regress(a, "JILPT 2025") + regress(b, "JILPT 2018"))
    R.to_csv(OUT / "industry_mfg.csv", index=False)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_rows", 400)
    print(pd.concat([a, b]).drop(columns=["jip", "jip_delta"]).round(2).to_string(index=False))
    print(a[["mu55", "mu_ret", "big300", "quit_u45", "employer55"]].corr().round(2).to_string())
    print(b[["mu55", "mu_ret", "big300", "quit_u45", "employer55"]].corr().round(2).to_string())
    print(R[R["sample"] != "weighted by firms"].round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
