"""The industry test from the Survey on Employment Trends (needs the downloaded workbooks).
"""
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
REPO = CODE.parents[1]
PKG, DATA, OUT = REPO, CODE.parent / "data", CODE.parent / "out"
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG / "survey"))
sys.path.insert(0, str(CODE))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import estat
from xlread import sheets

AGES = ["計", "19歳以下", "20～24歳", "25～29歳", "30～34歳", "35～39歳", "40～44歳", "45～49歳", "50～54歳", "55～59歳", "60～64歳", "65歳以上"]
MAJOR = {"Ｃ": "mining", "Ｄ": "con", "Ｅ": "mfg", "Ｆ": "util", "Ｇ": "ict", "Ｈ": "trans", "Ｉ": "trade", "Ｊ": "fin", "Ｋ": "realest", "Ｌ": "prof", "Ｍ": "hotel", "Ｎ": "living",
         "Ｏ": "edu", "Ｐ": "health", "Ｑ": "compound", "Ｒ": "othsvc", "ＧＴ": "total"}
IND = ["con", "mfg", "util", "ict", "trans", "trade", "fin", "realest", "prof", "hotel", "living", "edu", "health", "compound", "othsvc"]
NDRAW, SEED = 2000, 20260916


def num(c):
    t = str(c).strip().replace(",", "")
    if t in ("-", "－", "―", ""):
        return 0.0
    return float(t)


def early(dl):
    L = json.load(open(DATA / "mhlw" / "_et_listing.json", encoding="utf-8"))
    out, cat = [], []
    for y in (2009, 2010, 2011):
        for t in ("27", "3"):
            sid = next(x["stat_infid"] for x in L[str(y)] if x["table_no"] == t)
            hit = list(dl.glob(f"et_{y}_{t}.*"))
            if hit:
                p = hit[0]
            else:
                q, sha, n = estat.estat_download(sid, dl / "tmp", kinds=(4, 0, 1))
                p = dl / f"et_{y}_{t}{q.suffix}"
                q.replace(p)
            import hashlib
            b = p.read_bytes()
            cat.append(dict(dataset="雇用動向調査", year=y, table=t, stat_infid=sid, file=p.name, bytes=len(b), sha256=hashlib.sha256(b).hexdigest()))
            rows = sheets(p)[0][1]
            got = {}
            for r in rows:
                key = str(r[0]).strip()[:2].strip() if str(r[0]).strip() else ""
                key = "ＧＴ" if key.startswith("ＧＴ") else key[:1]
                if key in MAJOR and MAJOR[key] not in got:
                    first = next((c for c in range(2, len(r)) if str(r[c]).replace(",", "").replace(".", "").strip().isdigit()), None)
                    if first is None:
                        continue
                    v = [num(r[c]) for c in range(first, first + 12)]
                    assert abs(v[0] - sum(v[1:])) < 1.0, (y, t, key, v)
                    got[MAJOR[key]] = v
            assert set(IND) <= set(got), (y, t, sorted(set(IND) - set(got)))
            for ind, v in got.items():
                out += [dict(year=y, table=t, ind=ind, age=a, value=x) for a, x in zip(AGES, v)]
            print(y, t, "total", got["total"][0])
    json.dump(cat, open(DATA / "et_catalog_early.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    d = pd.DataFrame(out)
    d.to_csv(DATA / "et_early.csv", index=False)
    return d


def panel(dl):
    e = early(dl) if not (DATA / "et_early.csv").exists() else pd.read_csv(DATA / "et_early.csv", dtype={"table": str})
    D = pd.concat([pd.read_csv(DATA / "et_departures.csv")[["year", "ind", "age", "total"]], e[e.table == "27"].rename(columns={"value": "total"})[["year", "ind", "age", "total"]]])
    S = pd.concat([pd.read_csv(DATA / "et_stock.csv")[["year", "ind", "age", "employees"]], e[e.table == "3"].rename(columns={"value": "employees"})[["year", "ind", "age", "employees"]]])
    m = D.merge(S, on=["year", "ind", "age"], how="outer")
    m = m[m.ind.isin(IND)]
    old, old60, prime, mentor = AGES[9:], AGES[10:], AGES[3:7], AGES[7:11]
    rows = []
    for (y, i), g in m.groupby(["year", "ind"]):
        g = g.set_index("age")
        n = g.employees["計"]
        rows.append(dict(fy=y, ind=i, employees=n, ret_dep=100 * g.total[old].sum() / n, ret60=100 * g.total[old60].sum() / n, prime_dep=100 * g.total[prime].sum() / g.employees[prime].sum(),
                         pressure=100 * (g.total["計"] / n) / (g.employees[mentor].sum() / n)))
    X = pd.DataFrame(rows)
    P = pd.read_csv(PKG / "data" / "panel_ind.csv")
    P = P[(P.hrd_era == 2) & (P.year >= 2009)].rename(columns={"year": "fy"})
    P["headcount"] = P[["n_a40_44", "n_a45_49", "n_a50_54", "n_a55_59"]].sum(axis=1) / P.n_u30
    P["doc"], P["doc_rel"] = P.docu, P.docu / P.rehire
    d = P[["fy", "ind", "doc", "doc_rel", "short", "headcount", "docu_c", "any", "rehire"]].merge(X, on=["fy", "ind"], how="outer")
    d = d[d.ind.isin(IND) & d.fy.between(2009, 2025)].sort_values(["ind", "fy"])
    d["ret_dep_source"] = np.where(d.fy <= 2011, "ET Table 27 / Table 3", "ET Table 34-1 / Table 3")
    d["doc_source"] = "HRD survey (panel_ind.csv)"
    d["headcount_source"] = "BSWS (panel_ind.csv)"
    d.to_csv(OUT / "industry_panel.csv", index=False)
    return d


def design(s, cols, ind_fe, year_fe):
    parts = [s[cols].to_numpy(float)]
    if ind_fe:
        parts.append(pd.get_dummies(s.ind, drop_first=True).to_numpy(float))
    if year_fe:
        parts.append(pd.get_dummies(s.fy, drop_first=True).to_numpy(float))
    parts.append(np.ones((len(s), 1)))
    return np.hstack(parts)


def run(d, y, xs, draws, label, year_fe=True, spec="main"):
    s = d.dropna(subset=[y, *xs]).copy()
    sd = {x: s[x].std(ddof=1) for x in xs}
    mean = {x: s[x].mean() for x in xs}
    for x in xs:
        s[x] = (s[x] - mean[x]) / sd[x]
    X = design(s, xs, True, year_fe)
    yv = s[y].to_numpy(float)
    b = np.linalg.lstsq(X, yv, rcond=None)[0][:len(xs)]
    look = s.set_index(["ind", "fy"])[xs]
    key = list(zip(s.ind, s.fy))
    ex, used = np.zeros(len(xs)), 0
    Xp = X.copy()
    for dr in draws:
        idx = [(dr[i], t) for i, t in key]
        v = look.reindex(idx).to_numpy(float)
        ok = ~np.isnan(v).any(axis=1)
        if not ok.all():
            bp = np.linalg.lstsq(np.hstack([v[ok], Xp[ok][:, len(xs):]]), yv[ok], rcond=None)[0][:len(xs)]
        else:
            Xp[:, :len(xs)] = v
            bp = np.linalg.lstsq(Xp, yv, rcond=None)[0][:len(xs)]
        ex += np.abs(bp) >= np.abs(b) - 1e-12
        used += 1
    return [dict(spec=spec, equation=label, outcome=y, regressor=x, coef=b[k], p_perm=ex[k] / used, n=len(s), industries=s.ind.nunique(), years=s.fy.nunique(), year_fe=year_fe, sd=sd[x], y_mean=float(yv.mean()))
            for k, x in enumerate(xs)]


def main(dl):
    d = panel(Path(dl))
    rng = np.random.default_rng(SEED)
    ids = sorted(IND)
    draws = []
    for _ in range(NDRAW):
        p = rng.permutation(len(ids))
        draws.append({ids[i]: ids[p[i]] for i in range(len(ids))})
    lost = {c: int(d[c].isna().sum()) for c in ("doc", "doc_rel", "short", "ret_dep", "prime_dep", "pressure", "headcount")}
    EQ = [("(1)", "doc", ["ret_dep", "prime_dep"]), ("(2)", "doc_rel", ["ret_dep", "prime_dep"]), ("(3)", "short", ["pressure"]), ("(4)", "short", ["pressure", "headcount"])]
    R = []
    for lab, y, xs in EQ:
        R += run(d, y, xs, draws, lab)
        lag = d.copy()
        lag[xs] = lag.groupby("ind")[xs].shift(1)
        R += run(lag, y, xs, draws, lab, spec="regressors lagged one year")
        R += run(d, y, xs, draws, lab, year_fe=False, spec="year effects dropped")
        R += run(d[d.fy != 2018], y, xs, draws, lab, spec="FY2018 dropped")
        if "ret_dep" in xs:
            e = d.copy()
            e["ret_dep"] = e.ret60
            R += run(e, y, xs, draws, lab, spec="ret_dep at 60 and over")
    m = d.groupby("ind")[["doc", "doc_rel", "short", "ret_dep", "ret60", "prime_dep", "pressure", "headcount"]].mean()
    for y, x in (("doc", "ret_dep"), ("doc_rel", "ret_dep"), ("doc", "prime_dep"), ("doc_rel", "prime_dep"), ("short", "pressure"), ("short", "headcount")):
        r, p = spearmanr(m[y], m[x])
        R.append(dict(spec="rank correlation of FY2009-2025 averages", equation="Spearman", outcome=y, regressor=x, coef=r, p_perm=p, n=len(m), industries=15))
    T = pd.DataFrame(R)
    T.to_csv(OUT / "industry_test_results.csv", index=False)
    m.round(3).to_csv(OUT / "industry_test_means.csv")
    pd.set_option("display.width", 220)
    print("industry-years", len(d), "missing cells", lost)
    print(T.drop(columns=["industries", "years", "y_mean"]).round(4).to_string(index=False))
    print(m.round(2).to_string())
    P = pd.read_csv(PKG / "data" / "panel_ind.csv")
    P = P[(P.hrd_era == 2) & (P.year >= 2009)].rename(columns={"year": "fy"})
    P["gap"] = (P.n_a55_59 - P.n_a35_39) / P.n_u30
    f3 = run(d.merge(P[["fy", "ind", "gap"]], on=["fy", "ind"]), "short", ["headcount", "gap"], draws, "Fact 3")
    print("check, Fact 3:", [(x["regressor"], round(x["coef"], 2), x["p_perm"]) for x in f3], "(paper: -3.2, p = 0.004; -1.18, p = 0.095)")


if __name__ == "__main__":
    main(sys.argv[1])
