"""Builds evidence/data/industry_panel.csv from the downloaded workbooks.

    python evidence/code/industry_data.py DOWNLOADS
"""
import os
import re
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
REPO = CODE.parents[1]
PKG = REPO
DATA = CODE.parent / "data"
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG / "survey"))
import numpy as np
import pandas as pd
import build_panel as bp
from xlread import sheets

IND = ["con", "mfg", "util", "ict", "trans", "trade", "fin", "realest", "prof", "hotel", "living", "edu", "health", "compound", "othsvc"]
SUB = ["mfg_cons", "mfg_mat", "mfg_mach", "sub_whole", "sub_retail"]
OLD, RET = ["55～59歳", "60～64歳", "65歳以上"], ["60～64歳", "65歳以上"]
YOUNG = ["19歳以下", "20～24歳", "25～29歳", "30～34歳", "35～39歳", "40～44歳"]
JIP = dict(con=[66, 67], mfg=list(range(6, 60)), util=[60, 61, 62, 63], ict=[78, 79, 80, 81], trans=[70, 71, 72, 73, 74, 75], trade=[68, 69], fin=[82, 83], realest=[85, 88], prof=[86, 87],
           hotel=[76, 77], living=[96, 97, 98], edu=[92], health=[93, 94, 95], othsvc=[65, 89, 90, 99],
           mfg_cons=list(range(6, 14)) + [52, 53, 54, 57, 58, 59], mfg_mat=list(range(14, 35)) + [55, 56], mfg_mach=list(range(35, 52)), sub_whole=[68], sub_retail=[69])
ASSETS = [310, 321, 322, 330, 610, 630]


def items():
    recs = []
    for y in range(2006, 2026):
        for p in sorted((PKG / "data" / "raw" / "hrd" / str(y)).iterdir()):
            for name, grid in sheets(p):
                got = bp.read_hrd_sheet(grid)
                if got is None:
                    continue
                paths, rows = got
                for var, pat, prob in (("waste", r"技術革新や業務変更が頻繁", r"^問題がある(事業所計)?$"), ("obsol", r"技術革新等により技能", r"^(ある|問題がある|技能継承の問題がある)$")):
                    j = bp.col(paths, pat)
                    if j is None:
                        continue
                    jp = bp.col(paths, prob)
                    if jp is None:
                        jp = 1
                    for sec, lab, v in rows:
                        dim, unit = bp.unit_of(sec, lab)
                        if unit is None or j >= len(v) or v[j] is None:
                            continue
                        base = v[jp] if v[jp] is not None else np.nan
                        recs.append(dict(fy=y, dim=dim, unit=unit, var=var, cond=v[j], base=base, uncond=v[j] * base / 100, file=p.name))
    d = pd.DataFrame(recs).drop_duplicates(["fy", "dim", "unit", "var"])
    d.to_csv(DATA / "industry_items.csv", index=False)
    return d


def jip(folder):
    x = pd.read_excel(Path(folder) / "jip2023_2.xlsx", sheet_name="Investment and stock matrix", header=1)
    x.columns = ["sec", "asset", "year", "nI", "rI", "nK", "rK", "cc"]
    x = x.sort_values(["sec", "asset", "year"])
    x["lag"] = x.groupby(["sec", "asset"]).rK.shift(1)
    x["nlag"] = x.groupby(["sec", "asset"]).nK.shift(1)
    x["d"] = (x.lag + x.rI - x.rK) / x.lag
    x = x[(x.year >= 2012) & (x.lag > 0)]
    rows = []
    for ind, secs in JIP.items():
        z = x[x.sec.isin(secs) & x.asset.isin(ASSETS)]
        w = z.nlag / z.nlag.sum()
        ict = z[z.asset.isin([321, 322, 630])].nlag.sum() / z.nlag.sum()
        rows.append(dict(ind=ind, jip_delta=float((w * z.d).sum()), it_share=float(ict), rd_share=float(z[z.asset == 610].nlag.sum() / z.nlag.sum())))
    d = pd.DataFrame(rows)
    d.to_csv(DATA / "jip_delta.csv", index=False)
    return d, int(x.year.max())


def handoffs():
    d, s = pd.read_csv(DATA / "et_departures.csv"), pd.read_csv(DATA / "et_stock.csv")
    code = {"m50～55": "sub_whole", "m56～61": "sub_retail"}
    for t in (d, s):
        t["ind"] = t.ind.replace(code)
    stk = s[s.age == "計"].set_index(["year", "ind"]).employees
    g = lambda ages, v: d[d.age.isin(ages)].groupby(["year", "ind"])[v].sum()
    out = pd.DataFrame(dict(stock=stk))
    out["mu55"] = 100 * g(OLD, "total") / stk
    out["mu_ret"] = 100 * (g(["計"], "teinen") + g(RET, "contract")) / stk
    out["teinen"] = 100 * g(["計"], "teinen") / stk
    out["quit_u45"] = 100 * g(YOUNG, "personal") / stk
    out["sep"] = 100 * g(["計"], "total") / stk
    so = s[s.age.isin(OLD)].groupby(["year", "ind"]).employees.sum()
    out["old_share"] = 100 * so / stk
    return out.reset_index().rename(columns={"year": "fy"})


def main(folder):
    it = items()
    j, last = jip(folder)
    h = handoffs()
    L = pd.read_csv(PKG / "data" / "hrd_long.csv")
    L = L[(L["pop"] == "all") & (L.dim == "ind") & L["var"].isin(["docu", "docu_c", "rehire", "rehire_c", "any"])]
    Y = L.pivot_table(index=["fy", "unit"], columns="var", values="value").reset_index().rename(columns={"unit": "ind"})
    w = it[it.dim == "ind"].pivot_table(index=["fy", "unit"], columns="var", values="uncond").reset_index().rename(columns={"unit": "ind", "waste": "waste", "obsol": "obsol_u"})
    wc = it[(it.dim == "ind") & (it["var"] == "obsol")].groupby("unit").cond.mean().rename("obsol_c").reset_index().rename(columns={"unit": "ind"})
    P = pd.read_csv(PKG / "data" / "panel_ind.csv")
    P["big"] = 100 * P.n_big / P.n_total
    P = P.rename(columns={"year": "fy"})[["fy", "ind", "big", "n_total"]]
    d = Y.merge(h, on=["fy", "ind"], how="inner").merge(w, on=["fy", "ind"], how="left").merge(wc, on="ind", how="left").merge(j, on="ind", how="left").merge(P, on=["fy", "ind"], how="left")
    d = d[d.fy.between(2012, 2025) & d.ind.isin(IND + SUB)].sort_values(["ind", "fy"])
    d["ln_rel"] = np.log(d.docu / d.rehire)
    d.to_csv(DATA / "industry_panel.csv", index=False)
    print("JIP last year", last, "| panel", d.shape, "| industries", d.ind.nunique(), "| missing:", d[["docu", "rehire", "mu55", "waste", "jip_delta", "big"]].isna().groupby(d.ind).sum().sum().to_dict())
    print(d[d.ind.isin(IND)].groupby("ind").size().to_dict())
    m = d[(d.ind == "mfg") & (d.fy == 2025)].iloc[0]
    dd = pd.read_csv(DATA / "et_departures.csv")
    ss = pd.read_csv(DATA / "et_stock.csv")
    a = dd[(dd.ind == "mfg") & (dd.age == "60～64歳") & (dd.year == 2025)].total.iloc[0] / ss[(ss.ind == "mfg") & (ss.age == "60～64歳") & (ss.year == 2025)].employees.iloc[0]
    print("check against the package: manufacturing 60-64 departures per worker", round(a, 6), "(package 0.185033); mfg 2025 stock", m.stock)


if __name__ == "__main__":
    main(sys.argv[1])
