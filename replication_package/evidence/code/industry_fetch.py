"""Downloads the workbooks of the Survey on Employment Trends.

    python evidence/code/industry_fetch.py DOWNLOADS
"""
import json
import re
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
REPO = CODE.parents[1]
DATA = CODE.parent / "data"
sys.path.insert(0, str(REPO / "survey"))
sys.dont_write_bytecode = True
import estat
from xlread import sheets
import pandas as pd

DL = Path(sys.argv[1])
MAJOR = {"Ｃ": "mining", "Ｄ": "con", "Ｅ": "mfg", "Ｆ": "util", "Ｇ": "ict", "Ｈ": "trans", "Ｉ": "trade", "Ｊ": "fin", "Ｋ": "realest", "Ｌ": "prof", "Ｍ": "hotel", "Ｎ": "living",
         "Ｏ": "edu", "Ｐ": "health", "Ｑ": "compound", "Ｒ": "othsvc", "ＧＴ": "total", "ＥＣ": "mfg_cons", "ＥＭ": "mfg_mat", "ＥＮ": "mfg_mach"}
AGES = ["計", "19歳以下", "20～24歳", "25～29歳", "30～34歳", "35～39歳", "40～44歳", "45～49歳", "50～54歳", "55～59歳", "60～64歳", "65歳以上"]
Z = str.maketrans("０１２３４５６７８９，．", "0123456789,.")


def s(c):
    return re.sub(r"\s", "", str(c)) if c not in (None, "") else ""


def num(c):
    t = s(c).translate(Z).replace(",", "")
    if t in ("-", "－", "―", "‐", "0"):
        return 0.0
    try:
        return float(t)
    except ValueError:
        return None


def code_of(row):
    a, b, c = s(row[1]), s(row[2]), s(row[3])
    if a in MAJOR:
        return MAJOR[a]
    t = (b or "").translate(Z).replace(".0", "")
    if re.fullmatch(r"\d{2}([,～]\d{2})*", t):
        return "m" + t
    return None


def departures(path):
    out, done = {}, set()
    for _, rows in sheets(path):
        i = 0
        while i < len(rows):
            r = [s(c) for c in rows[i]]
            age = next((a for a in AGES if a in r[2:9]), None)
            form = next((x for x in r[1:3] if x), "")
            if age and "単位" in "".join(r) and form == "計" and age not in done:
                j = i
                while code_of(rows[j]) is None or s(rows[j][1]) != "ＧＴ":
                    j += 1
                head = rows[i:j]
                cols = {}
                for c in range(3, len(rows[j])):
                    h = "".join(s(x[c]) for x in head[2:] if c < len(x))
                    cols[c] = h
                first = next(c for c in range(3, len(rows[j])) if num(rows[j][c]) is not None)
                key = [(c, cols[c]) for c in range(first, first + 14)]
                assert "満了" in key[1][1] and "定年" in key[6][1] and "個人的理由" in key[8][1], (path.name, key)
                k = j
                while k < len(rows):
                    code = code_of(rows[k])
                    if "単位" in "".join(s(x) for x in rows[k]):
                        break
                    if code:
                        v = [num(rows[k][c]) or 0.0 for c, _ in key]
                        out.setdefault((code, age), dict(total=v[0], contract=v[1], employer=v[2], teinen=v[6], fault=v[7], personal=v[8], death=v[13], name=s(rows[k][2]) or s(rows[k][3])))
                    k += 1
                done.add(age)
                i = k
                continue
            i += 1
        if len(done) == len(AGES):
            break
    assert len(done) == len(AGES), (path.name, sorted(done))
    return out


def stock(path):
    for _, rows in sheets(path):
        for i, r0 in enumerate(rows):
            r = [s(c) for c in r0]
            if "単位" in "".join(r) and next((x for x in r[1:3] if x), "") == "計":
                j = i
                while code_of(rows[j]) is None:
                    j += 1
                first = next(c for c in range(3, len(rows[j])) if num(rows[j][c]) is not None)
                out, k = {}, j
                while k < len(rows) and "単位" not in "".join(s(x) for x in rows[k]):
                    code = code_of(rows[k])
                    if code:
                        for a, c in zip(AGES, range(first, first + 12)):
                            out.setdefault((code, a), num(rows[k][c]) or 0.0)
                    k += 1
                tot = out[("total", "計")]
                assert abs(tot - sum(out[("total", a)] for a in AGES[1:])) < 1.0, (path.name, tot)
                return out
    raise LookupError(path.name)


def main():
    L = json.load(open(DATA / "mhlw" / "_et_listing.json", encoding="utf-8"))
    dep, stk, cat = [], [], []
    for y in range(2012, 2026):
        rows = L[str(y)]
        ids = {"34-1": next(x["stat_infid"] for x in rows if x["table_no"] == "34-1"), "3": next(x["stat_infid"] for x in rows if x["table_no"] == "3" and "年齢階級" in x["title"])}
        for t, sid in ids.items():
            hit = list(DL.glob(f"et_{y}_{t}.*"))
            if hit:
                p = hit[0]
            else:
                q, sha, n = estat.estat_download(sid, DL / "tmp", kinds=(4, 0, 1))
                p = DL / f"et_{y}_{t}{q.suffix}"
                q.replace(p)
            import hashlib
            body = p.read_bytes()
            cat.append(dict(dataset="雇用動向調査 年計 結果表", year=y, table=t, stat_infid=sid, file=p.name, bytes=len(body), sha256=hashlib.sha256(body).hexdigest()))
            if t == "34-1":
                d = departures(p)
                dep += [dict(year=y, ind=k[0], age=k[1], **v) for k, v in d.items()]
            else:
                st = stock(p)
                stk += [dict(year=y, ind=k[0], age=k[1], employees=v) for k, v in st.items()]
        print(y, "departures", d[("total", "計")]["total"], "teinen", d[("total", "計")]["teinen"], "sum of ages", round(sum(d[("total", a)]["total"] for a in AGES[1:]), 1), "stock", st[("total", "計")], flush=True)
    pd.DataFrame(dep).to_csv(DATA / "et_departures.csv", index=False)
    pd.DataFrame(stk).to_csv(DATA / "et_stock.csv", index=False)
    json.dump(cat, open(DATA / "et_catalog.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
