"""Downloads the tables of the Basic Survey of Human Resources Development (not needed to replicate).
"""
import json
import re
import sys
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estat

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
DEST = RAW / "hrd"
TOUKEI, TSTAT = "00450451", "000001031190"
YEARS = range(2006, 2026)

ERA = {"平成": 1988, "令和": 2018}
ZEN = str.maketrans("０１２３４５６７８９", "0123456789")

WANTED = (
    re.compile(r"技能.?継承"),
    re.compile(r"人材育成に関する問題点"),
    re.compile(r"ＯＦＦ－ＪＴ(及び|または)計画的なＯＪＴ(の)?(を)?(実施|の実施)"),
    re.compile(r"OFF-JT及び計画的なOJT実施"),
)


def fiscal_year(label):
    t = label.translate(ZEN)
    m = re.match(r"(平成|令和)(元|\d+)年度", t)
    if not m:
        raise ValueError(label)
    n = 1 if m.group(2) == "元" else int(m.group(2))
    return ERA[m.group(1)] + n


def leaf_rows(t1, t2, t3):
    seen, out = set(), []
    for page in range(1, 20):
        url = f"{estat.ESTAT}/stat-search/files?" + urllib.parse.urlencode({
            "page": page, "toukei": TOUKEI, "tstat": TSTAT,
            "tclass1": t1, "tclass2": t2, "tclass3": t3,
            "cycle": 8, "layout": "datalist", "tclass4val": 0,
            "cycle_facet": "tclass1:tclass2:tclass3"})
        fresh = [r for r in estat.datasets(url) if r["stat_infid"] not in seen]
        if not fresh:
            break
        seen.update(r["stat_infid"] for r in fresh)
        out.extend(fresh)
    return out


def catalogue():
    base = dict(toukei=TOUKEI, tstat=TSTAT)
    years = [f for f in estat.facets(estat.files_url(**base)) if f[0] == "tclass1"]
    out = []
    for _, t1, label, _ in years:
        fy = fiscal_year(label)
        t2 = next(v for k, v, t, _ in estat.facets(estat.files_url(**base, tclass1=t1))
                  if k == "tclass2" and "統計表" in t)
        t3s = [(v, t, n) for k, v, t, n in
               estat.facets(estat.files_url(**base, tclass1=t1, tclass2=t2))
               if k == "tclass3" and "事業所調査" in t]
        assert len(t3s) == 1, f"{label}: {len(t3s)} 事業所調査 sections"
        t3, _, n = t3s[0]
        rows = leaf_rows(t1, t2, t3)
        assert len(rows) == n, f"{label}: listed {len(rows)} rows, facet says {n}"
        out += [(fy, r) for r in rows]
    return out


def main():
    rows = catalogue()
    got = sorted({fy for fy, _ in rows})
    assert got == list(YEARS), f"survey years on e-Stat changed: {got}"

    keep = [(fy, r) for fy, r in rows if any(p.search(r["title"]) for p in WANTED)]
    catalog = []
    for fy, r in sorted(keep, key=lambda x: (x[0], int(re.sub(r"\D", "", x[1]["table_no"]) or 0))):
        tno = re.sub(r"\D", "", r["table_no"].translate(ZEN)) or r["table_no"]
        path, sha, n = estat.estat_download(r["stat_infid"], DEST / str(fy),
                                            kinds=(0, 4, 1))
        final = path.with_name(f"hrd{fy}_e{int(tno):02d}{path.suffix}")
        path.replace(final)
        catalog.append({
            "dataset": "能力開発基本調査 事業所調査",
            "fiscal_year": fy,
            "table_no": tno,
            "title": r["title"],
            "stat_infid": r["stat_infid"],
            "path": final.relative_to(RAW).as_posix(),
            "bytes": n,
            "sha256": sha,
        })
        print(f"  FY{fy}  表{tno:>3}  {n:>9,} B  {r['title'][:60]}")

    per_year = {fy: sum(c["fiscal_year"] == fy for c in catalog) for fy in YEARS}
    missing = [fy for fy, k in per_year.items() if k < 3]
    assert not missing, f"fewer than three wanted tables in {missing}"
    (DEST / "_catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{len(catalog)} files -> {DEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
