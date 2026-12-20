"""Downloads the tables of the General Survey on Working Conditions (not needed to replicate).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estat

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
DEST = RAW / "shuro_retention"

TABLES = [
    (2006, "34", "000001211514", "定年制の有無"),
    (2006, "35", "000001211515", "定年年齢階級"),
    (2006, "36", "000001211516", "勤務延長・再雇用制度の有無"),
    (2006, "38", "000001211518", "適用対象者の範囲"),
    (2007, "41", "000001211169", "適用対象者の範囲"),
    (2008, "24", "000002042611", "適用対象者の範囲"),
    (2009, "24", "000008315403", "適用対象者の範囲"),
    (2010, "24", "000008549761", "適用対象者の範囲"),
    (2011, "25", "000012674026", "適用対象者の範囲"),
    (2012, "25", "000018609723", "勤務延長・再雇用制度の有無"),
    (2012, "29", "000018609727", "適用対象者の範囲"),
    (2013, "24", "000023628283", "定年年齢階級"),
    (2013, "25", "000023628284", "勤務延長・再雇用制度の有無"),
    (2013, "29", "000023628288", "適用対象者の範囲"),
    (2014, "22", "000028691911", "勤務延長・再雇用制度の有無"),
]


def main():
    catalog = []
    for year, tno, infid, what in TABLES:
        path, sha, n = estat.estat_download(infid, DEST / str(year), kinds=(0, 4, 1))
        final = path.with_name(f"shuro{year}_t{tno}{path.suffix}")
        path.replace(final)
        catalog.append({
            "dataset": "就労条件総合調査",
            "survey_year": year,
            "table_no": tno,
            "what": what,
            "stat_infid": infid,
            "path": final.relative_to(RAW).as_posix(),
            "bytes": n,
            "sha256": sha,
        })
        print(f"  {year}  表{tno:>3}  {n:>9,} B  {what}")
    (DEST / "_catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{len(catalog)} files -> {DEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
