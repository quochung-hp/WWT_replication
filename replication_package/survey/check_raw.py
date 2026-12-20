"""Checks every raw file against data/raw/MANIFEST.md (SHA-256) and against the SHA-256 recorded at download in its folder's
_catalog.json (through data/metadata_cleaning.csv where its document properties were removed).

    python survey/check_raw.py [--write]
"""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
MANIFEST = RAW / "MANIFEST.md"
CLEANED = RAW.parent / "metadata_cleaning.csv"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SOURCES = {
    "hrd": ("能力開発基本調査 事業所調査, FY2006-FY2025 (MHLW)",
            "https://www.e-stat.go.jp/stat-search/files?toukei=00450451&tstat=000001031190",
            "Fetched by `fetch_hrd.py`: skill succession, training problems, "
            "OFF-JT / planned-OJT incidence, by industry and size."),
    "shuro_retention": ("就労条件総合調査, January 2006-2014 (MHLW)",
                        "https://www.e-stat.go.jp/stat-search/files?toukei=00450099&tstat=000001014004",
                        "Fetched by `fetch_shuro_retention.py`: who may stay past "
                        "the mandatory retirement age, by industry."),
    "bsws_industry": ("賃金構造基本統計調査 第1表, 2006-2025 (MHLW)",
                      "https://www.e-stat.go.jp/stat-search/files?toukei=00450091&tstat=000001011429",
                      "Downloaded from e-Stat (stat_infid in _catalog.json). "
                      "Check 2 ties each file to the hash recorded at download, through "
                      "data/metadata_cleaning.csv where its document properties were removed."),
    "ipss2023": ("日本の将来推計人口（令和5年推計） 表1-9A and 表1-8(J), 出生中位(死亡中位), 2020-2070 (IPSS)",
                 "https://www.ipss.go.jp/pp-zenkoku/j/zenkoku2023/pp_zenkoku2023.asp",
                 "Downloaded by hand (URLs in _catalog.json). 1-9A: population by "
                 "five-year age group. 1-8(J): "
                 "projected Japanese-national births, the projected entrant cohorts."),
    "ipss_births": ("人口統計資料集2026 表4-1, 性別出生数 1873-2024 (IPSS)",
                    "https://www.ipss.go.jp/syoushika/tohkei/Popular/Popular2026.asp?chap=4",
                    "Downloaded by hand (URL in _catalog.json): realized "
                    "Japanese-national births, persons: the realized entrant cohorts."),
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def files():
    return sorted(p for p in RAW.rglob("*")
                  if p.is_file() and p.name not in ("_catalog.json", "MANIFEST.md"))


def write():
    out = ["# data/raw: manifest", "", "Every raw file the package reads, with its SHA-256. Verify with "
           "`python survey/check_raw.py`; rewrite with `python survey/check_raw.py --write`.", "",
           "The files are as downloaded, except that the document properties naming agency staff, their folders and printers "
           "were removed (`tools/clean_metadata.py`; `data/metadata_cleaning.csv` lists those files with their SHA-256 as "
           "downloaded and as shipped). Derived files are written to `data/`.", ""]
    for sub, (title, url, note) in SOURCES.items():
        fs = [p for p in files() if p.relative_to(RAW).parts[0] == sub]
        mb = sum(p.stat().st_size for p in fs) / 1e6
        out += [f"## `{sub}/`", "", title + "  ", f"Source: {url}  ",
                f"{len(fs)} files, {mb:.1f} MB", "", f"> {note}", "",
                "| File | Bytes | SHA-256 |", "|---|---:|---|"]
        for p in fs:
            out.append(f"| `{p.relative_to(RAW).as_posix()}` | "
                       f"{p.stat().st_size:,} | `{sha(p)}` |")
        out.append("")
    MANIFEST.write_text("\n".join(out), encoding="utf-8")
    print(f"MANIFEST.md written: {len(files())} files")


def verify():
    bad = 0
    listed = {}
    text = MANIFEST.read_text(encoding="utf-8")
    present = [sub for sub in SOURCES if f"## `{sub}/`" in text]
    for line in text.splitlines():
        m = re.match(r"\| `([^`]+)` \| [\d,]+ \| `([0-9a-f]{64})` \|", line)
        if m:
            listed[m.group(1)] = m.group(2)
    on_disk = {p.relative_to(RAW).as_posix(): p for p in files()}
    for rel, h in listed.items():
        if rel not in on_disk:
            print(f"  MISSING     {rel}")
            bad += 1
        elif sha(on_disk[rel]) != h:
            print(f"  MISMATCH    {rel}")
            bad += 1
    for rel in sorted(set(on_disk) - set(listed)):
        print(f"  UNLISTED    {rel}")
        bad += 1
    print(f"manifest: {len(listed)} listed, {len(on_disk)} on disk, {bad} problems")

    cleaned = {}
    if CLEANED.exists():
        with open(CLEANED, encoding="utf-8", newline="") as fh:
            cleaned = {r["file"]: r for r in csv.DictReader(fh)}
    ncat = nclean = 0
    for sub in present:
        for c in json.loads((RAW / sub / "_catalog.json").read_text(encoding="utf-8")):
            ncat += 1
            p = RAW / c["path"]
            h = sha(p) if p.exists() else None
            r = cleaned.get(f"data/raw/{c['path']}")
            if r and (r["sha256_as_downloaded"], r["sha256_as_shipped"]) == (c["sha256"], h):
                nclean += 1
            elif h != c["sha256"]:
                print(f"  DOWNLOAD HASH MOVED  {c['path']}")
                bad += 1
    print(f"catalogues: {ncat} files checked against their download hashes, {nclean} of them through "
          "data/metadata_cleaning.csv")
    return 1 if bad else 0


if __name__ == "__main__":
    if "--write" in sys.argv:
        write()
    raise SystemExit(verify())
