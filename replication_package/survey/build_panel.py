"""Panels from the MHLW workbooks of data/raw/: data/hrd_long.csv, panel_ind.csv, panel_size.csv, bite_ind.csv.
"""
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from xlread import NEW_AGES, norm_label, num, sheets

RAW = HERE.parent / "data" / "raw"
HRD = RAW / "hrd"
BSWS = RAW / "bsws_industry"
SHURO = RAW / "shuro_retention"
OUT = HERE.parent / "data"
HRD_ONLY = "--hrd-only" in sys.argv

ZEN = str.maketrans("０１２３４５６７８９，", "0123456789,")


def norm(s):
    t = re.sub(r"[\s　]", "", str(s)).translate(ZEN)
    return t.replace(",", "").replace("､", "")


def val(x):
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    t = norm(x)
    if t in ("", "…", "X", "x", "***"):
        return None
    if t in ("-", "－", "‐", "―"):
        return 0.0
    try:
        return float(t)
    except ValueError:
        return None


IND_RULES = [
    ("mfg_cons", "consumer-goods mfg", lambda s: "消費関連" in s),
    ("mfg_mat", "materials mfg", lambda s: "素材関連" in s),
    ("mfg_mach", "machinery mfg", lambda s: "機械関連" in s),
    ("sub_whole", "wholesale", lambda s: s in ("卸売業",)),
    ("sub_retail", "retail", lambda s: s in ("小売業",)),
    ("sub_lodging", "lodging", lambda s: s in ("宿泊業",)),
    ("sub_eating", "eating", lambda s: s in ("飲食店", "飲食サービス業")),
    ("sub_bizsvc", "business services", lambda s: "事業関連" in s),
    ("sub_living", "living-related services", lambda s: s == "生活関連サービス業"),
    ("mining", "mining", lambda s: "鉱業" in s),
    ("con", "construction", lambda s: "建設業" in s),
    ("mfg", "manufacturing", lambda s: s.endswith("製造業") and len(s) <= 4),
    ("util", "utilities", lambda s: "電気" in s and "ガス" in s),
    ("ict", "information & communications", lambda s: "情報通信" in s),
    ("trans", "transport", lambda s: s.startswith("運輸業")),
    ("trade", "wholesale & retail", lambda s: "卸売" in s and "小売" in s),
    ("fin", "finance & insurance", lambda s: "金融" in s and "保険" in s),
    ("realest", "real estate", lambda s: s.startswith("不動産")),
    ("prof", "scientific & professional", lambda s: "学術研究" in s),
    ("hotel", "accommodation & food", lambda s: "宿泊" in s and "飲食" in s),
    ("living", "living-related & amusement", lambda s: s.startswith("生活関連")),
    ("edu", "education", lambda s: s.startswith("教育")),
    ("health", "medical & welfare", lambda s: s.startswith("医療")),
    ("compound", "compound services", lambda s: "複合サービス" in s),
    ("othsvc", "other services", lambda s: s.startswith("サービス業")),
]
IND_NAME = {c: n for c, n, _ in IND_RULES}

STABLE = {"con", "mfg", "util", "ict", "trade", "fin", "edu", "health"}


def ind_code(label):
    s = norm(label)
    s = re.sub(r"^[Ａ-ＺA-Z]", "", s)
    s = s.replace("（", "(").replace("）", ")")
    s = re.sub(r"[()]", "", s)
    for code, _, test in IND_RULES:
        if test(s):
            return code
    return None


def size_code(label, prefix):
    s = norm(label)
    m = re.match(r"^(\d+)～(\d+)人$", s)
    if m:
        return f"{prefix}{m.group(1)}_{m.group(2)}"
    m = re.match(r"^(\d+)人以上$", s)
    if m:
        return f"{prefix}{m.group(1)}p"
    return None


SECTIONS = {"産業分類": "ind", "事業所規模": "est", "企業規模": "firm",
            "正社員率階級": "regshare", "離職率階級": "turn"}


def header_paths(rows, ncols):
    paths = [[] for _ in range(ncols)]
    starts_above = set()
    for r in rows:
        labels = [(j, t) for j, t in enumerate(r) if j >= 1 and t]
        for k, (a, t) in enumerate(labels):
            nxt = labels[k + 1][0] if k + 1 < len(labels) else ncols
            above = min([s for s in starts_above if s > a] or [ncols])
            for j in range(a, min(nxt, above)):
                paths[j].append(t)
        starts_above |= {a for a, _ in labels}
    return paths


def read_hrd_sheet(grid):
    first = next((i for i, r in enumerate(grid)
                  if r and norm(r[0]) == "総数"), None)
    if first is None:
        return None
    unit_rows = [i for i in range(first) if any("単位" in str(c) for c in grid[i] if c)]
    top = (unit_rows[-1] + 1) if unit_rows else 0
    ncols = max(len(r) for r in grid[first:first + 40] if r)
    hdr = []
    for i in range(top, first):
        row = [norm(c) if c not in (None, "") and "単位" not in str(c) else ""
               for c in grid[i]]
        hdr.append(row + [""] * (ncols - len(row)))
    if unit_rows and top > 0:
        row = [norm(c) if c not in (None, "") and "単位" not in str(c) else ""
               for c in grid[unit_rows[-1]]]
        if any(row[1:]):
            hdr.insert(0, row + [""] * (ncols - len(row)))
    paths = header_paths(hdr, ncols)

    rows, section = [], "ind"
    for r in grid[first:]:
        if not r or r[0] in (None, ""):
            continue
        lab = norm(r[0])
        if lab.startswith("注") or lab.startswith("（注") or lab.startswith("(注"):
            break
        if lab in SECTIONS:
            section = SECTIONS[lab]
            continue
        if lab == "産業・事業所規模" or lab == "産業･事業所規模":
            continue
        if lab == "総数":
            rows.append(("total", "total", [val(c) for c in r]))
            continue
        if section == "ind" and size_code(lab, "e"):
            section = "est"
        rows.append((section, lab, [val(c) for c in r]))
    return paths, rows


def col(paths, pattern, within=None, start=1):
    rx = re.compile(pattern)
    for j in range(start, len(paths)):
        p = paths[j]
        if not p or not rx.search(p[-1]):
            continue
        if within is not None and not any(re.fullmatch(within, a) for a in p[:-1]):
            continue
        return j
    return None


def unit_of(section, label):
    if section == "total":
        return "total", "total"
    if section == "ind":
        return "ind", ind_code(label)
    if section in ("est", "firm"):
        return section, size_code(label, section[0])
    return section, norm(label)


MEASURES = [
    ("rehire", r"指導者として活用"),
    ("newgrad", r"新規(学卒者|若年者)の採用"),
    ("midcar", r"中途採用"),
    ("contract", r"(派遣|非正社員)"),
    ("outsrc", r"外注"),
    ("train_sp", r"特別な教育訓練"),
    ("docu", r"文書化"),
    ("redesign", r"不要なように"),
    ("focus", r"絞り込んで"),
]
HRDPROB = [
    ("short", r"^指導する人材が不足している$"),
    ("notime", r"^人材育成を行う時間がない$"),
    ("quit", r"^人材を育成しても辞めてしまう$"),
    ("norecruit", r"^鍛えがいのある人材が集まらない$"),
]


def parse_measures(fy, paths, rows, recs, src):
    j_c1 = 1
    head = paths[j_c1][-1] if paths[j_c1] else ""
    j_any = col(paths, r"^取り?組(み)?を行っている$")
    j_none = col(paths, r"特(段|に)何の取り?組(み)?も行っていない")
    fy06 = j_any is None and col(paths, r"^ある$") is not None
    if fy06:
        pop = "probyes"
        j_prob = col(paths, r"^ある$")
        j_unk = col(paths, r"^不明$", within=r"ある")
    elif re.search(r"問題がある", head):
        pop, j_prob = "probyes", j_c1
    elif re.search(r"問題がない|問題はない", head):
        pop, j_prob = "probno", j_c1
    elif head == "事業所計":
        pop, j_prob = "all", None
    else:
        raise ValueError(f"FY{fy} {src}: unknown population header {head!r}")
    items = {v: col(paths, p) for v, p in MEASURES}
    missing = [v for v, j in items.items() if j is None]
    assert not missing, f"FY{fy} {src}: measure columns not found {missing}"
    assert j_none is not None, f"FY{fy} {src}: no 'no measure' column"
    for section, lab, v in rows:
        dim, unit = unit_of(section, lab)
        if unit is None:
            continue
        get = (lambda j: v[j] if j is not None and j < len(v) else None)
        if fy06:
            base = get(j_prob)
            none, unk = get(j_none), get(j_unk)
            if base in (None, 0.0) or none is None:
                continue
            any_ = 100.0 - none - (unk or 0.0)
            cond = {k: (get(j) / any_ * 100 if any_ > 0 and get(j) is not None else None)
                    for k, j in items.items()}
            recs.append((fy, pop, dim, unit, "prob", base, src))
        else:
            any_ = get(j_any)
            if any_ is None:
                continue
            if pop != "all":
                base = get(j_prob)
                if base in (None, 0.0):
                    continue
                recs.append((fy, pop, dim, unit, "prob" if pop == "probyes" else "probno", base, src))
            cond = {k: get(j) for k, j in items.items()}
        recs.append((fy, pop, dim, unit, "any", any_, src))
        for k, c in cond.items():
            if c is None:
                continue
            recs.append((fy, pop, dim, unit, k + "_c", c, src))
            recs.append((fy, pop, dim, unit, k, c * any_ / 100.0, src))


def parse_problem(fy, paths, rows, recs, src):
    j_prob = col(paths, r"^(ある|問題がある|技能継承の問題がある)$")
    j_teach = col(paths, r"^教える人材がいない$")
    c1 = paths[1][-1] if paths[1] else ""
    if fy == 2018:
        sub = []
        parse_problem(0, paths, rows, sub, src)
        recs += [(fy, p, d, u, v + "_q18", x, s) for _, p, d, u, v, x, s in sub]
        return
    if c1 == "事業所計":
        if j_prob is None:
            return
        for section, lab, v in rows:
            dim, unit = unit_of(section, lab)
            if unit is None or v[j_prob] is None:
                continue
            recs.append((fy, "all", dim, unit, "prob", v[j_prob], src))
            if j_teach is not None and v[j_teach] is not None:
                recs.append((fy, "probyes", dim, unit, "noteach_c", v[j_teach], src))
                recs.append((fy, "all", dim, unit, "noteach",
                             v[j_teach] * v[j_prob] / 100.0, src))
    elif re.fullmatch(r"(技能継承の)?問題がある", c1) and j_teach is not None:
        for section, lab, v in rows:
            dim, unit = unit_of(section, lab)
            if unit is None or v[1] is None or v[j_teach] is None:
                continue
            recs.append((fy, "probyes", dim, unit, "noteach_c", v[j_teach], src))
            recs.append((fy, "all", dim, unit, "noteach", v[j_teach] * v[1] / 100.0, src))


def parse_hrdprob(fy, paths, rows, recs, src):
    j_prob = col(paths, r"^問題がある(事業所計)?$")
    items = {v: col(paths, p) for v, p in HRDPROB}
    assert j_prob is not None and None not in items.values(), \
        f"FY{fy} {src}: training-problem columns not found {items}"
    for section, lab, v in rows:
        dim, unit = unit_of(section, lab)
        if unit is None or v[j_prob] is None:
            continue
        recs.append((fy, "all", dim, unit, "hrdprob", v[j_prob], src))
        for k, j in items.items():
            if v[j] is None:
                continue
            recs.append((fy, "all", dim, unit, k + "_c", v[j], src))
            recs.append((fy, "all", dim, unit, k, v[j] * v[j_prob] / 100.0, src))


TRAIN = [
    ("train_any", r"^ＯＦＦ－ＪＴまたは計画的なＯＪＴを実施した$"),
    ("offjt", r"^ＯＦＦ－ＪＴを実施した$"),
    ("pojt", r"^計画的なＯＪＴを実施した$"),
]


def parse_training(fy, paths, rows, recs, src, have):
    for k, pat in TRAIN:
        if k in have:
            continue
        j = col(paths, pat.replace("ＯＦＦ－ＪＴ", "(ＯＦＦ－ＪＴ|OFF-JT)")
                .replace("ＯＪＴ", "(ＯＪＴ|OJT)"), within=r"正社員")
        if j is None:
            continue
        have.add(k)
        for section, lab, v in rows:
            dim, unit = unit_of(section, lab)
            if unit is None or j >= len(v) or v[j] is None:
                continue
            recs.append((fy, "all", dim, unit, k, v[j], src))


def load_hrd():
    cat = json.loads((HRD / "_catalog.json").read_text(encoding="utf-8"))
    recs = []
    train_have = {}
    for c in cat:
        fy, tno, title = c["fiscal_year"], c["table_no"], c["title"]
        path = RAW / c["path"]
        if fy == 2006 and tno in ("19", "20"):
            continue
        if re.search(r"人材育成に関する問題点", title):
            kind = "hrdprob"
        elif re.search(r"ＯＦＦ－ＪＴ|OFF-JT", title):
            if re.search(r"実施状況|実施内容", title) and not re.search(r"有無", title):
                continue
            kind = "training"
        else:
            kind = "succession"
        for name, grid in sheets(path):
            parsed = read_hrd_sheet(grid)
            if parsed is None:
                continue
            paths, rows = parsed
            src = f"FY{fy} T{tno} {name.strip()}"
            if kind == "hrdprob":
                parse_hrdprob(fy, paths, rows, recs, src)
            elif kind == "training":
                parse_training(fy, paths, rows, recs, src, train_have.setdefault(fy, set()))
            elif col(paths, r"文書化") is not None:
                parse_measures(fy, paths, rows, recs, src)
            else:
                parse_problem(fy, paths, rows, recs, src)
    return recs


BLOCKS = {"企業規模計": "all", "1000人以上": "f1000p",
          "100～999人": "f100_999", "10～99人": "f10_99"}


def read_bsws_block(grid, size_label):
    hdr_i = next((i for i, r in enumerate(grid[:24])
                  if r and any(c and norm(c).startswith("企業規模計") for c in r)), None)
    if hdr_i is None:
        return {}
    col0 = next((j for j, c in enumerate(grid[hdr_i])
                 if c and re.sub(r"[（(].*$", "", norm(c)) == size_label), None)
    if col0 is None:
        return {}
    units_i = next(i for i in range(hdr_i + 1, hdr_i + 8)
                   if len(grid[i]) > col0 and str(grid[i][col0]).strip() == "歳")
    units = [str(grid[units_i][col0 + k]).strip() for k in range(8)]
    assert units[7] == "十人", f"workers column not where expected: {units}"
    out, started = {}, False
    for r in grid[units_i + 1:]:
        if not r or len(r) <= 2 or r[2] is None:
            continue
        label = norm_label(r[2])
        if label.startswith("男女計"):
            if started:
                break
            started, age = True, "年齢計"
        else:
            age = NEW_AGES.get(label.replace("～", "~"))
            if age is None:
                if started:
                    break
                continue
        if not started:
            continue
        w = num(r[col0 + 7]) if len(r) > col0 + 7 else None
        if w is not None:
            out[age] = w
    return out


BANDS = {"u30": ["～19歳", "20～24歳", "25～29歳"], "a30_34": ["30～34歳"],
         "a35_39": ["35～39歳"], "a40_44": ["40～44歳"], "a45_49": ["45～49歳"],
         "a50_54": ["50～54歳"], "a55_59": ["55～59歳"], "a60_64": ["60～64歳"],
         "a65p": ["65～69歳", "70歳～"], "total": ["年齢計"]}


def load_bsws():
    out = {}
    for year in range(2006, 2026):
        book = sorted((BSWS / str(year)).glob("*.xls*"))
        assert len(book) == 1, f"BSWS {year}: {book}"
        for name, grid in sheets(book[0]):
            if name.startswith("(民＋公)"):
                continue
            ind = "total" if name.strip() == "産業計" else ind_code(name)
            assert ind is not None, f"BSWS {year}: unmapped sheet {name}"
            for lab, blk in BLOCKS.items():
                d = read_bsws_block(grid, lab)
                if not d:
                    continue
                rec = {}
                for band, ages in BANDS.items():
                    xs = [d.get(a) for a in ages]
                    rec[band] = 10.0 * sum(xs) if None not in xs else None
                parts = [rec[b] for b in BANDS if b != "total"]
                if None not in parts and rec["total"]:
                    gap = abs(sum(parts) - rec["total"]) / rec["total"]
                    assert gap < 0.01, f"BSWS {year} {name} {blk}: bands miss total by {gap:.3%}"
                out[(year, ind, blk)] = rec
    return out


def load_shuro():
    cat = json.loads((SHURO / "_catalog.json").read_text(encoding="utf-8"))
    out = {}
    for c in cat:
        if c["what"] != "適用対象者の範囲":
            continue
        year = c["survey_year"]
        (name, grid), = sheets(RAW / c["path"])
        hdr = {}
        for r in grid[:8]:
            for j, x in enumerate(r):
                t = norm(x) if x not in (None, "") else ""
                if t.startswith("一律定年制で定年後の制度がある企業"):
                    hdr["has"] = j
                elif t == "原則として希望者全員":
                    hdr["all"] = j
                elif t in ("基準に適合する者全員", "会社で定められた基準に適合する者全員"):
                    hdr["crit"] = j
        assert set(hdr) == {"has", "all", "crit"}, f"shuro {year}: {hdr}"
        scheme = None
        for r in grid:
            if not r:
                continue
            h = norm(r[0]) if r[0] not in (None, "") else ""
            if h.startswith("勤務延長制度"):
                scheme = "ext"
                continue
            if h.startswith("再雇用制度"):
                scheme = "rehire"
                continue
            if h.startswith("両制度"):
                scheme = "both"
                continue
            if scheme is None or len(r) <= hdr["crit"]:
                continue
            lab = norm(r[2]) if len(r) > 2 and r[2] not in (None, "") else ""
            if not lab:
                continue
            ind = "total" if lab == "調査産業計" else ind_code(lab)
            if ind is None or (scheme, ind) in {(k[1], k[2]) for k in out if k[0] == year}:
                continue
            vs = (val(r[hdr["has"]]), val(r[hdr["all"]]), val(r[hdr["crit"]]))
            if None in vs:
                continue
            out[(year, scheme, ind)] = vs
    return out


def hrd_era(fy):
    return 1 if fy <= 2007 else 2


def bsws_era(y):
    return 1 if y <= 2008 else 2


def ind_id(ind, fy):
    return ind if ind in STABLE else f"{ind}_r{11 if hrd_era(fy) == 1 else 12}"


def composition_valid(ind, fy):
    return ind in STABLE or hrd_era(fy) == bsws_era(fy)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    recs = load_hrd()
    print(f"HRD: {len(recs):,} published cells parsed")

    seen = {}
    for fy, pop, dim, unit, var, v, src in recs:
        k = (fy, pop, dim, unit, var)
        if k in seen and abs(seen[k][0] - v) > 1e-9:
            raise AssertionError(f"conflicting cells for {k}: {seen[k]} vs {(v, src)}")
        seen.setdefault(k, (v, src))
    with open(OUT / "hrd_long.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["fy", "pop", "dim", "unit", "var", "value", "source"])
        for k in sorted(seen):
            w.writerow([*k, f"{seen[k][0]:.6g}", seen[k][1]])

    anchors = {
        (2010, "all", "total", "total", "rehire_c"): 63.1,
        (2010, "all", "total", "total", "docu_c"): 21.0,
        (2010, "all", "total", "total", "midcar_c"): 29.8,
        (2024, "all", "total", "total", "rehire_c"): 49.6,
        (2024, "all", "total", "total", "docu_c"): 19.0,
        (2024, "all", "total", "total", "midcar_c"): 56.4,
        (2024, "all", "total", "total", "any"): 84.6,
        (2024, "all", "total", "total", "hrdprob"): 79.9,
        (2024, "all", "total", "total", "short_c"): 59.5,
        (2010, "all", "total", "total", "prob"): 27.4,
        (2010, "all", "total", "total", "hrdprob"): None,
        (2006, "probyes", "total", "total", "prob"): 29.6,
        (2007, "probyes", "total", "total", "rehire_c"): 80.3,
        (2016, "all", "total", "total", "prob"): 35.4,
        (2025, "all", "total", "total", "prob"): 44.2,
        (2025, "all", "total", "total", "noteach"): 44.2 * 25.8 / 100,
        (2009, "all", "total", "total", "train_any"): 73.8,
        (2024, "all", "total", "total", "train_any"): 76.9,
        (2024, "all", "total", "total", "pojt"): 61.1,
        (2010, "all", "ind", "util", "docu_c"): 35.3,
        (2010, "all", "est", "e1000p", "docu_c"): 46.9,
    }
    for k, want in anchors.items():
        got = seen.get(k, (None,))[0]
        if want is None:
            print(f"  (FY{k[0]} {k[4]} = {got})")
            continue
        assert got is not None and abs(got - want) < 0.051, f"anchor {k}: {got} vs {want}"
    print(f"  {len(anchors) - 1} published HRD anchors reproduced")
    if HRD_ONLY:
        return 0

    bsws = load_bsws()
    print(f"BSWS: {len(bsws):,} industry x year x size blocks")
    shuro = load_shuro()
    print(f"就労条件: {len(shuro):,} industry x year x scheme cells")
    assert abs(shuro[(2013, "rehire", "total")][2] - 54.6) < 0.051
    for y in range(2006, 2026):
        assert bsws[(y, "total", "all")]["total"] > 1e7, f"BSWS {y} 産業計 missing"
    print("  BSWS and 就労条件 anchors reproduced")

    hrd_vars = sorted({k[4] for k in seen})
    hrd_inds = {(k[0], k[3]) for k in seen
                if k[2] == "ind" and not k[3].startswith(("mfg_", "sub_"))}
    hrd_codes = {i for _, i in hrd_inds}
    hrd_inds |= {(fy, ind) for (fy, ind, blk) in bsws
                 if blk == "all" and ind in hrd_codes and fy != 2008}
    hrd_inds = sorted(hrd_inds)
    rows, no_comp = [], []
    for fy, ind in hrd_inds:
        row = {"year": fy, "hrd_era": hrd_era(fy), "ind": ind, "ind_id": ind_id(ind, fy),
               "ind_name": IND_NAME[ind], "stable": int(ind in STABLE)}
        b = bsws.get((fy, ind, "all"))
        if composition_valid(ind, fy):
            assert b is not None, f"no BSWS sheet for {ind} {fy}"
            for band, x in b.items():
                row["n_" + band] = x
            big = bsws.get((fy, ind, "f1000p"))
            if big and big["total"] is not None:
                row["n_big"] = big["total"]
        else:
            no_comp.append((fy, ind))
        for pop in ("all", "probyes"):
            for v in hrd_vars:
                x = seen.get((fy, pop, "ind", ind, v))
                if x is not None:
                    row[(v if pop == "all" else "py_" + v)] = x[0]
        rows.append(row)
    assert all(fy == 2008 for fy, _ in no_comp), no_comp
    print(f"  composition withheld for {len(no_comp)} cells, all FY2008 "
          f"(HRD on JSIC 12, BSWS still on JSIC 11): {[i for _, i in no_comp]}")
    write(OUT / "panel_ind.csv", rows)
    print(f"panel_ind: {len(rows)} industry-years, "
          f"{len({r['ind_id'] for r in rows})} industry identities")

    rows = []
    for dim in ("est", "firm", "total"):
        units = sorted({k[3] for k in seen if k[2] == dim})
        for u in units:
            for fy in range(2006, 2026):
                row = {"year": fy, "dim": dim, "unit": u}
                for v in hrd_vars:
                    x = seen.get((fy, "all", dim, u, v))
                    if x is not None:
                        row[v] = x[0]
                    x = seen.get((fy, "probyes", dim, u, v))
                    if x is not None:
                        row["py_" + v] = x[0]
                if len(row) > 3:
                    rows.append(row)
    for (fy, ind, blk), b in bsws.items():
        if ind != "total":
            continue
        for r in rows:
            if r["year"] == fy and ((r["dim"] == "total" and blk == "all") or
                                    (r["dim"] == "firm" and blk == BSWS_OF_FIRM.get(r["unit"]))):
                for band, x in b.items():
                    r["n_" + band] = x
    write(OUT / "panel_size.csv", rows)
    print(f"panel_size: {len(rows)} size-years")

    rows = []
    for (y, scheme, ind), (has, allapp, crit) in sorted(shuro.items()):
        iid = ("total" if ind == "total" else
               ind if ind in STABLE else f"{ind}_r{11 if bsws_era(y) == 1 else 12}")
        rows.append({"svy_year": y, "scheme": scheme, "ind": ind, "ind_id": iid,
                     "has_scheme": has, "all_applicants": allapp, "screened": crit})
    write(OUT / "bite_ind.csv", rows)
    print(f"bite_ind: {len(rows)} rows")
    return 0


BSWS_OF_FIRM = {"f30_49": "f10_99", "f50_99": "f10_99", "f100_299": "f100_999",
                "f300_999": "f100_999", "f1000p": "f1000p"}


def write(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v)
                        for k, v in r.items()})


if __name__ == "__main__":
    raise SystemExit(main())
