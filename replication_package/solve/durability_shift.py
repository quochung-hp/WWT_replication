"""The welfare values of the durability reading against the accuracy of their solves. Each solve that CLARABEL
reports with reduced accuracy (results/benchmark/out/documentation_welfare_solver_log.csv, written by
solve/extensions.py documentation) is shifted by the gap between its primal and dual objectives, in the
direction that moves a printed value most, and the printed values are aggregated again with
solve/extensions_post.py. Writes results/benchmark/out/durability_shift.json (the number of solves, the
number of reduced accuracy, the largest change of a printed value) and durability_shift.csv.

    python solve/durability_shift.py [--workers N]
"""
import batch_env
import argparse
import concurrent.futures as cf
import copy
import csv
import json
import pickle

import numpy as np
import pandas as pd

import extensions_post
import extensions as V
from batch_env import OUTD

LOG = OUTD / "documentation_welfare_solver_log.csv"
NODES = OUTD / "documentation_nodes.pkl"
FILES = {0.5: OUTD / "documentation_fit.csv", 0.25: OUTD / "documentation_fast.csv"}
OUT_JSON, OUT_CSV = OUTD / "durability_shift.json", OUTD / "durability_shift.csv"
SEL = dict(variants=("upkeep",), sources=("manufacturing",), sigmas=(0.5,))
PRINTED = [("NDurMktVal", 0.5, "G_market", 2), ("NDurMktValFast", 0.25, "G_market", 2), ("NDurPlanVal", 0.5, "G_planner", 2),
           ("NRShareFit", 0.5, "removed_subsidy", 0), ("NRShareFitMkt", 0.5, "removed_market", 0)]
COLS = sorted({(k, c) for _, k, c, _ in PRINTED})
CELLS = [(s, sd) for s in (0.1, 0.2, 0.3) for sd in (0.5, 0.7, 1.0)]
REDUCED = "optimal_inaccurate"


def fx(x, d):
    s = f"{float(x):.{d}f}"
    return s[1:] if s.startswith("-") and float(s) == 0 else s


def feeds(nodes):
    F = {}
    for (variant, k, Pi), nd in sorted(nodes.items(), key=lambda q: (q[0][0], q[0][1], q[0][2])):
        if variant != "upkeep":
            continue
        key, pre = (variant, k, Pi), f"welfare|Pi={float(Pi)!r}"
        tag = f"{pre}|upkeep|k={float(k)!r}"
        F.setdefault(f"{pre}|no records", []).extend([(key, "D", None, -1)] + [(key, "G", x, -1) for x in nd["G"]]
                                                     + [(key, "M", x, -1) for x in nd["M"][0.5]])
        F.setdefault(f"{pre}|no records 20h", []).append((key, "D", None, +1))
        for x in nd["G"]:
            F.setdefault(f"{tag}|planner|x={float(x)!r}", []).append((key, "G", x, +1))
        for x in nd["M"][0.5]:
            F.setdefault(f"{tag}|market|sigma=0.5|x={float(x)!r}", []).append((key, "M", x, +1))
    return F


def shifted(nodes, feed, deltas):
    o = dict(nodes)
    done = set()
    for lab, dv in deltas.items():
        for key, field, x, sign in feed[lab]:
            if key not in done:
                o[key] = copy.deepcopy(nodes[key])
                done.add(key)
            if field == "D":
                o[key]["D"] += sign * dv
            elif field == "G":
                o[key]["G"][x] += sign * dv
            else:
                o[key]["M"][0.5][x] += sign * dv
    return o


def cells(o):
    d = pd.DataFrame(extensions_post.t5_rows(o, **SEL))
    out = {}
    for k, col in COLS:
        x = d[(d.k == k) & np.isclose(d.sigma, 0.5)].set_index(["s", "sd_log_half_life"])
        out[(k, col)] = [float(x.loc[c, col]) for c in CELLS]
    return out


_W = {}


def _init(nodes, feed):
    _W.update(nodes=nodes, feed=feed, base=cells(nodes))


def _effects(batch):
    out = []
    for lab, gap in batch:
        c = cells(shifted(_W["nodes"], _W["feed"], {lab: gap}))
        out.append((lab, {kc: [a - b for a, b in zip(c[kc], _W["base"][kc])] for kc in COLS}))
    return out


def log_reproduces(nodes, val):
    worst = 0.0
    for (variant, k, Pi), nd in nodes.items():
        pre = f"welfare|Pi={float(Pi)!r}"
        tag = f"{pre}|{variant}|k={float(k)!r}"
        b0 = val[f"{pre}|no records"]

        def base(half):
            return b0 if variant == "upkeep" or np.isinf(half) else val[f"{pre}|common|no records|half={float(half)!r}"]
        d = [abs((val[f"{pre}|no records 20h"] - b0) - nd["D"])]
        d += [abs((val[f"{tag}|planner|x={float(x)!r}"] - base(nd["be_planner"] * x)) - g) for x, g in nd["G"].items()]
        for s, col in ((0.5, "be_05"), (0.25, "be_025")):
            d += [abs((val[f"{tag}|market|sigma={float(s)!r}|x={float(x)!r}"] - base(nd[col] * x)) - m) for x, m in nd["M"][s].items()]
        worst = max(worst, max(d))
    return worst


def main(workers):
    L = pd.read_csv(LOG, dtype=str, keep_default_na=False)
    assert L.problem.is_unique, "a problem logged twice"
    val = dict(zip(L.problem, L.objective.astype(float)))
    gap = dict(zip(L.problem, L.upper_bound.astype(float) - L.lower_bound.astype(float)))
    status = dict(zip(L.problem, L.status))
    nodes = pickle.load(open(NODES, "rb"))
    feed = feeds(nodes)
    missing = sorted(set(feed) - set(val))
    assert not missing, f"{len(missing)} solves of the printed values are not in the log, for instance {missing[:3]}"
    reproduce = log_reproduces(nodes, val)
    base = cells(nodes)
    for k, col in COLS:
        f = pd.read_csv(FILES[k], float_precision="round_trip")
        f = f[(f.variant == "upkeep") & (f.S0_source == "manufacturing") & np.isclose(f.sigma, 0.5)].set_index(["s", "sd_log_half_life"])
        assert [float(f.loc[c, col]) for c in CELLS] == base[(k, col)], f"{FILES[k].name} {col}: not the aggregation of the saved nodes"
    shift = sorted(lab for lab in feed if status[lab] == REDUCED)
    batches = [[(lab, gap[lab]) for lab in shift[i::max(1, 4 * workers)]] for i in range(max(1, 4 * workers))]
    eff = {}
    with cf.ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(nodes, feed)) as ex:
        for res in ex.map(_effects, [b for b in batches if b]):
            eff.update(res)
    bound = {kc: [sum(abs(eff[lab][kc][j]) for lab in shift) for j in range(len(CELLS))] for kc in COLS}
    rows, values, largest, unchanged = [], {}, 0.0, True
    for stem, k, col, dec in PRINTED:
        v, B = base[(k, col)], bound[(k, col)]
        for agg_name, agg, pick in (("Lo", min, np.argmin), ("Hi", max, np.argmax)):
            P = agg(v)
            per = {}
            for dirn, word in ((-1, "lower"), (+1, "higher")):
                moves_extreme = (agg is max) == (dirn > 0)
                j = int(pick([a + dirn * b for a, b in zip(v, B)])) if moves_extreme else int(pick(v))
                deltas = {lab: dirn * (1.0 if eff[lab][(k, col)][j] >= 0 else -1.0) * gap[lab] for lab in shift}
                Pn = agg(cells(shifted(nodes, feed, deltas))[(k, col)])
                fo = max(B)
                same = fx(Pn, dec) == fx(P, dec) and fx(P - fo, dec) == fx(P, dec) and fx(P + fo, dec) == fx(P, dec)
                unchanged &= same
                largest = max(largest, abs(Pn - P), fo)
                per[word] = Pn
                rows.append(dict(macro=stem + agg_name, k_R=k, column=col, printed=fx(P, dec), value=repr(P), direction=word,
                                 cell=f"s={CELLS[j][0]:g} sd={CELLS[j][1]:g}", shifted=repr(Pn), shifted_printed=fx(Pn, dec),
                                 change=repr(Pn - P), first_order_bound=repr(fo), unchanged=same))
            values[stem + agg_name] = dict(printed=fx(P, dec), value=P, lowest=per["lower"], highest=per["higher"])
    summary = dict(n_solves=int(len(L)), n_reduced=int((L.status == REDUCED).sum()), n_feeding=len(feed), n_shifted=len(shift),
                   widest_gap_shifted=max((gap[lab] / abs(val[lab]) for lab in shift), default=0.0),
                   largest_change=largest, largest_change_4=fx(largest, 4), digits_unchanged=bool(unchanged),
                   log_reproduces_nodes=reproduce, values=values)
    OUT_JSON.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"durability_shift: {summary['n_solves']} solves, {summary['n_reduced']} of reduced accuracy; {len(shift)} of these feed the ten "
          f"printed values and are shifted; largest change {largest:.2e} ({summary['largest_change_4']}); printed digits unchanged: "
          f"{unchanged}; log against the saved nodes {reproduce:.1e}", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    main(ap.parse_args().workers)
