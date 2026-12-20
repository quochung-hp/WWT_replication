"""Re-solve with iterative refinement the solves that have neither an SCS confirmation nor bounds, and write their bounds into their logs.

    python solve/refine_unconfirmed.py [--part a|b|both] [--hours 10] [--workers 8]
                                              (a few minutes; after the solve steps of run_solve.py up to tools)

Part a: the solves below. Part b: every other solve with certified bounds wider than 1e-6 that SCS does not confirm (see the
comment above main_b). The default runs both.

Which solves: CLARABEL "optimal_inaccurate", SCS not within 1e-6 (relative), and no lower and upper bounds in the log, as
report/solver_status.py counts them (or a row this program refined before, so that a second run gives the same files). They are solves of
solve/fast.py: nodes of the cost reading of the documentation rate (cost_reading_nodes_solver_log.csv), straddles of the break-evens
(breakeven_k_solver_log.csv) and straddles of the documentation reading (documentation_breakeven_solver_log.csv).

Each is rebuilt from its label through the chain solve/extensions.py ran (the solve without records, the multiplier linear program for
c*, the planner, the market at the planner's records) and solved again with CLARABEL at fast.py's tolerances (1e-11) with 5,000
iterations, iterative refinement to 1e-15 and static regularization 1e-10. CLARABEL's primal and dual objectives give the bounds: lower
bound = the objective, upper bound = the objective plus the primal-dual gap. Written into the three logs, for those rows only, with every
other cell kept as it was: refined_objective, refined_status, lower_bound, upper_bound, refined_r_prim, refined_r_dual and refined_gap_rel
(SCS's objective against the refined one).

The refined solves are adopted: the node values of the cost reading (cost_reading_nodes.pkl: G = refined objective - objective without
records; where a refined planner changes its records by more than 1e-9, the two market solves that use them are solved again in the same
way, and their log rows get the same columns, with no refined_gap_rel because SCS solved the earlier problem), then
extensions_post.cost_reading() writes cost_reading.csv again; the straddle columns of breakeven_k.csv and the straddles of
documentation_nodes.pkl take the refined records.
"""
from __future__ import annotations

import ast
import json
import pickle
import time
import warnings

import bench
import numpy as np
import pandas as pd
import scipy.sparse as sp
import cvxpy as cp
import clarabel
from cvxpy.reductions.solvers.conic_solvers.clarabel_conif import dims_to_solver_cones

import fast as F
import extensions as V
import extensions_post

warnings.filterwarnings("ignore")
OUT = bench.OUT
BASE = dict(tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11, max_iter=500)            # fast.py's settings
REFINED = dict(max_iter=5000, iterative_refinement_max_iter=50, iterative_refinement_reltol=1e-15, iterative_refinement_abstol=1e-15,
               static_regularization_constant=1e-10, equilibrate_max_iter=100)
LOGS = {"cost_reading": "cost_reading_nodes_solver_log.csv", "breakeven_k": "breakeven_k_solver_log.csv",
        "documentation": "documentation_breakeven_solver_log.csv"}
COLS = ["refined_objective", "refined_status", "lower_bound", "upper_bound", "refined_r_prim", "refined_r_dual", "refined_gap_rel"]
RECORDS_CHANGE = 1e-9

_SOLVE = cp.Problem.solve
_STATE = {"refined": False, "last": None}


def _patched(self, *a, **kw):
    if kw.get("solver") == "CLARABEL" and _STATE["refined"]:
        kw = {**kw, **REFINED}
    out = _SOLVE(self, *a, **kw)
    _STATE["last"] = self
    return out


cp.Problem.solve = _patched


def primal_dual(problem):
    """CLARABEL's primal and dual objectives of the problem, solved with the refined settings (the problem data cvxpy hands it)."""
    data, _, _ = problem.get_problem_data(cp.CLARABEL, canon_backend=cp.SCIPY_CANON_BACKEND)
    q, A, b = np.asarray(data["c"], float), sp.csc_matrix(data["A"]), np.asarray(data["b"], float)
    P = data.get("P")
    P = sp.csc_matrix((q.size, q.size)) if P is None else sp.triu(sp.csc_matrix(P)).tocsc()
    st = clarabel.DefaultSettings()
    st.verbose = False
    for k, v in dict(BASE, **REFINED).items():
        setattr(st, k, v)
    s = clarabel.DefaultSolver(P, q, A, b, dims_to_solver_cones(data["dims"]), st).solve()
    return float(s.obj_val), float(s.obj_val_dual), str(s.status).split(".")[-1], float(s.r_prim), float(s.r_dual)


def solve(args, kw, refined):
    _STATE["refined"] = refined
    try:
        x = F.solve(*args, **kw)
        return x, (primal_dual(_STATE["last"]) if refined else None)
    finally:
        _STATE["refined"] = False


def columns(x, info, scs):
    p, d, status, rp, rd = info
    V0 = float(x["V"])
    return dict(refined_objective=V0, refined_status=status, lower_bound=V0, upper_bound=V0 + abs(p - d), refined_r_prim=rp, refined_r_dual=rd,
                refined_gap_rel=(abs(scs - V0) / max(abs(V0), 1e-12)) if np.isfinite(scs) else np.nan)


def kw_half(variant, half):
    return {} if np.isinf(half) else (dict(upkeep=F.delta(half)) if variant == "upkeep" else dict(half=half))


def selected(log):
    """Rows to refine: as report/solver_status.py counts them before the bounds of this program are in, or refined before."""
    num = lambda c: pd.to_numeric(log[c], errors="coerce") if c in log else pd.Series(np.nan, index=log.index)  # noqa: E731
    gap, lb, ub = num("gap_rel"), num("lower_bound"), num("upper_bound")
    unconfirmed = (log.status == "optimal_inaccurate") & ~(gap < 1e-6) & ~(np.isfinite(lb) & np.isfinite(ub))
    return log.index[unconfirmed | num("refined_objective").notna()]


def main():
    t0 = time.time()
    logs = {k: pd.read_csv(OUT / f, dtype=str, keep_default_na=False) for k, f in LOGS.items()}   # every cell kept as written
    sel = {k: selected(d) for k, d in logs.items()}
    updates = {k: {} for k in LOGS}
    report = []

    def scs_of(k, i):
        return pd.to_numeric(logs[k].at[i, "second_objective"], errors="coerce")

    def row_of(k, label):
        hit = logs[k].index[logs[k].problem == label]
        assert len(hit) == 1, (k, label, len(hit))
        return hit[0]

    nodes = pickle.load(open(OUT / "cost_reading_nodes.pkl", "rb"))
    pis = {f"{key[0]:g}": key[0] for key in nodes}
    cache = {}

    def chain(Pi):
        if Pi not in cache:
            h, U0 = F.REQ / Pi, min(1.0, 1 / Pi)
            base = F.solve(h, 0.0, False, U0=U0)
            cache[Pi] = (h, U0, F.cutoff_lp(base, h, U0=U0), float(base["V"]))
        return cache[Pi]

    def planner(Pi, x, refined):
        key = ("p", Pi, x, refined)
        if key not in cache:
            h, U0, c, _ = chain(Pi)
            cache[key] = solve((h, x * c, True), dict(U0=U0), refined)
        return cache[key]

    cr = [(i, logs["cost_reading"].at[i, "problem"]) for i in sel["cost_reading"]]
    kinds = {lab.split("|")[2].split()[0] for _, lab in cr}
    assert kinds <= {"planner", "market"}, kinds                      # a solve without records would change every G of its node
    redo = set()
    for i, lab in cr:
        _, ps, what = lab.split("|")
        if not what.startswith("planner"):
            continue
        Pi, x = pis[ps], float(what.split()[1])
        _, _, _, Vb = chain(Pi)
        p1, info = planner(Pi, x, True)
        p0, _ = planner(Pi, x, False)
        nodes[(Pi,)]["Gp"][V.XD.index(x)] = float(p1["V"]) - Vb
        updates["cost_reading"][i] = columns(p1, info, scs_of("cost_reading", i))
        dr = float(np.max(np.abs(np.asarray(p1["r"]) - np.asarray(p0["r"]))))
        report.append(dict(problem=lab, change=float(p1["V"]) - float(logs["cost_reading"].at[i, "objective"]), records_change=dr))
        if dr > RECORDS_CHANGE:
            redo.add((Pi, x))
    for Pi, x in sorted(redo):
        h, U0, c, Vb = chain(Pi)
        r1 = np.maximum(planner(Pi, x, True)[0]["r"], 0) * (1 - 1e-7)
        for s in V.SIG5:
            lab = f"cost_reading|{Pi:g}|market {x} {s}"
            i = row_of("cost_reading", lab)
            m1, info = solve((h, s * x * c, True), dict(U0=U0, fix_r=r1), True)
            nodes[(Pi,)]["Gm"][s][V.XD.index(x)] = float(m1["V"]) - Vb
            updates["cost_reading"][i] = columns(m1, info, np.nan)
            report.append(dict(problem=lab, change=float(m1["V"]) - float(logs["cost_reading"].at[i, "objective"]),
                               note="market at the refined planner's records"))
    for i, lab in cr:
        _, ps, what = lab.split("|")
        if not what.startswith("market"):
            continue
        Pi, (x, s) = pis[ps], map(float, what.split()[1:])
        if (Pi, x) in redo:
            continue
        h, U0, c, Vb = chain(Pi)
        r0 = np.maximum(planner(Pi, x, False)[0]["r"], 0) * (1 - 1e-7)
        m1, info = solve((h, s * x * c, True), dict(U0=U0, fix_r=r0), True)
        nodes[(Pi,)]["Gm"][s][V.XD.index(x)] = float(m1["V"]) - Vb
        updates["cost_reading"][i] = columns(m1, info, scs_of("cost_reading", i))
        report.append(dict(problem=lab, change=float(m1["V"]) - float(logs["cost_reading"].at[i, "objective"])))

    bk = pd.read_csv(OUT / "breakeven_k.csv")
    bk_changed = False
    for i in sel["breakeven_k"]:
        lab = logs["breakeven_k"].at[i, "problem"]
        _, key, ff = lab.split("|")
        variant, h, k, c, who = ast.literal_eval(key)
        row = bk.index[(bk.variant == variant) & (bk.hours == h) & np.isclose(bk.k, k) & np.isclose(bk.cost, c) & (bk.who == who)]
        assert len(row) == 1, lab
        be = float(bk.at[row[0], "breakeven"])
        x1, info = solve((h, c * (1.0 if who == "planner" else 2.0), True), dict(a=k, U0=1.0, **kw_half(variant, be * float(ff))), True)
        updates["breakeven_k"][i] = columns(x1, info, scs_of("breakeven_k", i))
        bk.at[row[0], "records_1pct_below" if float(ff) < 1 else "records_1pct_above"] = float(x1["r"][:-1].max())
        bk_changed = True
        report.append(dict(problem=lab, change=float(x1["V"]) - float(logs["breakeven_k"].at[i, "objective"])))
    doc = pickle.load(open(OUT / "documentation_nodes.pkl", "rb"))
    doc_changed = False
    for i in sel["documentation"]:
        lab = logs["documentation"].at[i, "problem"]
        parts = lab.split("|")
        node = next(key for key in doc if key[0] == "upkeep" and np.isclose(key[1], 0.5) and f"{key[2]:g}" == parts[1])
        Pi = node[2]
        h, U0 = F.REQ / Pi, min(1.0, 1 / Pi)
        if parts[2] == "no records":
            x1, info = solve((h, 0.0, False), dict(U0=U0), True)
        else:
            be, cost, which = ((doc[node]["be_05"], 0.1, "straddle") if parts[2] == "market" else (doc[node]["be_planner"], 0.05, "straddle_p"))
            ff = float(parts[3])
            x1, info = solve((h, cost, True), dict(a=0.5, U0=U0, **kw_half("upkeep", be * ff)), True)
            doc[node][which][0 if ff < 1 else 1] = float(x1["r"][:-1].max())
            doc_changed = True
        updates["documentation"][i] = columns(x1, info, scs_of("documentation", i))
        report.append(dict(problem=lab, change=float(x1["V"]) - float(logs["documentation"].at[i, "objective"])))

    for k, f in LOGS.items():
        d = logs[k]
        for c in COLS:
            if c not in d:
                d[c] = ""
        for i, col in updates[k].items():
            for c, v in col.items():
                d.at[i, c] = "" if (isinstance(v, float) and not np.isfinite(v)) else (v if isinstance(v, str) else repr(float(v)))
        raw = (OUT / f).read_bytes()
        d.to_csv(OUT / f, index=False, lineterminator="\r\n" if b"\r\n" in raw[:4000] else "\n")
    pickle.dump(nodes, open(OUT / "cost_reading_nodes.pkl", "wb"))
    if bk_changed:
        bk.to_csv(OUT / "breakeven_k.csv", index=False)
    if doc_changed:
        pickle.dump(doc, open(OUT / "documentation_nodes.pkl", "wb"))
    extensions_post.cost_reading()
    n = {k: len(v) for k, v in updates.items()}
    gaps = [abs(c["upper_bound"] - c["lower_bound"]) / abs(c["lower_bound"]) for v in updates.values() for c in v.values()]
    summary = dict(rows=n, widest_relative_bound=max(gaps) if gaps else None, settings=dict(BASE, **REFINED), seconds=round(time.time() - t0),
                   solves=report)
    (OUT / "refine_unconfirmed.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    print(f"refine_unconfirmed: rows {n}; widest relative bound {summary['widest_relative_bound']:.2e}; {summary['seconds']}s")


# ================================================================================================================== Part B
# Every other solve that SCS has not confirmed to 1e-6 (relative) and whose certified bound on the optimum is wider than 1e-6 (relative),
# in the logs of the solves with certified bounds:
#   out/technology_solver_log.csv               the map of cutoffs (solve/technology.py: cells at c = 0.05, at c/sigma, at the band's midpoint)
#   out/faster_writing_solver_log.csv           faster writing, part A (solve/faster_writing.py values())
#   extensions/tools/tools_solver_log.csv       the tools table (solve/tools.py, faster_writing.values())
#   out/plants_solver_log.csv                   the seven plants solved jointly and the pooled firm (solve/plants.py)
#   out/plants_pooled_solver_log.csv            the pooled firm again (solve/full_coverage.py pooled, the same problems)
#   runs/timing/solver_log.csv                  the timing experiments (solve/timing.py)
# Run after those steps. A solve's unit of work (a cell of the map, one call of values(), one joint or pooled case, one timing experiment)
# is solved again as its program solved it: every solve unrefined, to check that the rebuilt problems are the logged ones (each objective
# within SAME of the log, and the unit's saved outputs reproduced), and the selected solves also with CLARABEL at the model's own
# tolerances plus REFINED (the settings above). The certified bounds are the model's own (a feasible allocation and a supporting
# hyperplane, as in the logs). The tools table: only its selected solves are solved again and every other enters as logged (job_tools;
# the saved table did not reproduce bit for bit on every processor). Adopted: the solve with the larger certified lower bound, with the
# smaller of the two upper bounds. Where a refined planner at c/sigma changes its records by more than RECORDS_SAME, the market solve that
# uses them is solved again (a new problem, unrefined and refined, adopted by the same rule). Each refined interval must meet the logged
# one. A selected solve still wider than WIDE after that re-solve is solved again with the in-doubt settings of the bisections and with
# SCS (_round2), and adopted by the same rule. Units are taken widest first; after --hours of machine time the rest stay as they are. A
# unit whose check fails is not adopted and is reported. Written: the log rows of the selected solves (lower_bound and upper_bound become the adopted bounds; the logged ones move to
# lower_bound_before and upper_bound_before; refined_objective, refined_status, refined_iterations, refined_gap_rel against SCS where SCS
# solved the problem, refined_note), the unit's rows in the files its program wrote (technology_raw.pkl and, if present,
# technology_cells.csv; faster_writing_raw.pkl and faster_writing.csv; tools_cells.csv, tools.csv and tools_check.csv; plants_raw.pkl,
# plants_joint.csv, plants_joint_types.csv and plants_pooled.csv; plants_pooled_run.pkl, plants_pooled_run.csv and the column pooled_G of
# full_coverage/full_coverage.csv; runs/timing/timing.csv,
# hours_by_year.csv, records_by_year.csv and timing.json), every other row byte for byte; the joint economy's columns of
# extensions/seven_types.csv; plants_extra.immobility(). Record, with the time of each re-solve: out/refine_unconfirmed_b.json and .csv.
import csv  # noqa: E402
import io  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import concurrent.futures as cf  # noqa: E402
from pathlib import Path  # noqa: E402


def backup(path):
    """The public pipeline keeps no copies of the files a step rewrites."""
    return None

NRD = OUT.parent                                                                     # results/noreserve/
LOGS_B = {"technology": OUT / "technology_solver_log.csv", "faster_writing": OUT / "faster_writing_solver_log.csv",
          "tools": NRD / "extensions" / "tools" / "tools_solver_log.csv", "plants": OUT / "plants_solver_log.csv",
          "pooled_run": OUT / "plants_pooled_solver_log.csv", "timing": NRD / "runs" / "timing" / "solver_log.csv"}
COLS_B = ["lower_bound_before", "upper_bound_before", "refined_objective", "refined_status", "refined_iterations", "refined_gap_rel",
          "refined_note"]           # the time of each re-solve goes to the record (out/refine_unconfirmed_b.csv), so a second run gives the same logs
WIDE = 1e-6            # bounds wider than this (relative) are refined, unless SCS confirms the solve to 1e-6
SAME = 1e-9            # an unrefined re-solve must give the logged objective to this (relative), and the unit's saved outputs to this
RECORDS_SAME = 1e-9    # as above
RX = {"technology": re.compile(r"^(?:technology\|)?(?P<name>[^|]+)\|a=(?P<a>[^|]+)\|lam=(?P<lam>[^|]+)\|(?P<what>planner c=\.05/sigma [^|]+|planner c=\.05|"
                         r"market sigma=[^|]+|planner mid sigma=[^|]+)$"),
      "values": re.compile(r"^faster_writing\|(?P<label>A\|[^|]+\|[^|]+\|[^|]+\|[^|]+|tools\|[^|]+\|[^|]+)\|(?P<nm>V00|V01|Va[01] a=\S+ c=\S+)$"),
      "joint": re.compile(r"^plants_joint\|(?P<S0>[^|]+)\|(?P<s>[^|]+)\|(?P<trunc>[^|]+)\|(?P<ic>[^|]+)\|(?P<nm>V00|Va0|V01|Va1)$"),
      "pooled": re.compile(r"^plants_pooled\|(?P<S0>[^|]+)\|(?P<s>[^|]+)\|(?P<trunc>[^|]+)\|(?P<ic>[^|]+)\|(?P<tag>own|mean)\|(?P<nm>V00|Va0|V01|Va1)$"),
      "timing": re.compile(r"^\('(?P<cont>\w+)', (?P<h>[\d.]+), '(?P<v>\w)'\)\|(?P<nm>V00|Va0|V01|Va1)$")}


def _num(d, c):
    return pd.to_numeric(d[c], errors="coerce") if c in d else pd.Series(np.nan, index=d.index)


def selected_b(log):
    """Rows to refine: SCS not within 1e-6 and a bound, as first logged, wider than WIDE; or rows refined before (a second run gives
    the same files)."""
    lb0, ub0 = _num(log, "lower_bound_before"), _num(log, "upper_bound_before")
    lb = lb0.where(lb0.notna(), _num(log, "lower_bound"))
    ub = ub0.where(ub0.notna(), _num(log, "upper_bound"))
    width = (ub - lb) / lb.abs()
    return log.index[(~(_num(log, "gap_rel") < 1e-6) & (width > WIDE)) | _num(log, "refined_objective").notna()], width


def unit_of(label):
    """The unit of work a logged solve belongs to."""
    m = RX["technology"].match(label)
    if m and not label.startswith(("faster_writing|", "plants")):
        return ("technology", m["name"], float(m["a"]), float(m["lam"]))
    for fam in ("values", "joint", "pooled", "timing"):
        m = RX[fam].match(label)
        if m:
            if fam == "values":
                return ("tools" if m["label"].startswith("tools|") else "values", m["label"])
            if fam == "timing":
                return ("timing", m["cont"], float(m["h"]), m["v"])
            return (fam, m["S0"], float(m["s"]), m["trunc"], m["ic"])
    raise ValueError(f"no unit for {label!r}")


def _solve(X, c, rec, fix_r=None, refined=False):
    old = X.tol
    if refined:
        X.tol = dict(old, **REFINED)
    t1 = time.time()
    try:
        r = X.solve(c, rec, fix_r=fix_r)
    finally:
        X.tol = old
    r["seconds"] = time.time() - t1
    return r


ROUND2 = {"on": True}      # run_unit turns it off for the run that gives the adoption before the in-doubt round (the saved outputs' check)


def _round2(X, c, rec, fix_r, best):
    """A selected solve still wider than WIDE after the refined re-solve: solved again with the in-doubt settings of the bisections
    (TIGHT_TOL: CLARABEL at 1e-13, 2,000 iterations) and with SCS, as batch_env.refine does.
    Each solve is adopted only if its certified lower bound is larger than the current one (the interval narrower; it must meet the
    current interval), and the smallest certified upper bound is kept. A bound still wider than WIDE is accepted."""
    import annual_design as an
    out, notes, used = dict(best), [], None
    out["round2_seconds"] = {}
    for name in ("tight", "SCS"):
        old = X.tol
        t1 = time.time()
        try:
            if name == "tight":
                X.tol = an.TIGHT_TOL
                r = X.solve(c, rec, fix_r=fix_r)
            else:
                r = X.solve(c, rec, fix_r=fix_r, solver="SCS")
        except Exception as exc:
            notes.append(f"{name} failed: {exc!r}"[:120])
            continue
        finally:
            X.tol = old
            out["round2_seconds"][name] = round(time.time() - t1, 1)          # to the record only (the log must not depend on the time)
        w = (r["hi"] - r["lo"]) / abs(r["lo"])
        notes.append(f"{name} {r['status']}, {int(r['iters'])} iterations, width {w:.2e}")
        if r["lo"] > out["hi"] + 1e-12 * abs(out["lo"]) or out["lo"] > r["hi"] + 1e-12 * abs(out["lo"]):
            notes[-1] += " (apart from the interval: not used)"
            continue
        if r["lo"] > out["lo"]:
            hi, secs = min(out["hi"], r["hi"]), out["round2_seconds"]
            out = dict(r)
            out["hi"], out["round2_seconds"] = hi, secs
            used = name
        else:
            out["hi"] = min(out["hi"], r["hi"])
    return out, used, notes


class Unit:
    """The solves of one unit: each unrefined (checked against the log), the selected ones also refined; the adopted solve is the one
    with the larger certified lower bound, with the smaller upper bound of the two. A selected solve still wider than WIDE then gets the
    in-doubt round (_round2)."""

    def __init__(self, selected):
        self.sel, self.info, self.repro, self.unref = set(selected), {}, {}, {}

    def _then_round2(self, label, X, c, rec, fix_r, best):
        if not ROUND2["on"] or (best["hi"] - best["lo"]) / abs(best["lo"]) <= WIDE:
            return best
        new, used, notes = _round2(X, c, rec, fix_r, best)
        x = self.info[label]
        x.update(lo_round1=x["lo"], hi_round1=x["hi"], lo=float(new["lo"]), hi=float(new["hi"]), round2=notes, round2_adopted=used,
                 round2_seconds=new.pop("round2_seconds", {}))
        x["adopted"] += (f"; in-doubt settings and SCS tried ({'; '.join(notes)}): "
                         + (f"adopted {used}" if used else "neither adopted") + (", upper bound lowered" if new["hi"] < best["hi"] else ""))
        return new

    def solve(self, label, X, c, rec, fix_r=None):
        u = _solve(X, c, rec, fix_r=fix_r)
        self.unref[label] = u
        self.repro.setdefault(label, []).append(float(u["obj"]))
        if label not in self.sel:
            return u
        r = _solve(X, c, rec, fix_r=fix_r, refined=True)
        best = dict(r if r["lo"] >= u["lo"] else u)
        best["hi"] = min(r["hi"], u["hi"])
        self.info[label] = dict(lo=float(best["lo"]), hi=float(best["hi"]), lo_unrefined=float(u["lo"]), hi_unrefined=float(u["hi"]),
                                refined_lo=float(r["lo"]), refined_hi=float(r["hi"]), refined_objective=float(r["obj"]),
                                refined_status=str(r["status"]), refined_iterations=int(r["iters"]), refined_seconds=float(r["seconds"]),
                                adopted="refined" if r["lo"] >= u["lo"] else "unrefined, upper bound from the refined solve")
        return self._then_round2(label, X, c, rec, fix_r, best)

    def solve_changed(self, label, X, c, rec, fix_r):
        """A logged solve whose inputs changed (a market at a refined planner's records): the new problem solved unrefined and refined,
        and adopted by the same rule as every other (the larger certified lower bound, the smaller upper bound)."""
        u = _solve(X, c, rec, fix_r=fix_r)
        r = _solve(X, c, rec, fix_r=fix_r, refined=True)
        best = dict(r if r["lo"] >= u["lo"] else u)
        best["hi"] = min(r["hi"], u["hi"])
        self.info[label] = dict(lo=float(best["lo"]), hi=float(best["hi"]), lo_unrefined=float(u["lo"]), hi_unrefined=float(u["hi"]),
                                refined_lo=float(r["lo"]), refined_hi=float(r["hi"]), refined_objective=float(r["obj"]),
                                refined_status=str(r["status"]), refined_iterations=int(r["iters"]), refined_seconds=float(r["seconds"]),
                                adopted=("refined" if r["lo"] >= u["lo"] else "unrefined, upper bound from the refined solve")
                                + "; market at the refined planner's records")
        return self._then_round2(label, X, c, rec, fix_r, best)


def job_technology(task):
    """solve/technology.py cell_job for one (plant, theta_R/theta, lambda): the planner at c = 0.05, and for each sigma the planner at
    c/sigma, the market at its records and the planner at the band's midpoint."""
    _, name, a, lam, sel = task
    import technology
    import pressure as e2
    import bench as fc
    from jobpool import xbuild, gain
    U = Unit(sel)
    h = e2.req() / technology.pts()[name]
    X, years, pop, P = xbuild(fc.nd("stationary"), h)
    Xa, _, _, _ = xbuild(fc.nd("stationary"), h, lam=lam, a=a)
    b = U.solve(f"technology|{name}|no records", X, 0.0, False)
    g = Xa.gradients(b["lam"], b["trace"]["F_L"])[1]
    cstar, primal = Xa.cutoff(g, b["lam"])
    W = float(np.sum(X.weight))
    V0 = dict(lo=b["lo"], hi=b["hi"])
    pre = f"{name}|a={a:g}|lam={lam}"
    sol, sol_u = {}, {}
    sol["pl"] = U.solve(f"technology|{pre}|planner c=.05", Xa, technology.CS_LO, True)
    sol_u["pl"] = U.unref[f"technology|{pre}|planner c=.05"]
    for s in technology.SIGMAS:
        lrp, lmk, lpm = f"{pre}|planner c=.05/sigma {s}", f"technology|{pre}|market sigma={s}", f"technology|{pre}|planner mid sigma={s}"
        rp = U.solve(lrp, Xa, technology.CS_LO / s, True)
        rp_u = U.unref[lrp]
        moved = float(np.max(np.abs(np.asarray(rp["raw"]["r"]) - np.asarray(rp_u["raw"]["r"])))) > RECORDS_SAME
        if moved:
            U.solve(lmk, Xa, technology.CS_LO, True, fix_r=rp_u["raw"]["r"])           # the logged problem, for the check
            mk = U.solve_changed(lmk, Xa, technology.CS_LO, True, fix_r=rp["raw"]["r"])
        else:
            mk = U.solve(lmk, Xa, technology.CS_LO, True, fix_r=rp["raw"]["r"])
        sol[("mk", s)], sol_u[("mk", s)] = mk, U.unref[lmk]
        sol[("pm", s)] = U.solve(lpm, Xa, 0.5 * (1 + s) * cstar, True)
        sol_u[("pm", s)] = U.unref[lpm]

    def cells(S):
        pl = S["pl"]
        G05 = gain(pl, V0, W)
        outlay_pl = float(technology.CS_LO * np.dot(pl["lam"], pl["trace"]["r"]))
        out = []
        for s in technology.SIGMAS:
            mk, pm = S[("mk", s)], S[("pm", s)]
            Gm, Sb = gain(mk, V0, W), gain(pl, mk, W)
            rm, rpn = float(np.sum(mk["trace"]["r"])), float(np.sum(pl["trace"]["r"]))
            outlay = fc.ce((1 - s) * outlay_pl, W)
            mid = 0.5 * (1 + s) * cstar
            Gmid = gain(pm, V0, W)
            out_mid = float(mid * np.dot(pm["lam"], pm["trace"]["r"]))
            c_out = fc.ce((1 - s) * out_mid, W)
            out.append(dict(sigma=s, cstar=cstar, lower=s * cstar, upper=cstar, lower_months=fc.MONTHS * s * cstar, upper_months=fc.MONTHS * cstar,
                            c=technology.CS_LO, G_planner=G05["ce"], G_market=Gm["ce"], subsidy=Sb["ce"],
                            market_records_pct=100 * rm / rpn if rpn > 1e-9 else np.nan, outlay_ce=outlay,
                            mcpf=1 + Sb["ce"] / outlay if outlay > 1e-12 else np.nan, c_mid=mid, mid_months=fc.MONTHS * mid,
                            Gmid_planner=Gmid["ce"], Gmid_market=0.0, subsidy_mid=Gmid["ce"], market_records_mid_pct=0.0,
                            mcpf_mid=1 + Gmid["ce"] / c_out if c_out > 1e-12 else np.nan))
        return out
    return dict(cells=cells(sol), cells_unrefined=cells(sol_u), cstar=float(cstar), info=U.info, repro=U.repro)


def _values_spec(label):
    parts = label.split("|")
    if parts[0] == "A":
        cont, h, half, mode = parts[1], float(parts[2]), float(parts[3]), parts[4]
        return cont, h, half, mode, ((0.5, 0.25, 0.125), (0.05, 0.025)) if mode == "common" else ((0.5, 0.25), (0.05,))
    return "stationary", float(parts[1]), float(parts[2]), "common", ((0.5, 0.25), (0.05, 0.025))


def job_values(task):
    """solve/faster_writing.py values() for one (continuation, hours, half-life, mode): part A of faster writing, or a cell of
    the tools table (solve/tools.py); share 1, with the cutoff."""
    _, label, sel = task
    import faster_writing as im
    import bench as fc
    from jobpool import xbuild, gain
    from xplanner import XP
    from durability import delta_of
    cont, h, half, mode, (As, Cs) = _values_spec(label)
    U = Unit(sel)
    d = im.design(cont, half if mode == "common" else math.inf)
    kw = dict(upkeep=delta_of(half), upkeep_mode="lapse") if (mode == "upkeep" and not math.isinf(half)) else {}
    X0, years, pop, P0 = xbuild(d, h, U0_share=1.0, **kw)
    X1, _, _, P1 = xbuild(d, fc.E1H, U0_share=1.0, **kw)
    pre = f"faster_writing|{label}|"
    sol, sol_u = {}, {}
    for nm, X in (("V00", X0), ("V01", X1)):
        sol[nm] = U.solve(pre + nm, X, 0.0, False)
        sol_u[nm] = U.unref[pre + nm]
    Y = {}
    for a in As:
        Y[a] = (XP(P0, im.types_of(P0, 1.0), lam=1.0, a=a, **kw), XP(P1, im.types_of(P1, 1.0), lam=1.0, a=a, **kw))
        for c in Cs:
            for nm, X in ((f"Va0 a={a} c={c}", Y[a][0]), (f"Va1 a={a} c={c}", Y[a][1])):
                sol[nm] = U.solve(pre + nm, X, c, True)
                sol_u[nm] = U.unref[pre + nm]

    def rows(S):
        b0, b1 = S["V00"], S["V01"]
        W = float(np.sum(X0.weight))
        D = gain(b1, b0, W)
        out = []
        w = years <= 2069
        for a in As:
            Y0 = Y[a][0]
            cs = Y0.cutoff(Y0.gradients(b0["lam"], b0["trace"]["F_L"])[1], b0["lam"])[0]
            for c in Cs:
                v0, v1 = S[f"Va0 a={a} c={c}"], S[f"Va1 a={a} c={c}"]
                G0, G1, R = gain(v0, b0, W), gain(v1, b1, W), gain(v1, v0, W)
                out.append(dict(continuation=cont, hours=h, half_life=half, mode=mode, theta_R=a, c=c, cstar=cs, cstar_months=fc.MONTHS * cs,
                                G=G0["ce"], D=D["ce"], R=R["ce"], G1=G1["ce"], G_value=G0["value"], D_value=D["value"], G1_value=G1["value"],
                                share_removed=100 * (G0["value"] - G1["value"]) / D["value"] if D["value"] > 1e-9 else np.nan,
                                identity=abs(R["value"] - (D["value"] - G0["value"] + G1["value"])),
                                width=max(x["hi"] - x["lo"] for x in (b0, b1, v0, v1)), weight=W,
                                mastery_rec=float(np.mean(v0["trace"]["q"][w] / X0.cover[w]) * 100),
                                mastery_no=float(np.mean(b0["trace"]["q"][w] / X0.cover[w]) * 100),
                                records=float(v0["trace"]["r"].sum()), status="|".join(x["status"] for x in (b0, b1, v0, v1))))
        return out
    return dict(rows=rows(sol), rows_unrefined=rows(sol_u), info=U.info, repro=U.repro)


def job_tools(task):
    """solve/tools.py's cells for one (hours, half-life): faster_writing.values() at the stationary continuation, mode common. The saved
    run does not reproduce bit for bit on every processor (some of its solves end "optimal" on one processor and "optimal_inaccurate"
    on another, and the well-converged ones differ by about 1e-12), so only the selected solves are solved again, refined, and every
    other solve enters as logged: a row changes only through the refined solves. The cutoff and the mastery columns are taken again from
    a solve only where that solve is refined (the cutoff and mastery without records from V00, mastery with records and records from
    Va0). Check: the saved rows follow from the logged values alone."""
    _, label, sel, logged, saved = task
    import faster_writing as im
    import bench as fc
    from jobpool import xbuild, gain
    from xplanner import XP
    cont, h, half, mode, (As, Cs) = _values_spec(label)
    d = im.design(cont, half)
    X0, years, pop, P0 = xbuild(d, h, U0_share=1.0)
    X1, _, _, P1 = xbuild(d, fc.E1H, U0_share=1.0)
    w = years <= 2069
    pre = f"faster_writing|{label}|"
    models = {"V00": (X0, 0.0, False), "V01": (X1, 0.0, False)}
    for a in As:
        Y0, Y1 = XP(P0, im.types_of(P0, 1.0), lam=1.0, a=a), XP(P1, im.types_of(P1, 1.0), lam=1.0, a=a)
        for c in Cs:
            models[f"Va0 a={a} c={c}"], models[f"Va1 a={a} c={c}"] = (Y0, c, True), (Y1, c, True)
    info, sol, sol_logged = {}, {}, {}
    for nm, (X, c, rec) in models.items():
        lo0, hi0, st0 = logged[pre + nm]
        sol_logged[nm] = dict(lo=lo0, hi=hi0, status=st0, refined=False)
        if pre + nm not in sel:
            sol[nm] = sol_logged[nm]
            continue
        r = _solve(X, c, rec, refined=True)
        use = r["lo"] >= lo0
        sol[nm] = dict(r, refined=True) if use else dict(sol_logged[nm])
        sol[nm]["hi"] = min(r["hi"], hi0)
        info[pre + nm] = dict(lo=float(sol[nm]["lo"]), hi=float(sol[nm]["hi"]), lo_unrefined=lo0, hi_unrefined=hi0, refined_lo=float(r["lo"]),
                              refined_hi=float(r["hi"]), refined_objective=float(r["obj"]), refined_status=str(r["status"]),
                              refined_iterations=int(r["iters"]), refined_seconds=float(r["seconds"]),
                              adopted="refined" if use else "logged, upper bound from the refined solve")
    W = float(np.sum(X0.weight))

    def rows(S):
        out = []
        for (a, c), old in zip([(a, c) for a in As for c in Cs], saved):
            b0, b1, v0, v1 = S["V00"], S["V01"], S[f"Va0 a={a} c={c}"], S[f"Va1 a={a} c={c}"]
            D, G0, G1, R = gain(b1, b0, W), gain(v0, b0, W), gain(v1, b1, W), gain(v1, v0, W)
            row = dict(old)
            if b0["refined"]:
                Y0 = models[f"Va0 a={a} c={c}"][0]
                cs = Y0.cutoff(Y0.gradients(b0["lam"], b0["trace"]["F_L"])[1], b0["lam"])[0]
                row.update(cstar=cs, cstar_months=fc.MONTHS * cs, mastery_no=float(np.mean(b0["trace"]["q"][w] / X0.cover[w]) * 100))
            if v0["refined"]:
                row.update(mastery_rec=float(np.mean(v0["trace"]["q"][w] / X0.cover[w]) * 100), records=float(v0["trace"]["r"].sum()))
            row.update(G=G0["ce"], D=D["ce"], R=R["ce"], G1=G1["ce"], G_value=G0["value"], D_value=D["value"], G1_value=G1["value"],
                       share_removed=100 * (G0["value"] - G1["value"]) / D["value"] if D["value"] > 1e-9 else np.nan,
                       identity=abs(R["value"] - (D["value"] - G0["value"] + G1["value"])),
                       width=max(x["hi"] - x["lo"] for x in (b0, b1, v0, v1)), weight=W, status="|".join(x["status"] for x in (b0, b1, v0, v1)))
            out.append(row)
        return out
    return dict(rows=rows(sol), rows_logged=rows(sol_logged), info=info, repro={})


def _S0(label):
    import plants
    return next(v for v in plants.S0S.values() if f"{v:.4f}" == label)


def job_joint(task):
    """solve/plants.py joint_job (seven types sharing goods, capital and labour; no SCS)."""
    _, S0l, s, trunc, ic, sel = task
    import plants
    import bench as fc
    from xplanner import XP
    from jobpool import gain
    S0 = _S0(S0l)
    U = Unit(sel)
    P, years, pop = fc.an.build(fc.nd("stationary"), 13.0)
    Pi, hs = plants.type_points(plants.Dist(S0, s, trunc))
    u0 = np.ones(7) if ic == "full" else np.minimum(1.0, 1.0 / Pi)
    X0 = XP(P, plants.types_from(P, hs, u0))
    X1 = XP(P, plants.types_from(P, np.full(7, 20.0), u0))
    pre = f"plants_joint|{S0:.4f}|{s}|{trunc}|{ic}|"
    sol, sol_u = {}, {}
    for name, X in (("V00", X0), ("Va0", X0), ("V01", X1), ("Va1", X1)):
        sol[name] = U.solve(pre + name, X, 0.05 if name[1] == "a" else 0.0, name[1] == "a")
        sol_u[name] = U.unref[pre + name]

    def summary(res):
        b, W = res["V00"], float(np.sum(X0.weight))
        cstar = X0.cutoff(X0.gradients(b["lam"], b["trace"]["F_L"])[1], b["lam"])
        D, G0, G1, R = (gain(res[x], res[y], W) for x, y in (("V01", "V00"), ("Va0", "V00"), ("Va1", "V01"), ("Va1", "Va0")))
        w = np.asarray(years) <= 2069
        by_type = [dict(Pi=float(p), hours=float(hh), G_records=float(t["r"].sum() * 7), mastery_rec=100 * float(np.mean(t["q"][w] / t["cover"][w])),
                        mastery_no=100 * float(np.mean(t0["q"][w] / t0["cover"][w])))
                   for p, hh, t, t0 in zip(Pi, hs, res["Va0"]["trace"]["types"], b["trace"]["types"])]
        return dict(S0=S0, s=s, trunc=trunc, ic=ic, Pi=Pi.tolist(), hours=hs.tolist(), weight=W, G=G0["ce"], D=D["ce"], R=R["ce"], G1=G1["ce"],
                    share_removed=100 * (G0["value"] - G1["value"]) / D["value"], identity_cross_solver=np.nan, cstar=cstar[0],
                    status="|".join(r["status"] for r in res.values()), certified_gap_max=max(r["hi"] - r["lo"] for r in res.values()),
                    residual_max=max(r["residual"] for r in res.values()), mastery_no=float(np.mean([x["mastery_no"] for x in by_type])),
                    mastery_rec=float(np.mean([x["mastery_rec"] for x in by_type])), by_type=by_type)
    return dict(out=summary(sol), out_unrefined=summary(sol_u), info=U.info, repro=U.repro)


def job_pooled(task):
    """solve/plants.py pooled_job (the pooled firm at the mean capacity, its own coverage and the types' mean; jobpool.econ_pair's
    four solves at c = 0.05): the columns G, D, R and share of each."""
    _, S0l, s, trunc, ic, sel = task
    import plants
    import pressure as e2
    import bench as fc
    from jobpool import xbuild, gain
    S0 = _S0(S0l)
    U = Unit(sel)
    Pi, hs = plants.type_points(plants.Dist(S0, s, trunc))
    hbar = float(np.mean(hs))
    Pibar = e2.req() / hbar
    u0 = np.ones(7) if ic == "full" else np.minimum(1.0, 1.0 / Pi)
    own = 1.0 if ic == "full" else min(1.0, 1.0 / Pibar)
    out, out_u = {}, {}
    for tag, cov in (("own", own), ("mean", float(u0.mean()))):
        X0, years, pop, P = xbuild(fc.nd("stationary"), hbar, U0_share=cov)
        X1, _, _, _ = xbuild(fc.nd("stationary"), fc.E1H, U0_share=cov)
        pre = f"plants_pooled|{S0:.4f}|{s}|{trunc}|{ic}|{tag}|"
        sol, sol_u = {}, {}
        for name, X, rec in (("V00", X0, False), ("Va0", X0, True), ("V01", X1, False), ("Va1", X1, True)):
            sol[name] = U.solve(pre + name, X, 0.05 if rec else 0.0, rec)
            sol_u[name] = U.unref[pre + name]
        W = float(np.sum(X0.weight))
        for S, o in ((sol, out), (sol_u, out_u)):
            D, G0, G1, R = (gain(S[x], S[y], W) for x, y in (("V01", "V00"), ("Va0", "V00"), ("Va1", "V01"), ("Va1", "Va0")))
            o.update({f"G_pooled_{tag}": G0["ce"], f"D_pooled_{tag}": D["ce"], f"R_pooled_{tag}": R["ce"],
                      f"share_pooled_{tag}": 100 * (G0["value"] - G1["value"]) / D["value"] if D["value"] > 1e-12 else np.nan})
    return dict(out=out, out_unrefined=out_u, info=U.info, repro=U.repro)


def job_timing(task):
    """solve/timing.py, one timing experiment (jobs.pair_job): the selected solves of its four, with their path rows."""
    _, cont, h, v, sel = task
    import timing as p6
    import annual_design as an
    import jobs
    from common import NDesign
    U = Unit(sel)
    E1s, _ = p6.schedules(h, cont)
    design = NDesign(continuation=cont, end=p6.END)
    key = (cont, h, v)
    P0, _, _ = an.build(design, h)
    W0 = float(np.sum(P0.weight))                                    # pair_job's weight: the economy at E
    out, out_u = {}, {}
    for name in ("V00", "Va0", "V01", "Va1"):
        lab = f"{key}|{name}"
        if lab not in U.sel:
            continue
        P, years, pop = an.build(design, h if name.endswith("0") else E1s[v])
        rec = name.startswith("Va")
        best = U.solve(lab, P, design.c if rec else 0.0, rec)
        for res, o in ((best, out), (U.unref[lab], out_u)):
            o[name] = dict(lo=float(res["lo"]), hi=float(res["hi"]), obj=float(res["obj"]), weight=W0,
                           records_total_thousand=jobs.summaries(P, res, years, pop, design.step)["records_total_thousand"],
                           paths=[dict(r, economy=name) for r in an.path_rows(P, res, years, pop, np.nan, rec, dict(key=str(key)))])
    return dict(out=out, out_unrefined=out_u, info=U.info, repro=U.repro)


JOBS = {"technology": job_technology, "values": job_values, "tools": job_tools, "joint": job_joint, "pooled": job_pooled, "timing": job_timing}
OUTPUT_KEY = {"technology": "cells", "values": "rows", "joint": "out", "pooled": "out", "timing": "out"}


def run_unit(task):
    """One unit. Where the in-doubt round ran, the unit is solved again without it, so that the check of the saved outputs can also
    accept the adoption made before that round (the files as a run without it wrote them)."""
    t1 = time.time()
    try:
        ROUND2["on"] = True
        r = JOBS[task[0]](task)
        if task[0] in OUTPUT_KEY and any("round2" in x for x in r.get("info", {}).values()):
            ROUND2["on"] = False
            r["before_round2"] = JOBS[task[0]](task)[OUTPUT_KEY[task[0]]]
    except Exception as exc:                                       # reported; the unit stays as it is
        import traceback
        r = dict(error=repr(exc), tb=traceback.format_exc())
    finally:
        ROUND2["on"] = True
    r["seconds"] = time.time() - t1
    return r


# ---------------------------------------------------------------------------------------------------------------- writing helpers
def _eol(path):
    raw = Path(path).read_bytes()
    return "\r\n" if b"\r\n" in raw[:20000] else "\n"


def _read_rows(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    return rows[0], rows[1:]


def _write_rows(path, header, rows, eol):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator=eol)
    w.writerow(header)
    w.writerows(rows)
    Path(path).write_bytes(buf.getvalue().encode("utf-8"))


def _format(header, values):
    """The cells of one row as pandas.DataFrame.to_csv writes them (how the programs wrote these files)."""
    line = pd.DataFrame([values], columns=header).to_csv(index=False, header=False, lineterminator="\n")
    return next(csv.reader([line.rstrip("\n")]))


def _float(x):
    """A cell as the program had it: an integer or a float only if writing it back gives the same text (a label such as "1.20"
    stays text), else the string."""
    if re.fullmatch(r"-?\d+", x) and str(int(x)) == x:
        return int(x)
    try:
        v = float(x)
    except ValueError:
        return x
    return v if repr(v) == x or x.lower() in ("inf", "-inf", "nan") else x


def replace_rows(path, keys, new, check=True):
    """Replace, in the CSV at path, the rows whose key columns equal those of each dict in new (floats compared as floats); every
    other row stays byte for byte. With check, the unchanged formatting is first confirmed on the rows replaced: their old cells,
    parsed and formatted again, give the same strings."""
    header, rows = _read_rows(path)
    eol = _eol(path)
    idx = [header.index(k) for k in keys]
    hits = 0
    for d in new:
        want = [d[k] for k in keys]
        found = [i for i, r in enumerate(rows) if all((_float(r[j]) == w) if isinstance(w, float) else (r[j] == str(w))
                                                      for j, w in zip(idx, want))]
        assert len(found) == 1, (path, want, len(found))
        i = found[0]
        if check:
            old = {c: _float(v) if v != "" else np.nan for c, v in zip(header, rows[i])}
            assert _format(header, [old[c] for c in header]) == rows[i], (path, "formatting not reproduced", rows[i][:6])
        rows[i] = _format(header, [d.get(c, np.nan) for c in header])
        hits += 1
    _write_rows(path, header, rows, eol)
    return hits


def _rel(a, b):
    a, b = float(a), float(b)
    if not (np.isfinite(a) and np.isfinite(b)):
        return 0.0 if (np.isnan(a) and np.isnan(b)) or a == b else np.inf
    return abs(a - b) / max(abs(b), 1e-12)


def _diff_dicts(new, old, keys):
    out = 0.0
    for k in keys:
        x, y = new.get(k), old.get(k)
        if isinstance(x, (int, float, np.floating)) and isinstance(y, (int, float, np.floating)):
            out = max(out, _rel(x, y))
        elif x != y:
            return np.inf
    return out


# ---------------------------------------------------------------------------------------------------------------- Part B main
def main_b(hours=10.0, workers=8, write=True, only=None, record=None):
    """only: a list of families (technology, values, joint, pooled, timing) or None; with write False nothing in the package is written and the
    checks and bounds go to record (a JSON file outside the package) and stdout."""
    t0 = time.time()
    import bench as fc
    logs = {k: pd.read_csv(p, dtype=str, keep_default_na=False) for k, p in LOGS_B.items()}
    units = {}
    for k, d in logs.items():
        idx, width = selected_b(d)
        for i in idx:
            lab = d.at[i, "problem"]
            u = unit_of(lab)
            e = units.setdefault(u, dict(width=0.0, labels=set(), rows=[]))
            w = float(width[i])
            e["width"] = max(e["width"], w if np.isfinite(w) else 0.0)
            e["labels"].add(lab)
            e["rows"].append((k, i))
    order = sorted(units, key=lambda u: (-units[u]["width"], str(u)))
    print(f"Part B: {sum(len(e['rows']) for e in units.values())} log rows in {len(units)} units; widest {units[order[0]]['width']:.2e}",
          flush=True)
    if only:
        fam = {"faster_writing": "values"}
        pick = [next((u for u in order if u[0] == fam.get(f, f)), None) for f in only]
        order = [u for u in pick if u is not None]
        print(f"Part B: only the widest unit of {only}: {order}", flush=True)
    tools_cells = pd.read_csv(NRD / "extensions" / "tools" / "tools_cells.csv", float_precision="round_trip")

    def task_of(u):
        t = u + (frozenset(units[u]["labels"]),)
        if u[0] != "tools":
            return t
        d = logs["tools"]
        pre = f"faster_writing|{u[1]}|"
        blank = pd.Series("", index=d.index)
        lb0, ub0 = d.get("lower_bound_before", blank), d.get("upper_bound_before", blank)
        logged = {}                                                # the bounds as first logged (a second run finds them in *_before)
        for i in d.index[d.problem.str.startswith(pre)]:
            logged[d.at[i, "problem"]] = (float(lb0[i] or d.at[i, "lower_bound"]), float(ub0[i] or d.at[i, "upper_bound"]), d.at[i, "status"])
        _, h, half, *_ = _values_spec(u[1])
        saved = tools_cells[(tools_cells.hours == h) & (tools_cells.half_life == half)].drop(columns=["plant", "variant"]).to_dict("records")
        return t + (logged, saved)
    results, skipped = {}, []
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        queue, pending = list(order), {}

        def submit():
            while queue:
                u = queue.pop(0)
                if time.time() - t0 > hours * 3600:
                    skipped.append(u)
                    continue
                pending[ex.submit(run_unit, task_of(u))] = u
                return
        for _ in range(workers):
            submit()
        while pending:
            done, _ = cf.wait(list(pending), return_when=cf.FIRST_COMPLETED)
            for f in done:
                u = pending.pop(f)
                results[u] = f.result()
                r = results[u]
                print(f"{time.strftime('%H:%M:%S')} {u}: {'ERROR ' + r['error'] if 'error' in r else 'ok'} ({r['seconds']:.0f}s)", flush=True)
                submit()

    # ---- checks: the rebuilt problems are the logged ones, and the unit's saved outputs are reproduced
    logged, logged_b = {}, {}
    for k, d in logs.items():
        lb = _num(d, "lower_bound_before").where(_num(d, "lower_bound_before").notna(), _num(d, "lower_bound"))
        ub = _num(d, "upper_bound_before").where(_num(d, "upper_bound_before").notna(), _num(d, "upper_bound"))
        for lab, obj, lo, hi in zip(d.problem, pd.to_numeric(d.objective, errors="coerce"), lb, ub):
            logged.setdefault(lab, []).append(float(obj))
            logged_b.setdefault(lab, (float(lo), float(hi)))
    raw4 = pickle.load(open(OUT / "technology_raw.pkl", "rb"))
    raw_i3 = pickle.load(open(OUT / "faster_writing_raw.pkl", "rb"))
    raw3 = pickle.load(open(OUT / "plants_raw.pkl", "rb"))
    raw_pool = pickle.load(open(OUT / "plants_pooled_run.pkl", "rb"))
    tools = pd.read_csv(NRD / "extensions" / "tools" / "tools_cells.csv", float_precision="round_trip")
    timing = pd.read_csv(NRD / "runs" / "timing" / "timing.csv", float_precision="round_trip")
    p6log = logs["timing"].set_index("problem")
    W6 = {}
    checks, adopted, held = {}, [], []

    def i3_key(label):
        cont, h, half, mode, _ = _values_spec(label)
        return next(k for k in raw_i3["out"] if k[0] == "A" and k[1] == cont and k[2] == h and k[3] == half and k[4] == mode)

    def raw_key(raw, kind, u):
        return next(k for k in raw["out"] if k[0] == kind and np.isclose(k[1], _S0(u[1])) and k[2] == u[2] and k[3] == u[3] and k[4] == u[4])

    def timing_row(u, Va1):
        cont, h, v = u[1], u[2], u[3]
        r = {}
        for nm in ("V00", "Va0", "V01"):
            x = p6log.loc[f"{(cont, h, v)}|{nm}"]
            r[nm] = dict(lo=float(x.lower_bound_before or x.lower_bound) if "lower_bound_before" in x else float(x.lower_bound),
                         hi=float(x.upper_bound_before or x.upper_bound) if "upper_bound_before" in x else float(x.upper_bound),
                         obj=float(x.objective), scs=float(x.second_objective) if x.second_objective != "" else None)
        x = p6log.loc[f"{(cont, h, v)}|Va1"]
        r["Va1"] = dict(Va1, scs=float(x.second_objective) if x.second_objective != "" else None)
        old = timing[(timing.continuation == cont) & (timing.hours == h) & (timing.variant == v)].iloc[0]
        W = Va1["weight"]
        V = {k: dict(lo=r[k]["lo"], hi=r[k]["hi"]) for k in r}
        D_, G0, G1, Rg = (jobs_gain(V[a], V[b], W) for a, b in (("V01", "V00"), ("Va0", "V00"), ("Va1", "V01"), ("Va1", "Va0")))
        obj = {k: r[k]["obj"] for k in r}
        scs = {k: r[k]["scs"] for k in r}
        lhs_scs = scs["Va1"] - scs["Va0"] if None not in scs.values() else np.nan
        rhs = (obj["V01"] - obj["V00"]) - (obj["Va0"] - obj["V00"]) + (obj["Va1"] - obj["V01"])
        return dict(continuation=cont, hours=h, variant=v, label=old.label, spread_hours=old.spread_hours,
                    D_ce=D_["ce"], D_ce_lo=D_["ce_lo"], D_ce_hi=D_["ce_hi"], G_E_ce=G0["ce"], G_E_ce_lo=G0["ce_lo"], G_E_ce_hi=G0["ce_hi"],
                    G_E1_ce=G1["ce"], G_E1_ce_lo=G1["ce_lo"], G_E1_ce_hi=G1["ce_hi"], Va_gain_ce=Rg["ce"], Va_gain_ce_lo=Rg["ce_lo"],
                    Va_gain_ce_hi=Rg["ce_hi"], identity_residual_clarabel=abs((obj["Va1"] - obj["Va0"]) - rhs),
                    identity_residual_cross_solver=abs(lhs_scs - rhs) if None not in scs.values() else np.nan,
                    identity_residual_cross_solver_rel=abs(lhs_scs - rhs) / max(abs(rhs), 1e-12) if None not in scs.values() else np.nan,
                    complements=G1["value"] > G0["value"],
                    relation=("complements" if G1["lo"] > G0["hi"] else "substitutes" if G0["lo"] > G1["hi"] else "not resolved"),
                    G_E1_minus_G_E=G1["value"] - G0["value"],
                    share_removed_pct=100 * (G0["value"] - G1["value"]) / D_["value"] if D_["value"] > 0 else np.nan,
                    records_E_thousand=old.records_E_thousand, records_E1_thousand=Va1["records_total_thousand"], cstar_E=old.cstar_E), old

    import jobs as _jobs
    jobs_gain = _jobs.gain
    for u in order:
        if u not in results:
            continue
        r = results[u]
        if "error" in r:
            held.append((u, "error: " + r["error"]))
            checks[str(u)] = dict(error=r["error"], tb=r.get("tb", "")[-2000:])
            continue
        rep = max(_rel(v, logged[lab][0]) for lab, vals in r["repro"].items() for v in vals) if r["repro"] else 0.0
        dup = max((_rel(v, w) for lab in r["repro"] for v in logged[lab] for w in logged[lab]), default=0.0)
        # The saved outputs must follow from the solves as first logged (before adoption) or from the adopted ones (after adoption, so
        # that running the script again gives the same files), or, where the in-doubt round ran, from the adoption made before it
        # (before_round2: the files as a run without that round wrote them)
        three = ("before_round2",) if "before_round2" in r else ()
        if u[0] == "technology":
            old = raw4["out"][(u[1], u[2], u[3])]["cells"]
            keys = [k for k in old[0] if k != "sigma"]
            out_u, out_a, *out_b = (max(_diff_dicts(n, o, keys) for n, o in zip(r[c], old)) for c in ("cells_unrefined", "cells") + three)
        elif u[0] == "values":
            old = raw_i3["out"][i3_key(u[1])]
            keys = [k for k in r["rows_unrefined"][0]]
            out_u, out_a, *out_b = (max(_diff_dicts(n, o, keys) for n, o in zip(r[c], old)) for c in ("rows_unrefined", "rows") + three)
        elif u[0] == "tools":                                      # before adoption the saved rows follow from the logged values alone
            _, h, half, *_ = _values_spec(u[1])
            old = tools[(tools.hours == h) & (tools.half_life == half)].drop(columns=["plant", "variant"]).to_dict("records")
            keys = [k for k in r["rows_logged"][0]]
            out_u, out_a = (max(_diff_dicts(n, o, keys) for n, o in zip(r[c], old)) for c in ("rows_logged", "rows"))
            out_b = []
        elif u[0] == "joint":
            old = raw3["out"][raw_key(raw3, "joint", u)]
            keys = [k for k in r["out_unrefined"] if k not in ("Pi", "hours", "by_type", "S0")]
            out_u, out_a, *out_b = (_diff_dicts(r[c], old, keys) for c in ("out_unrefined", "out") + three)
        elif u[0] == "pooled":
            old = raw3["out"][raw_key(raw3, "pooled", u)]
            out_u, out_a, *out_b = (_diff_dicts(r[c], old, list(r["out_unrefined"])) for c in ("out_unrefined", "out") + three)
        else:
            res = []
            for c in ("out_unrefined", "out") + three:
                recomputed, old = timing_row(u, r[c]["Va1"])
                keys = [k for k in recomputed if k not in ("continuation", "hours", "variant", "label")]
                res.append(_diff_dicts(recomputed, old.to_dict(), keys))
            out_u, out_a, *out_b = res
        out = min([out_u, out_a] + out_b)
        # both intervals bound the optimum of the same problem, so they must meet (a market at a refined planner's records is a new problem)
        apart = [lab for lab, x in r["info"].items() if "market at the refined planner's records" not in x["adopted"]
                 and max(logged_b[lab][0], x["refined_lo"]) > min(logged_b[lab][1], x["refined_hi"]) + 1e-12 * abs(logged_b[lab][0])]
        checks[str(u)] = dict(objectives_vs_log=rep, logged_duplicates=dup, saved_outputs=out, intervals_apart=apart, seconds=r["seconds"],
                              saved_outputs_are=", ".join(w for w, v in [("as first logged", out_u), ("already adopted", out_a)]
                                                          + [("as adopted before the in-doubt round", v_) for v_ in out_b] if v <= SAME),
                              in_doubt_round={lab: dict(notes=x["round2"], adopted=x["round2_adopted"], width_before=(x["hi_round1"] - x["lo_round1"]) / abs(x["lo_round1"]),
                                                        width_after=(x["hi"] - x["lo"]) / abs(x["lo"])) for lab, x in r["info"].items() if "round2" in x})
        if rep <= SAME and out <= SAME and not apart:
            adopted.append(u)
        else:
            held.append((u, f"not reproduced: objectives {rep:.1e}, saved outputs {out:.1e}, intervals apart {apart}"))
    print(f"Part B: {len(adopted)} units adopted, {len(held)} held, {len(skipped)} not run (time limit)", flush=True)
    if not write:
        dry = dict(checks=checks, held=[dict(unit=str(u), why=w) for u, w in held],
                   bounds={str(u): {lab: x for lab, x in results[u].get("info", {}).items()} for u in results}, seconds=round(time.time() - t0))
        if record:
            Path(record).write_text(json.dumps(dry, indent=1, default=float), encoding="utf-8")
        for u in results:
            for lab, x in results[u].get("info", {}).items():
                print(f"  {lab}: width {(x['hi_unrefined'] - x['lo_unrefined']) / abs(x['lo_unrefined']):.2e} -> {(x['hi'] - x['lo']) / abs(x['lo']):.2e} "
                      f"({x['refined_status']}, {x['refined_iterations']} iterations, {x['refined_seconds']:.1f}s; {x['adopted']})")
        print(json.dumps(checks, indent=1, default=float))
        return
    if not adopted:                 # e.g. on another processor, where no unit reproduces its log to SAME: the files and the record of
        print("Part B: no unit adopted (every unit held, above); nothing written", flush=True)   # the last run stay as they are
        return

    # ---- the logs
    record = []
    for k in logs:
        logs[k] = logs[k].drop(columns=["refined_seconds"], errors="ignore")
        for c in COLS_B:
            if c not in logs[k]:
                logs[k][c] = ""
    for u in adopted:
        info = results[u]["info"]
        targets = [(k, i) for k, dd in logs.items() for i in dd.index[dd.problem.isin(list(info))]]
        for k, i in targets:
            d = logs[k]
            lab = d.at[i, "problem"]
            x = info[lab]
            if d.at[i, "lower_bound_before"] == "":
                d.at[i, "lower_bound_before"], d.at[i, "upper_bound_before"] = d.at[i, "lower_bound"], d.at[i, "upper_bound"]
            lb0, ub0 = float(d.at[i, "lower_bound_before"]), float(d.at[i, "upper_bound_before"])
            d.at[i, "lower_bound"], d.at[i, "upper_bound"] = repr(x["lo"]), repr(x["hi"])
            d.at[i, "refined_objective"], d.at[i, "refined_status"] = repr(x["refined_objective"]), x["refined_status"]
            d.at[i, "refined_iterations"] = str(x["refined_iterations"])
            scs = pd.to_numeric(d.at[i, "second_objective"], errors="coerce") if "second_objective" in d else np.nan
            moved = "market at the refined planner's records" in x["adopted"]
            d.at[i, "refined_gap_rel"] = "" if (moved or not np.isfinite(scs)) else repr(float(abs(scs - x["refined_objective"]) / max(abs(x["refined_objective"]), 1e-12)))
            d.at[i, "refined_note"] = f"refine_unconfirmed.py, part B: adopted {x['adopted']}"
            record.append(dict(log=LOGS_B[k].relative_to(NRD).as_posix(), problem=lab, unit=str(u), lower_bound_before=lb0, upper_bound_before=ub0,
                               width_before=(ub0 - lb0) / abs(lb0), lower_bound_after=x["lo"], upper_bound_after=x["hi"],
                               width_after=(x["hi"] - x["lo"]) / abs(x["lo"]), refined_status=x["refined_status"],
                               refined_iterations=x["refined_iterations"], refined_seconds=x["refined_seconds"], adopted=x["adopted"],
                               refined_lower_bound=x["refined_lo"], refined_upper_bound=x["refined_hi"],
                               width_before_in_doubt_round=((x["hi_round1"] - x["lo_round1"]) / abs(x["lo_round1"])) if "round2" in x else np.nan,
                               in_doubt_round_adopted=(x["round2_adopted"] or "neither") if "round2" in x else "",
                               in_doubt_round_seconds=json.dumps(x.get("round2_seconds", {})) if "round2" in x else ""))
    for k, d in logs.items():
        if any(u for u in adopted for kk, _ in units[u]["rows"] if kk == k):
            backup(LOGS_B[k])
            d.to_csv(LOGS_B[k], index=False, lineterminator=_eol(LOGS_B[k]))

    # ---- the units' outputs
    touched = set()
    for u in adopted:
        r = results[u]
        if u[0] == "technology":
            raw4["out"][(u[1], u[2], u[3])]["cells"] = r["cells"]
            base = {k: v for k, v in raw4["out"][(u[1], u[2], u[3])].items() if k != "cells"}
            new = [dict(point=base["point"], Pi=base["Pi"], hours=base["hours"], a=base["a"], lam=base["lam"], k=base["k"], **x) for x in r["cells"]]
            backup(OUT / "technology_cells.csv")
            replace_rows(OUT / "technology_cells.csv", ["point", "a", "lam", "sigma"], new)
            touched |= {"technology_raw.pkl", "technology_cells.csv"}
        elif u[0] == "values":
            raw_i3["out"][i3_key(u[1])] = r["rows"]
            backup(OUT / "faster_writing.csv")
            replace_rows(OUT / "faster_writing.csv", ["continuation", "hours", "half_life", "mode", "theta_R", "c"], r["rows"])
            touched |= {"faster_writing_raw.pkl", "faster_writing.csv"}
        elif u[0] == "tools":
            VAR = {(0.5, 0.05): "reference", (0.25, 0.05): "half expert time", (0.5, 0.025): "half goods cost", (0.25, 0.025): "both halved"}
            PLANT = {12.0: "already short", 13.0: "reference plant"}
            new = [dict(x, plant=PLANT[x["hours"]], variant=VAR[(x["theta_R"], x["c"])]) for x in r["rows"]]
            backup(NRD / "extensions" / "tools" / "tools_cells.csv")
            replace_rows(NRD / "extensions" / "tools" / "tools_cells.csv", ["hours", "half_life", "theta_R", "c"], new)
            touched.add("tools_cells.csv")
        elif u[0] == "joint":
            k = raw_key(raw3, "joint", u)
            raw3["out"][k] = r["out"]
            x = r["out"]
            backup(OUT / "plants_joint.csv")
            replace_rows(OUT / "plants_joint.csv", ["S0", "s", "trunc", "ic"], [{c: v for c, v in x.items() if c not in ("Pi", "hours", "by_type")}])
            backup(OUT / "plants_joint_types.csv")
            replace_rows(OUT / "plants_joint_types.csv", ["S0", "s", "trunc", "ic", "Pi"], [dict(S0=x["S0"], s=x["s"], trunc=x["trunc"], ic=x["ic"], **t) for t in x["by_type"]])
            touched |= {"plants_raw.pkl", "plants_joint.csv", "plants_joint_types.csv", "plants_pooled.csv"}
        elif u[0] == "pooled":
            k = raw_key(raw3, "pooled", u)
            raw3["out"][k].update(r["out"])
            kp = [kk for kk in raw_pool["out"] if kk[0] == "pooled" and np.isclose(kk[1], _S0(u[1])) and kk[2] == u[2] and kk[3] == u[3] and kk[4] == u[4]]
            for kk in kp:
                raw_pool["out"][kk].update(r["out"])
            touched |= {"plants_raw.pkl", "plants_pooled.csv"} | ({"plants_pooled_run.pkl", "plants_pooled_run.csv"} if kp else set())
        else:
            recomputed, _ = timing_row(u, r["out"]["Va1"])
            backup(NRD / "runs" / "timing" / "timing.csv")
            replace_rows(NRD / "runs" / "timing" / "timing.csv", ["continuation", "hours", "variant"], [recomputed])
            cont, h, v = u[1], u[2], u[3]
            paths = [dict(continuation=cont, hours_base=h, variant=v, economy=p["economy"], year=p["year"], records_thousand=p["records_positions"] / 1e3,
                          teaching_hours_millions=p["teaching_hours"] / 1e6, preparation_hours_millions=p["preparation_hours"] / 1e6,
                          help_hours_millions=p["help_hours"] / 1e6, available_hours_millions=p["available_hours"] / 1e6,
                          mastery_pct_Q=p["mastery_pct_Q"]) for nm in r["out"] for p in r["out"][nm]["paths"]]
            backup(NRD / "runs" / "timing" / "hours_by_year.csv")
            replace_rows(NRD / "runs" / "timing" / "hours_by_year.csv", ["continuation", "hours_base", "variant", "economy", "year"], paths)
            touched |= {"timing.csv", "hours_by_year.csv"}
    if "technology_raw.pkl" in touched:
        backup(OUT / "technology_raw.pkl")
        pickle.dump(raw4, open(OUT / "technology_raw.pkl", "wb"))
    if "faster_writing_raw.pkl" in touched:
        backup(OUT / "faster_writing_raw.pkl")
        pickle.dump(raw_i3, open(OUT / "faster_writing_raw.pkl", "wb"))
    if "plants_raw.pkl" in touched:
        backup(OUT / "plants_raw.pkl")
        pickle.dump(raw3, open(OUT / "plants_raw.pkl", "wb"))
    if "plants_pooled_run.pkl" in touched:
        backup(OUT / "plants_pooled_run.pkl")
        pickle.dump(raw_pool, open(OUT / "plants_pooled_run.pkl", "wb"))
        new = [dict(raw_pool["out"][kk]) for kk in raw_pool["out"] if any(u[0] == "pooled" and np.isclose(kk[1], _S0(u[1])) and kk[2] == u[2]
                                                                              and kk[3] == u[3] and kk[4] == u[4] for u in adopted)]
        backup(OUT / "plants_pooled_run.csv")
        replace_rows(OUT / "plants_pooled_run.csv", ["S0", "s", "trunc", "ic"], new)
        # solve/full_coverage.py tables: its column pooled_G is G_pooled_own of plants_pooled_run.csv (truncated cases)
        b6 = NRD / "full_coverage" / "full_coverage.csv"
        if b6.exists():
            import plants
            full_cov = pd.read_csv(b6, float_precision="round_trip")
            rows_fc = []
            for x in new:
                if x["trunc"] != "truncated":
                    continue
                sector = next(k for k, v in plants.S0S.items() if np.isclose(v, x["S0"]))
                law = (full_cov.law == "chosen") if "law" in full_cov else np.ones(len(full_cov), bool)      # the rows of the benchmark
                hit = full_cov[(full_cov.sector == sector) & (full_cov.start == ("1/Psi" if x["ic"] == "cov" else "full coverage"))
                               & np.isclose(full_cov.s, x["s"]) & law]
                if len(hit) == 1:
                    rows_fc.append(dict(hit.iloc[0].to_dict(), pooled_G=float(x["G_pooled_own"])))
            if rows_fc:
                backup(b6)
                replace_rows(b6, ["sector", "start", "s"] + (["law"] if "law" in full_cov else []), rows_fc)
    if "plants_pooled.csv" in touched:                         # plants.main: the pooled rows merged with the joint G, D and share
        new = []
        for kk, x in raw3["out"].items():
            if kk[0] != "pooled" or not any(u[0] in ("pooled", "joint") and np.isclose(kk[1], _S0(u[1])) and kk[2] == u[2] and kk[3] == u[3]
                                            and kk[4] == u[4] for u in adopted):
                continue
            j = raw3["out"].get(("joint",) + tuple(kk[1:]))
            new.append(dict(x, G_joint=j["G"] if j else np.nan, D_joint=j["D"] if j else np.nan, share_joint=j["share_removed"] if j else np.nan))
        backup(OUT / "plants_pooled.csv")
        replace_rows(OUT / "plants_pooled.csv", ["S0", "s", "trunc", "ic"], new)
    if "tools_cells.csv" in touched:                          # solve/tools.py main, after the cells
        d = pd.read_csv(NRD / "extensions" / "tools" / "tools_cells.csv", float_precision="round_trip")
        s_ = pd.read_csv(OUT / "faster_writing.csv", float_precision="round_trip")
        s_ = s_[(s_.continuation == "stationary") & (s_["mode"] == "common")]
        key = ["hours", "half_life", "theta_R", "c"]
        m = d.merge(s_, on=key, suffixes=("", "_saved"))
        assert len(m) == len(d) == 24, (len(m), len(d))
        chk = m[key].copy()
        for col in ("cstar_months", "G", "D", "R", "share_removed"):
            chk[f"{col}_diff"] = (m[col] - m[f"{col}_saved"]).abs()
        backup(NRD / "extensions" / "tools" / "tools_check.csv")
        chk.to_csv(NRD / "extensions" / "tools" / "tools_check.csv", index=False, lineterminator=_eol(NRD / "extensions" / "tools" / "tools_check.csv"))
        VAR = {(0.5, 0.05): "reference", (0.25, 0.05): "half expert time", (0.5, 0.025): "half goods cost", (0.25, 0.025): "both halved"}
        PLANT = {12.0: "already short", 13.0: "reference plant"}
        T = []
        for h in (12.0, 13.0):
            for hl in (math.inf, 20.0, 10.0):
                row = dict(plant=PLANT[h], hours=h, half_life="nothing dates" if math.isinf(hl) else f"{hl:g} years")
                for (a, c), v in VAR.items():
                    x = d[(d.hours == h) & (d.half_life == hl) & np.isclose(d.theta_R, a) & np.isclose(d.c, c)].iloc[0]
                    row[f"cstar_months | {v}"] = x.cstar_months
                    row[f"share_removed | {v}"] = x.share_removed
                    row[f"G | {v}"] = x.G
                T.append(row)
        backup(NRD / "extensions" / "tools" / "tools.csv")
        pd.DataFrame(T).to_csv(NRD / "extensions" / "tools" / "tools.csv", index=False, lineterminator=_eol(NRD / "extensions" / "tools" / "tools.csv"))
    joint_cov = [u for u in adopted if u[0] == "joint" and u[3] == "truncated" and u[4] == "cov"]
    if joint_cov:                                             # solve/seven_types.py's summary: the joint economy's columns of the rows it feeds
        import plants
        S = pd.read_csv(NRD / "extensions" / "seven_types.csv", float_precision="round_trip")
        new = []
        for u in joint_cov:
            x = raw3["out"][raw_key(raw3, "joint", u)]
            nm = next(k for k, v in plants.S0S.items() if np.isclose(v, x["S0"]))
            row = S[(S.S0_source == nm) & np.isclose(S.s, x["s"])].iloc[0].to_dict()
            row.update(joint=float(x["G"]), joint_vs_seven_pct=100 * (float(x["G"]) / row["seven_one_at_a_time"] - 1),
                       share_removed_joint=float(x["share_removed"]))
            new.append(row)
        backup(NRD / "extensions" / "seven_types.csv")
        replace_rows(NRD / "extensions" / "seven_types.csv", ["S0_source", "s"], new)
    if "hours_by_year.csv" in touched:                         # timing.main, after the paths
        P6 = NRD / "runs" / "timing"
        Hy = pd.read_csv(P6 / "hours_by_year.csv", float_precision="round_trip")
        rec = Hy[(Hy.economy.isin(["Va0", "Va1"])) & (Hy.records_thousand > 1e-3)]
        backup(P6 / "records_by_year.csv")
        rec.to_csv(P6 / "records_by_year.csv", index=False, lineterminator=_eol(P6 / "records_by_year.csv"))
        Tb = pd.read_csv(P6 / "timing.csv", float_precision="round_trip")
        js = json.loads((P6 / "timing.json").read_text(encoding="utf-8"))
        js.update(max_identity_residual_clarabel=float(Tb.identity_residual_clarabel.max()),
                  max_identity_residual_cross_solver=float(Tb.identity_residual_cross_solver.max()),
                  max_identity_residual_cross_solver_rel=float(Tb.identity_residual_cross_solver_rel.max()))
        backup(P6 / "timing.json")
        (P6 / "timing.json").write_text(json.dumps(js, indent=1, default=str), encoding="utf-8")
    if adopted:
        import plants_extra
        plants_extra.immobility()

    # ---- record
    rec = pd.DataFrame(record).sort_values("width_before", ascending=False)
    rec.to_csv(OUT / "refine_unconfirmed_b.csv", index=False)
    summary = dict(units=len(units), rows=sum(len(e["rows"]) for e in units.values()), adopted=[str(u) for u in adopted],
                   held=[dict(unit=str(u), why=w) for u, w in held], not_run=[str(u) for u in skipped], hours_limit=hours, workers=workers,
                   settings=REFINED, seconds=round(time.time() - t0), unit_seconds_total=round(sum(r.get("seconds", 0) for r in results.values())),
                   widest_after=float(rec.width_after.max()) if len(rec) else None, checks=checks)
    (OUT / "refine_unconfirmed_b.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    print(f"Part B: rows {len(rec)}; widest bound before {rec.width_before.max() if len(rec) else float('nan'):.2e}, after "
          f"{summary['widest_after'] if summary['widest_after'] is not None else float('nan'):.2e}; {summary['seconds']}s "
          f"({summary['unit_seconds_total']}s of unit time)", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("a", "b", "both"), default="both", help="a: the solves with neither confirmation; b: every other wide bound; both: a and b")
    ap.add_argument("--hours", type=float, default=10.0, help="part B: machine time after which the remaining units stay as they are")
    ap.add_argument("--workers", type=int, default=8, help="part B: processes")
    ap.add_argument("--no-write", action="store_true", help="part B: solve and check only; write nothing in the package")
    ap.add_argument("--only", nargs="*", help="part B: the widest unit of each of these families only (technology values joint pooled timing)")
    ap.add_argument("--record", help="part B with --no-write: write the checks and bounds to this JSON file")
    args = ap.parse_args()
    if args.part in ("a", "both"):
        main()
    if args.part in ("b", "both"):
        main_b(args.hours, args.workers, write=not args.no_write, only=args.only, record=args.record)
