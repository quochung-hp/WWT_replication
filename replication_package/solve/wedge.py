"""The market: records made by a firm that keeps the share sigma of the value of what they teach.
"""
from __future__ import annotations

import bench
from bench import np
from xplanner import XP


def wedge_eq(X, c, sigma, training_tax=False, with_records=True, tol=1e-9, max_iter=40):
    t = X.t
    sf = getattr(X, "law", "capacity") == "stockflow"
    reb, tq = np.zeros(t), np.zeros(t)
    damp, last, trail = 0.0, np.inf, []
    for it in range(1, max_iter + 1):
        res = (with_tq_hand(X, tq) if sf else with_tq(X, tq)).solve(c / sigma if with_records else 0.0, with_records, rebate=reb)
        tr = res["trace"]
        base = tr["handoff_mastery"] if sf else tr["q"]
        reb_imp = tq * base + ((1 / sigma - 1) * c * res["rec_units"] if with_records else 0.0)
        tq_imp = (((1 - sigma) / sigma) * (1.0 if sf else X.m) * (X.g + X.tau * tr["F_L"])) if training_tax else np.zeros(t)
        delta = max(float(np.max(np.abs(reb_imp - reb))), float(np.max(np.abs(tq_imp - tq))))
        trail.append(delta)
        if delta < tol:
            break
        if delta > 0.9 * last:
            damp = min(0.9, damp + 0.25)
        last = delta
        reb = damp * reb + (1 - damp) * reb_imp
        tq = damp * tq + (1 - damp) * tq_imp
    C_true = tr["C"] + tq * base - reb + ((c / sigma - c) * res["rec_units"] if with_records else 0.0)
    value = float(X.weight @ np.log(C_true / (X.s * X.W)))
    return dict(res=res, r=tr["r"].copy(), iters=it, delta=delta, converged=bool(delta < tol), tq=tq, rebate=reb, trail=trail,
                value=value, point=dict(lo=value, hi=value), charge_basis="handoff" if sf else "position")


def with_tq(X, tq):
    Y = object.__new__(XP)
    Y.__dict__.update(X.__dict__)
    Y.tq = np.asarray(tq, float)
    return Y


def with_tq_hand(X, tq_hand):
    Y = object.__new__(XP)
    Y.__dict__.update(X.__dict__)
    Y.tq_hand = np.asarray(tq_hand, float)
    return Y


def with_charge(X, charge):
    return with_tq_hand(X, charge) if getattr(X, "law", "capacity") == "stockflow" else with_tq(X, charge)
