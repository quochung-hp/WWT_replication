"""The relay on the general solver: cutoffs and welfare of the relay economies (run by solve/idle_relay.py).
"""
from __future__ import annotations

import argparse
import time

from common import RESULTS, write_csv, LOG_FIELDS
import relay_work as rw
import relay_numbers as mp
from mentoring_model import replace

OUT = RESULTS / "relay"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    A = ap.parse_args()
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    N = mp.path("exact")
    k = mp.KAP_EXACT
    CS, SIG = mp.CS, mp.SIG
    clo = CS[0]
    rows3 = mp.relay_rows("exact")
    R3 = {key: e for key, _, e in rows3 if e is not None}
    EJ, E1 = R3["survey"].E, R3["nobot"].E
    Eh = mp.E_imposed(N, (1 + k["J"]) / 2)
    half = mp.econ(N, Eh)
    acct = {"x05": (mp.econ(N, EJ, xi=0.05), mp.econ(N, E1, xi=0.05)),
            "x10": (mp.econ(N, EJ, xi=0.10), mp.econ(N, E1, xi=0.10)),
            "m1J": (mp.econ(N, mp.E_cohort(N, k["J"])), mp.econ(N, mp.E_cohort(N, 1.0))),
            "m2J": (mp.econ(N, None, m2=k["J"]), mp.econ(N, None, m2=1.0)),
            "m1E": (mp.econ(N, mp.E_cohort(N, 0.8)), mp.econ(N, mp.E_cohort(N, 1.0))),
            "m2E": (mp.econ(N, None, m2=0.8), mp.econ(N, None, m2=1.0))}

    T = []

    def S(key, e, c=None):
        is_m2 = e.m2 is not None
        T.append((key, "direct" if is_m2 else "solve", (e if c is None else replace(e, c=c), c is not None)))

    def CUT(key, e):
        T.append((key, "directcut" if e.m2 is not None else "cut", (e,)))
    for key, e in R3.items():
        S(("row0", key), e)
        CUT(("cut", key), e)
        for c in CS:
            S(("row", key, c), e, c)
    S(("half0",), half)
    for c in CS:
        S(("halfrec", c), half, c)
        T.append((("mkthalf", c), "mkt", (half, c, SIG)))
        for s_ in (0.5, 0.75):
            T.append((("mkt", s_, c), "mkt", (R3["survey"], c, s_)))
    for key, (a, ref) in acct.items():
        S(("acc0", key), a); S(("accref0", key), ref)
        CUT(("acccut", key), a); CUT(("accrefcut", key), ref)
        for c in CS:
            S(("acc", key, c), a, c); S(("accref", key, c), ref, c)
    for xi in (0.05, 0.10):
        S(("acchalf", xi), mp.econ(N, Eh, xi=xi))
    for extra in (1, 2, 4, 8, 12, 16):
        Nn = mp.path("exact", extra)
        for tag, E_ in (("pool", mp.E_cohort(Nn, k["J"])), ("c8", mp.E_cohort(Nn, 0.8)), ("sj", mp.E_imposed(Nn, k["J"]))):
            S(("conv0", extra, tag), mp.econ(Nn, E_)); S(("conv", extra, tag), mp.econ(Nn, E_), clo)
        CUT(("convcut", extra), mp.econ(Nn, mp.E_imposed(Nn, k["J"])))
    for nb in (1.10, 1.0):
        Nn = mp.path("exact", mp.EXTRA, nbar=nb)
        for tag, E_ in (("pool", mp.E_cohort(Nn, k["J"])), ("c8", mp.E_cohort(Nn, 0.8)), ("sj", mp.E_imposed(Nn, k["J"]))):
            S(("sens0", nb, tag), mp.econ(Nn, E_)); S(("sens", nb, tag), mp.econ(Nn, E_), clo)
    Np = mp.path("exact", pad=True)
    for tag, E_ in (("pool", mp.E_cohort(Np, k["J"])), ("c8", mp.E_cohort(Np, 0.8)), ("sj", mp.E_imposed(Np, k["J"]))):
        S(("pad0", tag), mp.econ(Np, E_)); S(("pad", tag), mp.econ(Np, E_), clo)
    T = list({t[0]: t for t in T}.values())
    R, LOG = rw.run_pool(T, A.workers, "relay, solves and cutoffs")

    cJ = R[("cut", "survey")]["plain"]
    costs = (0.05, 0.3 * cJ, 0.7 * cJ)
    TB = [(("dur", name, i), "solve", (replace(R3[name], c=c), True)) for name in ("survey", "base") for i, c in enumerate(costs)]
    RB, LB = rw.run_pool(TB, A.workers, "relay, records that never date")
    R.update(RB)
    LOG.extend(LB)

    wrows = []
    for key, res in R.items():
        if "W" in res:
            wrows.append(dict(key=str(key), W=res["W"], W_direct_solver=res.get("W_direct", res["W"]),
                              gap=abs(res["W"] - res.get("W_direct", res["W"])),
                              solver="general" if "W_direct" in res else "solve_one (M2)"))
    write_csv(OUT / "relay_welfare.csv", wrows)
    crows = []
    for key, res in R.items():
        if "direct_plain" in res:
            crows.append(dict(key=str(key), lp_dual=res.get("lp_dual"), lp_primal=res.get("lp_primal"), plain=res.get("plain"),
                              gain=res.get("gain", res.get("direct_gain")), direct_plain=res["direct_plain"],
                              lp_vs_gain=abs(res["lp_dual"] - res["gain"]) if "lp_dual" in res else None,
                              plain_vs_direct=abs(res["plain"] - res["direct_plain"]) if "plain" in res else None,
                              plain_vs_gain=abs(res["plain"] - res["gain"]) if "plain" in res else None,
                              bracket_eps=res.get("bracket_eps"), below_gain=res.get("below_gain"),
                              below_max_record=res.get("below_max_record"), below_certified_gain=res.get("below_certified_gain"),
                              above_max_record=res.get("above_max_record"), above_gain=res.get("above_gain"),
                              bracket_ok=res.get("bracket_ok")))
    write_csv(OUT / "relay_cutoffs.csv", crows)
    write_csv(OUT / "solver_log.csv", LOG, LOG_FIELDS)
    print(f"relay: {len(LOG)} problems, {len(wrows)} economies, {len(crows)} cutoffs, {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
