"""The benchmark's cells: the four plants (12 to 13.5 hours spared) under both continuations, the market and the
policies, retention schedules and the sensitivity cells. Writes results/benchmark/out/headline_raw.pkl and its log.

    python solve/headline.py --part a [--workers N]
"""
import argparse
import json
import time

import bench
from bench import np, pd, replace
import jobpool
import jobs
import annual
import relay
from mentoring_model import japan_entrants, replace as mreplace, solve_one, ce_gain, ce_loss
import relay_numbers as mp
from relay_work import nd_planner, cutoffs
from common import SDesign

OLD = bench.PKG / "results" / "runs"
END = bench.END
SCHED = (12.0, 12.5, 13.0, 13.5)


def jobs_run(tasks, workers, label):
    out, log, fails = jobpool.pool(dispatch, tasks, workers, label)
    assert not fails, fails[:2]
    return out, log


def dispatch(task):
    kind = task[0]
    if kind == "price":
        return jobs.dispatch(task)
    if kind == "pair":
        return jobs.pair_job(task[1:])
    if kind == "market":
        return jobs.market_job(task[1:])
    if kind == "rel":
        return rel_job(task)
    raise ValueError(kind)


def rel_job(task):
    _, key, T_extra, nbar = task
    N = japan_entrants(T_extra, nbar=nbar)
    kap = mp.KAP_EXACT["J"]
    e0 = mp.econ(N, mp.E_imposed(N, 1.0))
    eS = mp.econ(N, mp.E_imposed(N, kap))
    V1 = solve_one(e0, records=False)
    V0 = solve_one(eS, records=False)
    Vc = {c: solve_one(mreplace(eS, c=c)) for c in mp.CS}
    Wd = V0["disc"]
    P = nd_planner(eS)
    base = P.solve(0.0, False)
    dual, primal = P.cutoff(base["grad0"], base["lam"])
    cb = cutoffs(eS)
    rows = dict(T=len(N), cstar_lp=dual, cstar_lp_primal=primal, cstar_plain=cb["plain"], cstar_gain=cb["gain"],
                lp_gap=cb["lp_gap"], D_loss=ce_loss(V1["W"], V0["W"], Wd),
                recover={c: (Vc[c]["W"] - V0["W"]) / (V1["W"] - V0["W"]) for c in mp.CS},
                gain={c: ce_gain(Vc[c]["W"], V0["W"], Wd) for c in mp.CS}, status=V0["status"],
                nbar=nbar)
    return key, rows, []


def part_c(workers):
    rows = []
    specs = [("contract", 12, 1.2015949, T) for T in (10, 12, 14, 18, 22, 30)]
    specs += [("fixed", T - 6, 1.0, T) for T in (8, 10, 12, 14, 18, 22, 30)]
    tasks = []
    for name, _, nbar, T in specs:
        extra = T - 6 if name == "fixed" else T - 6
        nb = mp.econ and __import__("mentoring_model").NBAR if name == "contract" else 1.0
        tasks.append(("rel", (name, T), extra, nb))
    out, _ = jobs_run(tasks, workers, "headline_relay relay")
    for (name, T), r in sorted(out.items()):
        rows.append(dict(case=name, T=T, cstar=r["cstar_lp"], cstar_primal=r["cstar_lp_primal"], cstar_bisection_plain=r["cstar_plain"],
                         cstar_bisection_gain=r["cstar_gain"], loss_pct=r["D_loss"], recovered_share_c005=100 * r["recover"][0.05],
                         recovered_share_c020=100 * r["recover"][0.20], recovered_share_c050=100 * r["recover"][0.50],
                         gain_c005=r["gain"][0.05], gain_c020=r["gain"][0.20], gain_c050=r["gain"][0.50], status=r["status"], nbar=r["nbar"]))
    df = pd.DataFrame(rows).sort_values(["case", "T"])
    df.to_csv(bench.OUT / "headline_relay.csv", index=False)
    print(df[["case", "T", "cstar", "cstar_bisection_plain", "loss_pct", "recovered_share_c005", "gain_c005"]].to_string())


def timing_E1(h, cont):
    prof = annual.profile_continued("Manufacturing", END, cont).loc[:END - 1]
    years = prof.index.to_numpy()
    base = np.full(len(years), h)
    early = years <= 2034
    return dict(a=base + 8.0, b=base + 8.0 * early, c=base + 8.0 * (~early))


def p_half(hours=13.0, tol=1e-10):
    def wage(p):
        P, _, _ = jobs.build(replace(bench.nd("stationary"), p=p), hours)
        return float(P.solve(0.0, False)["trace"]["F_L"][0]), P.ell
    w1, ell = wage(1.0)
    target, p = 0.5 * (1.0 - ell * w1), 1.0
    for _ in range(20):
        new = ell * wage(p)[0] + target
        if abs(new - p) < tol:
            p = new
            break
        p = new
    w, _ = wage(p)
    return p, dict(p=p, wage_ref=w1, wage=w, value_ref=1.0 - ell * w1, value=p - ell * w, ratio=(p - ell * w) / (1.0 - ell * w1))


def mu_ratio(rule):
    path = annual.profile_continued("Manufacturing", END, "stationary").loc[:END - 1]
    m = annual.handoff_rate(0.5, path.exposure.to_numpy(), path.W.to_numpy(), rule)
    return float(m[0] / (0.5 * path.exposure.iloc[0]))


def part_a(workers):
    t0 = time.time()
    ref = bench.nd("stationary")
    T, meta = [], {}
    if bench.LAW == "stockflow":
        ph, meta["pi_half"] = p_half()
        print("p_half", meta["pi_half"], flush=True)
        for h in SCHED:
            T.append(("pair", ("headline_contracting", h), bench.nd("contracting"), h, 20.0, dict(phase="headline", paths=True)))
        for h in (13.0, 12.0):
            T.append(("pair", ("sensitivity", "pi_half", h), replace(ref, p=ph), h, 20.0, dict(phase="headline")))
            for rule in (("f_net", "minus_g") if annual.CLOSURE == "random" else ()):
                k = mu_ratio(rule)
                meta[f"mu_ratio_{rule}"] = k
                d = SDesign(continuation="stationary", end=END, mu_rule=rule)
                T.append(("pair", ("sensitivity", f"mu_{rule}", h), d, h * k, 20.0 * k, dict(phase="headline")))
    for h in SCHED:
        T.append(("pair", ("headline", h), ref, h, 20.0, dict(phase="headline", paths=True)))
        T.append(("price", ("price", h), ref, h, 20.0, "headline"))
    for h in (13.0, 12.0):
        cstar_ref = None
        for case in ("reference", "in_window"):
            pass
        T.append(("market", ("policy_reference", h), replace(ref, a=0.5, c=0.05), h, (0.5, 0.75, 0.25),
                  dict(phase="headline", extensions={"half": 0.5 * (h + 20.0), "whole": 20.0}, ext_sigmas=(0.5,))))
    for h in (13.0, 12.0):
        for v, E1 in timing_E1(h, "stationary").items():
            T.append(("pair", ("retention", h, v), ref, h, E1, dict(phase="headline", cut=False)))
    for h in (13.0, 12.0):
        cases = {"output_075": dict(p=.75), "output_125": dict(p=1.25), "learner_900": dict(tau=1 / 30), "learner_450": dict(tau=1 / 60),
                 "reuse_1": dict(a=2, c=.20), "reuse_2": dict(a=1, c=.10), "supplement_50": dict(phi=.5), "fixed_composition": dict(fixed=True)}
        for name, ch in cases.items():
            T.append(("pair", ("sensitivity", name, h), replace(ref, **ch), h, 20.0, dict(phase="headline")))
        for f in (0.25, 0.75):
            k = f / 0.5
            T.append(("pair", ("sensitivity", f"f_{f}", h), replace(ref, f=f), h * k, 20.0 * k, dict(phase="headline")))
        for hl in (50, 20):
            T.append(("pair", ("sensitivity", f"half_{hl}", h), bench.XDesign(continuation="stationary", end=END, half=hl), h, 20.0, dict(phase="headline")))
        T.append(("pair", ("sensitivity", "block_count", h), replace(ref, step=5, count=True), h, 20.0, dict(phase="headline")))
        T.append(("pair", ("sensitivity", "horizon_2069", h), bench.NDesign(continuation="none", end=2070), h, 20.0, dict(phase="headline")))
    out, log = jobs_run(T, workers, "headline")
    if meta:
        out["meta"] = meta
    jobpool.save_log(bench.OUT / "headline_solver_log.csv", log)
    import pickle
    with open(bench.OUT / "headline_raw.pkl", "wb") as fh:
        pickle.dump(out, fh)
    T2 = []
    for h in (13.0, 12.0):
        cs = out[("headline", h)]["cut"]["lp_dual"]
        T2.append(("market", ("policy_window", h), replace(ref, a=0.5, c=0.75 * cs), h, (0.5,),
                   dict(phase="headline", extensions={"half": 0.5 * (h + 20.0), "whole": 20.0}, ext_sigmas=(0.5,))))
    out2, log2 = jobs_run(T2, workers, "headline-window")
    out.update(out2)
    jobpool.save_log(bench.OUT / "headline_price_solver_log.csv", log2)
    with open(bench.OUT / "headline_raw.pkl", "wb") as fh:
        pickle.dump(out, fh)
    print("part a", time.time() - t0, flush=True)


def part_b(workers):
    T = []
    for last in (2100, 2125, 2150, 2200, 2299):
        for h in (13.0, 12.0):
            T.append(("pair", ("hz", last, h), replace(bench.nd("stationary"), end=last + 1), h, 20.0, dict(phase="headline_horizon")))
    out, log = jobs_run(T, workers, "headline_horizon")
    jobpool.save_log(bench.OUT / "headline_horizon_solver_log.csv", log)
    import pickle
    pickle.dump(out, open(bench.OUT / "headline_horizon_raw.pkl", "wb"))
    rows = []
    for (_, last, h), r in out.items():
        W = r["weight"]
        V = {k: dict(lo=r[k]["lo"], hi=r[k]["hi"]) for k in ("V00", "Va0", "V01", "Va1")}
        D, G0, G1, Rg = (jobs.gain(V[x], V[y], W) for x, y in (("V01", "V00"), ("Va0", "V00"), ("Va1", "V01"), ("Va1", "Va0")))
        rows.append(dict(last_year=last, hours=h, cstar=r["cut"]["lp_dual"], cstar_bisection=r["cut"]["bisection"],
                         G=G0["ce"], D=D["ce"], R=Rg["ce"], share=100 * (G0["value"] - G1["value"]) / D["value"], T=r["T"],
                         identity_cross_solver=abs((r["Va1"]["scs_obj"] - r["Va0"]["scs_obj"]) - ((r["V01"]["obj"] - r["V00"]["obj"]) - (r["Va0"]["obj"] - r["V00"]["obj"]) + (r["Va1"]["obj"] - r["V01"]["obj"]))),
                         status="|".join(r[k]["status"] for k in V)))
    df = pd.DataFrame(rows).sort_values(["hours", "last_year"])
    df.to_csv(bench.OUT / "headline_horizon.csv", index=False)
    s3 = lambda x: f"{x:.3g}"
    ok = {}
    for h, g in df.groupby("hours"):
        ref = g[g.last_year == 2299].iloc[0]
        for _, r in g.iterrows():
            ok[(r.last_year, h)] = all(s3(r[k]) == s3(ref[k]) for k in ("cstar", "G", "share"))
    df["agrees_3sf"] = [ok[(r.last_year, r.hours)] for r in df.itertuples()]
    df.to_csv(bench.OUT / "headline_horizon.csv", index=False)
    print(df.to_string())


ap = argparse.ArgumentParser()
ap.add_argument("--workers", type=int, default=5)
ap.add_argument("--part", default="all")
if __name__ == "__main__":
    A = ap.parse_args()
    bench.OUT.mkdir(parents=True, exist_ok=True)
    if A.part in ("c", "all"):
        part_c(A.workers)
    if A.part in ("b", "all"):
        part_b(A.workers)
    if A.part in ("a", "all"):
        part_a(A.workers)
