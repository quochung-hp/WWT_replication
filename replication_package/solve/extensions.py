"""Further computations of the benchmark: f* at fixed and scaled capacity, obsolescence, the market window,
break-even half-lives by preparation time, user cost, documentation readings, the map of cutoffs, the cost reading,
trainees who cannot pay, and the market's fixed point (results/benchmark/out/).

    python solve/extensions.py PART [PART ...] [--workers N]
"""
import argparse
import itertools
import math
import pickle

import bench
from bench import np, pd, replace
import fast as F
import jobpool
import pressure as e2
import plants as e3

OUT, REQ, CE = bench.OUT, F.REQ, F.ce
CONT = "stationary"


def logs():
    x = list(F.LOG)
    F.LOG.clear()
    return x


def save(part, rows, log, name=None):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(OUT / f"{name or part}.csv", index=False)
    if log is not None:
        pd.DataFrame(log).to_csv(OUT / f"{name or part}_solver_log.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"== {name or part}\n" + df.to_string(max_rows=80), flush=True)
    if log:
        L = pd.DataFrame(log)
        print(f"   solves {len(L)}: CLARABEL {L.status.value_counts().to_dict()}, SCS {L.second_status.value_counts().to_dict()}, largest relative gap {L.gap_rel.max():.1e}, flagged {int((L.flag != '').sum())}", flush=True)


def run(fn, tasks, workers, label):
    out, log, fails = jobpool.pool(fn, tasks, workers, label)
    return out, log, fails


import fstar_runs as p4

p4.nd = lambda f=0.5, chi=0.5: replace(bench.NDesign(continuation=CONT, end=bench.END), f=f, chi=chi)


def fstar_job(task):
    key, h, mode, chi = task
    _, r, _ = p4.fstar_job((key, h, mode, chi))
    return key, r, []


def fstar(w):
    out, _, _ = run(fstar_job, [((h, m, c), h, m, c) for h in (13.0, 12.0) for m in ("fixed", "scaled") for c in (0.5, 0.0)], w, "verify fstar")
    rows, curve = [], []
    for (h, m, chi), r in out.items():
        for (a, lam), x in r["res"].items():
            rows.append(dict(hours=h, capacity=m, xi=chi, thR_theta=a, lam=lam, k=a / lam, fstar=x.get("fstar"), note=x.get("note", ""), switches=x["switches"], check_above_lp=x.get("check_above_lp"),
                             check_above_bisection=x.get("check_above_bisection"), check_below_lp=x.get("check_below_lp"), check_below_gain=x.get("check_below_gain_at_c1e6")))
            curve += [dict(hours=h, capacity=m, xi=chi, thR_theta=a, lam=lam, f=f, cstar=v) for f, v in zip(r["grid"], x["curve"])]
    pd.DataFrame(curve).to_csv(OUT / "fstar_curves.csv", index=False)
    save("fstar", pd.DataFrame(rows).sort_values(["capacity", "xi", "thR_theta", "lam", "hours"]), None)


def cross_job(task):
    key, h, mode, xi, a, lam, lo, hi, up = task
    while hi - lo > 1e-4:
        mid = 0.5 * (lo + hi)
        p = p4.cstars(h, mid, mode, xi, [(a, lam)])[(a, lam)] > p4.CPOS
        lo, hi = (lo, mid) if p == up else (mid, hi)
    return key, dict(hours=h, capacity=mode, xi=xi, thR_theta=a, lam=lam, crossing=0.5 * (lo + hi), direction="positive" if up else "zero"), []


def fstar_cross(w):
    C, tasks = pd.read_csv(OUT / "fstar_curves.csv"), []
    for (h, m, xi, a, lam), g in C.groupby(["hours", "capacity", "xi", "thR_theta", "lam"]):
        g = g.sort_values("f")
        p, f = (g.cstar > p4.CPOS).to_numpy(), g.f.to_numpy()
        tasks += [((h, m, xi, a, lam, i), h, m, xi, a, lam, float(f[i]), float(f[i + 1]), bool(p[i + 1])) for i in np.flatnonzero(p[1:] != p[:-1]) if np.sum(p[1:] != p[:-1]) >= 2]
    out, _, _ = run(cross_job, tasks, w, "verify fstar_cross")
    save("fstar_cross", list(out.values()), None)


def obsolescence_job(task):
    import lpcheck
    import annual_design as an
    key, h, half = task
    d = 2 ** (-1 / half)
    o, R = F.four(f"obsolescence|{h:g}|{half:g}|obsolescence", h, half=half)
    x, Rx = F.four(f"obsolescence|{h:g}|{half:g}|discounting", h, disc=d)
    c1, c2 = F.cutoff_lp(R["V00"], h, half=half), F.cutoff_lp(Rx["V00"], h)
    b1, b2 = F.bisect_c(h, c1, half=half), F.bisect_c(h, c2, disc=d)
    Pn, _, _ = an.build(bench.nd(CONT), h)
    base = Pn.solve(0.0, False)
    pi, kap = float(Pn.gradients(base["lam"], base["trace"]["F_L"])[0][0] / base["lam"][0]), float(Pn.s * base["trace"]["F_L"][0] * Pn.k[0])
    Po, _, _ = an.build(bench.XDesign(continuation=CONT, end=bench.END, half=half), h)
    fx = {}
    sf = getattr(Pn, "law", "capacity") == "stockflow"
    if sf:
        import sys
        sys.path.insert(0, str(bench.PKG / "stockflow"))
        from fixedprice import FixedSF
        bsucc = float(Pn.successor_cost(base["lam"], base["trace"]["F_L"])[0] / base["lam"][0])
    for tag, B, P, dK, nu in (("obs", 0.97, Po, Po.dK, Po.nu), ("disc", 0.97 * d, Pn, 0.0, np.zeros(Pn.t))):
        Lam = B ** np.arange(Pn.t)
        if sf:
            fx[tag] = FixedSF(Pn.t, P.m, P.E, pi * Lam, bsucc * Lam, Lam, P.cover, 2 * P.cover, P.U0, theta=1.0, thR=0.5, lam=1.0, kappa=kap * Lam,
                              nu=nu, dK=dK).cstar_lp()[0]
        else:
            fx[tag] = lpcheck.Fixed(Pn.t, pi * Lam, Lam, kap * Lam, P.m, P.E, P.cover, P.U0, nu, 0.5, 1.0, dK, 0.0, 0.0, 0.0).cstar_lp()[0]
    return key, dict(half_life=half, hours=h, cstar_obs=c1, cstar_obs_bisection=b1, cstar_disc=c2, cstar_disc_bisection=b2, share_obs=o["share"], share_disc=x["share"], fixed_obs=fx["obs"], fixed_disc=fx["disc"],
                     raise_pct=100 * (c2 / c1 - 1), identity=max(o["identity_cross_solver"], x["identity_cross_solver"])), logs()


def obsolescence(w):
    out, log, _ = run(obsolescence_job, [((hl, h), h, hl) for hl in (50.0, 20.0) for h in (13.0, 12.0)], w, "verify obsolescence")
    save("obsolescence", pd.DataFrame(list(out.values())).sort_values(["half_life", "hours"], ascending=False), log)


def window_job(task):
    key, h, m = task
    b = F.solve2(f"window|{h:g}|{m}", h, 0.0, False)
    c = F.cutoff_lp(b, h, a=2 / m)
    return key, dict(hours=h, m=m, cstar=c, bisection=F.bisect_c(h, c, a=2 / m), cost=0.20 / m), logs()


def window(w):
    out, log, _ = run(window_job, [((h, m), h, m) for h in (13.0, 12.0) for m in (1, 2, 3, 4, 6, 8)], w, "verify window")
    save("window", pd.DataFrame(list(out.values())).sort_values(["hours", "m"], ascending=[False, True]), log)


def fstar_trainees_job(task):
    key, h, v = task
    W, M, ex, pop = F.demography(CONT)
    yrs = np.arange(2025, 2300)
    early, dd = yrs <= 2034, 0.97 ** np.arange(len(W))
    x = 8 * np.sum(dd[early] * M[early]) / np.sum(dd * M)
    E1 = {"a": np.full(len(W), h + 8.0), "b": h + 8.0 * early, "c": h + 8.0 * (~early), "d": np.full(len(W), h + x)}[v]
    R = {n: F.solve2(f"fstar_trainees|{h:g}|{v}|{n}", hh, 0.05 if rec else 0.0, rec) for n, hh, rec in (("V00", h, False), ("Va0", h, True), ("V01", E1, False), ("Va1", E1, True))}
    Wt, g = R["V00"]["W"], lambda p, q: CE(R[p]["V"] - R[q]["V"], R["V00"]["W"])
    r0, r1 = (R[n]["r"] * pop / 1e3 for n in ("Va0", "Va1"))
    z = (R["Va1"]["V2"] - R["Va0"]["V2"]) - ((R["V01"]["V"] - R["V00"]["V"]) - (R["Va0"]["V"] - R["V00"]["V"]) + (R["Va1"]["V"] - R["V01"]["V"]))
    return key, dict(hours=h, variant=v, spread_hours=x, G_E=g("Va0", "V00"), G_E1=g("Va1", "V01"), D=g("V01", "V00"), R=g("Va1", "Va0"), records_E=r0.sum(), records_E1=r1.sum(),
                     records_E1_2034=r1[9], records_E1_2033=r1[8], records_E_2025_34_pct=100 * r0[:10].sum() / r0.sum(), covers=bool(np.all(np.asarray(E1) * M / F.THETA >= 0.5 * ex * F.SHARE * W - 1e-12)), identity=abs(z)), logs()


def fstar_trainees(w):
    out, log, _ = run(fstar_trainees_job, [((h, v), h, v) for h in (12.0, 12.5, 13.0, 13.5) for v in "abcd"], w, "verify fstar_trainees")
    save("fstar_trainees", pd.DataFrame(list(out.values())).sort_values(["hours", "variant"]), log)


class Cut:

    def __init__(self, hours, variant, k, U0=1.0):
        self.h, self.v, self.k, self.U0, self.c = hours, variant, k, U0, {}
        self.base = F.solve(hours, 0.0, False, U0=U0) if variant == "upkeep" else None

    def __call__(self, half):
        if half not in self.c:
            kw = dict(a=self.k, U0=self.U0)
            if np.isinf(half):
                b = self.base or F.solve(self.h, 0.0, False, U0=self.U0)
                self.c[half] = F.cutoff_lp(b, self.h, **kw)
            elif self.v == "upkeep":
                self.c[half] = F.cutoff_lp(self.base, self.h, upkeep=F.delta(half), **kw)
            else:
                self.c[half] = F.cutoff_lp(F.solve(self.h, 0.0, False, U0=self.U0, half=half), self.h, half=half, **kw)
        return self.c[half]

    def breakeven(self, target, lo=0.2, hi=5000.0, rel=1e-4):
        if self(np.inf) <= target * (1 + 1e-9):
            return np.inf
        if self(lo) > target:
            return lo
        if self(hi) <= target:
            return np.inf
        while hi / lo > 1 + rel:
            m = math.sqrt(lo * hi)
            lo, hi = (lo, m) if self(m) > target else (m, hi)
        return math.sqrt(lo * hi)


def kw_half(variant, half):
    return {} if np.isinf(half) else (dict(upkeep=F.delta(half)) if variant == "upkeep" else dict(half=half))


def straddle(label, hours, cost, variant, k, half, U0=1.0, eps=0.01):
    o = []
    for f in (1 - eps, 1 + eps):
        x = F.solve2(f"{label}|{f}", hours, cost, True, a=k, U0=U0, **kw_half(variant, half * f))
        o.append(float(x["r"][:-1].max()))
    return o


def breakeven_k_job(task):
    key, variant, h, k, c, who = task
    C = Cut(h, variant, k)
    f = 1.0 if who == "planner" else 2.0
    be = C.breakeven(c * f)
    s = straddle(f"breakeven_k|{key}", h, c * f, variant, k, be) if np.isfinite(be) and be > 0.21 else [np.nan, np.nan]
    return key, dict(variant=variant, hours=h, k=k, cost=c, months=180 * c, who=who, breakeven=be, records_1pct_below=s[0], records_1pct_above=s[1]), logs()


def breakeven_k(w):
    jobs = [(v, h, k, 0.05, p) for v in ("upkeep", "common") for h in (12.0, 13.0) for k in (0.5, 0.25, 0.125) for p in ("planner", "market")]
    jobs += [(v, h, 0.5, 42 / 180, p) for v in ("upkeep", "common") for h in (12.0, 13.0) for p in ("planner", "market")]
    out, log, _ = run(breakeven_k_job, [(j, *j) for j in jobs], w, "verify breakeven_k")
    save("breakeven_k", pd.DataFrame(list(out.values())).sort_values(["variant", "hours", "cost", "k", "who"]), log)


PIS = sorted({p for p in e2.grid() if 0.8935 < p <= 2.0} | {0.8936, 0.8942, 0.897, 0.903, 0.9065, 0.908, 0.9095, 0.9999} | {1.1, 1.14, 1.18, 1.35, 1.45, 1.55, 1.7, 1.9, 2.0})
X5 = (1.004, 1.015, 1.04, 1.08, 1.15, 1.25, 1.45, 1.8, 2.5, 4.0, 8.0, 25.0, 100.0)
SIG5 = (0.5, 0.25)


WELFARE_COLS = ["problem", "status", "objective", "iterations", "primal_dual_gap", "retry_at_1e-9", "lower_bound", "upper_bound"]
WLOG = {}
_RAW = []


def _keep_raw():
    from cvxpy.reductions.solvers.conic_solvers import clarabel_conif as conif
    if getattr(conif.CLARABEL.solve_via_data, "keeps_raw", False):
        return

    def kept(self, *a, _orig=conif.CLARABEL.solve_via_data, **kw):
        _RAW.append(None)
        _RAW[-1] = res = _orig(self, *a, **kw)
        return res
    kept.keeps_raw = True
    conif.CLARABEL.solve_via_data = kept


def wsolve(label, *args, **kw):
    _keep_raw()
    _RAW.clear()
    x = F.solve(*args, **kw)
    if label not in WLOG:
        s, V0 = _RAW[-1], float(x["V"])
        lo, hi = V0, V0 + abs(float(s.obj_val) - float(s.obj_val_dual))
        WLOG[label] = {"problem": label, "status": str(x["status"]), "objective": repr(V0), "iterations": str(int(s.iterations)),
                       "primal_dual_gap": repr(hi - lo), "retry_at_1e-9": "yes" if len(_RAW) > 1 else "", "lower_bound": repr(lo),
                       "upper_bound": repr(hi)}
    return x


def documentation_values(Pi, variant, k, be):
    h, U0 = REQ / Pi, min(1.0, 1 / Pi)
    kw = dict(a=k, U0=U0)
    pre = f"welfare|Pi={float(Pi)!r}"
    tag = f"{pre}|{variant}|k={float(k)!r}"
    b0, b1 = wsolve(f"{pre}|no records", h, 0.0, False, U0=U0), wsolve(f"{pre}|no records 20h", 20.0, 0.0, False, U0=U0)
    out = dict(D=b1["V"] - b0["V"], W=b0["W"], G={}, M={s: {} for s in SIG5})

    def val(label, half, c, r=None):
        e = kw_half(variant, half)
        bh = b0 if variant == "upkeep" or np.isinf(half) else wsolve(f"{pre}|common|no records|half={float(half)!r}", h, 0.0, False, U0=U0, half=half)
        x = wsolve(label, h, c, True, fix_r=r, **kw, **e)
        return x["V"] - bh["V"], x["r"]
    if np.isfinite(be["planner"]):
        out["G"] = {x: val(f"{tag}|planner|x={float(x)!r}", be["planner"] * x, 0.05)[0] for x in X5}
    for s in SIG5:
        if np.isfinite(be[s]):
            for x in X5:
                r = np.maximum(val(f"{tag}|planner at 0.05/sigma|sigma={float(s)!r}|x={float(x)!r}", be[s] * x, 0.05 / s)[1], 0) * (1 - 1e-7)
                out["M"][s][x] = val(f"{tag}|market|sigma={float(s)!r}|x={float(x)!r}", be[s] * x, 0.05, r)[0]
    return out


def documentation_job(task):
    key, Pi, variant, k = task
    h, U0 = REQ / Pi, min(1.0, 1 / Pi)
    C = Cut(h, variant, k, U0)
    be = {"planner": C.breakeven(0.05)} | {s: C.breakeven(0.05 / s) for s in SIG5}
    cstar_inf = C(np.inf)
    WLOG.clear()
    v = documentation_values(Pi, variant, k, be)
    out = dict(Pi=Pi, variant=variant, k=k, be_planner=be["planner"], be_05=be[0.5], be_025=be[0.25], cstar_inf=cstar_inf, D=v["D"], W=v["W"], G=v["G"], M=v["M"], Gm={s: {} for s in SIG5})
    if k == 0.5 and variant == "upkeep" and np.isfinite(be[0.5]):
        out["straddle"] = straddle(f"documentation|{Pi:g}|market", h, 0.1, variant, k, be[0.5], U0)
        out["straddle_p"] = straddle(f"documentation|{Pi:g}|planner", h, 0.05, variant, k, be["planner"], U0)
        F.solve2(f"documentation|{Pi:g}|no records", h, 0.0, False, U0=U0)
    out["welfare_log"] = list(WLOG.values())
    return key, out, logs()


def save_welfare_log(logs_by_key):
    import csv
    rows = {}
    for key in sorted(logs_by_key, key=lambda q: (PIS.index(q[2]), q[0], q[1])):
        for r in logs_by_key[key]:
            if r["problem"] in rows:
                assert rows[r["problem"]] == r, f"{r['problem']}: two solves of one problem differ"
            else:
                rows[r["problem"]] = r
    with open(OUT / "documentation_welfare_solver_log.csv", "w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=WELFARE_COLS, lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows.values())
    L = pd.DataFrame(list(rows.values()))
    print(f"   welfare solves {len(L)}: CLARABEL {L.status.value_counts().to_dict()}, retried at 1e-9 {int((L['retry_at_1e-9'] != '').sum())}", flush=True)


def documentation(w):
    tasks = [((v, k, p), p, v, k) for v in ("upkeep", "common") for k in (0.5, 0.25) for p in PIS]
    out, log, fails = run(documentation_job, tasks, w, "verify documentation")
    wl = {key: o.pop("welfare_log") for key, o in out.items()}
    pickle.dump(out, open(OUT / "documentation_nodes.pkl", "wb"))
    rows = [{a: b for a, b in r.items() if a not in ("G", "M", "Gm")} for r in out.values()]
    save("documentation", pd.DataFrame(rows).sort_values(["variant", "k", "Pi"]), log, "documentation_breakeven")
    if not fails:
        save_welfare_log(wl)


def documentation_welfare_job(task):
    key, Pi, variant, k, be = task
    WLOG.clear()
    v = documentation_values(Pi, variant, k, be)
    return key, dict(v, welfare_log=list(WLOG.values())), []


def documentation_welfare(w):
    SAME = 1e-9
    nodes = pickle.load(open(OUT / "documentation_nodes.pkl", "rb"))
    tasks = [((v, k, p), p, v, k, {"planner": nodes[(v, k, p)]["be_planner"], 0.5: nodes[(v, k, p)]["be_05"], 0.25: nodes[(v, k, p)]["be_025"]})
             for v in ("upkeep", "common") for k in (0.5, 0.25) for p in PIS]
    out, _, fails = run(documentation_welfare_job, tasks, w, "verify documentation_welfare")
    if fails:
        raise RuntimeError(f"documentation_welfare: {len(fails)} tasks failed; nothing written")
    exact, worst = 0, (0.0, None)
    for key, o in out.items():
        nd = nodes[key]
        if sorted(o["G"]) != sorted(nd["G"]) or any(sorted(o["M"][s]) != sorted(nd["M"][s]) for s in SIG5):
            raise RuntimeError(f"documentation_welfare: {key}: the half-lives differ from out/documentation_nodes.pkl; nothing written")
        d = [abs(o["D"] - nd["D"]), abs(o["W"] - nd["W"])] + [abs(o["G"][x] - nd["G"][x]) for x in o["G"]]
        d += [abs(o["M"][s][x] - nd["M"][s][x]) for s in SIG5 for x in o["M"][s]]
        exact += max(d) == 0.0
        if max(d) > worst[0]:
            worst = (max(d), key)
    if worst[0] > SAME:
        raise RuntimeError(f"documentation_welfare: node values differ from out/documentation_nodes.pkl by up to {worst[0]:.2e} ({worst[1]}); nothing written")
    print(f"== documentation_welfare: {len(out)} nodes; {exact} equal to out/documentation_nodes.pkl to the last bit, the largest difference {worst[0]:.2e}"
          f"{f' ({worst[1]})' if worst[1] else ''}", flush=True)
    save_welfare_log({key: o["welfare_log"] for key, o in out.items()})


CAPS = {"13 hours": REQ / 13.0, "12 hours": REQ / 12.0, "11.65 hours": 1.06, "11.03 hours": 1.12, "10.29 hours": 1.20}


def cutoff_map_job(task):
    key, name, Pi, k = task
    h = REQ / Pi
    b = F.solve2(f"cutoff_map|{name}", h, 0.0, False)
    c = F.cutoff_lp(b, h, a=k)
    x = F.bisect_c(h, c, a=k)
    if c > 1e-6:
        F.solve2(f"cutoff_map|{name}|{k}|0.5c*", h, 0.5 * c, True, a=k)
    return key, dict(capacity=name, k=k, cstar=c, months=180 * c, bisection=x, bisection_months=180 * x), logs()


def cutoff_map(w):
    out, log, _ = run(cutoff_map_job, [((n, k), n, p, k) for n, p in CAPS.items() for k in (0.0625, 0.25, 0.5, 1.0, 1.5, 1.75, 2.0, 4.0)], w, "verify cutoff_map")
    save("cutoff_map", list(out.values()), log)


def joint_job(task):
    key, kind, nm, s = task
    D = e3.Dist(e3.S0S[nm], s, "truncated")
    Pi, hs = e3.type_points(D)
    hb = float(np.mean(hs))
    cov = np.minimum(1, 1 / Pi)
    spec = {"joint_cov": dict(hours=0.0, types=[(1 / 7, float(h), float(c)) for h, c in zip(hs, cov)]), "joint_full": dict(hours=0.0, types=[(1 / 7, float(h), 1.0) for h in hs]),
            "pooled_own": dict(hours=hb, U0=min(1.0, hb / REQ)), "pooled_mean": dict(hours=hb, U0=float(cov.mean())), "pooled_full": dict(hours=hb)}[kind]
    o, R = F.four(f"joint|{kind}|{nm}|{s}", **spec)
    return key, dict(kind=kind, S0=nm, s=s, hbar=hb, V00=R["V00"]["V"], Va0=R["Va0"]["V"], V00_scs=R["V00"]["V2"], Va0_scs=R["Va0"]["V2"], **{k: v for k, v in o.items()}), logs()


def joint(w):
    out, log, _ = run(joint_job, [((k, n, s), k, n, s) for k in ("joint_cov", "joint_full", "pooled_own", "pooled_mean", "pooled_full") for n in e3.S0S for s in (0.1, 0.2, 0.3)], min(w, 4), "verify joint")
    save("joint", list(out.values()), log)


XD = (0.01, 0.05, 0.12, 0.22, 0.35, 0.5, 0.65, 0.78, 0.87, 0.93, 0.965, 0.985, 0.995)


def cost_reading_job(task):
    key, Pi = task
    h, U0 = REQ / Pi, min(1.0, 1 / Pi)
    b, b1 = F.solve2(f"cost_reading|{Pi:g}|none", h, 0.0, False, U0=U0), F.solve2(f"cost_reading|{Pi:g}|none 20h", 20.0, 0.0, False, U0=U0)
    c = F.cutoff_lp(b, h, U0=U0)
    out = dict(Pi=Pi, cstar=c, D=b1["V"] - b["V"], W=b["W"], Gp=[], Gm={s: [] for s in SIG5}, Gp2=[], Gm2={s: [] for s in SIG5}, bisection=F.bisect_c(h, c, U0=U0) if c > 0.02 else np.nan)
    if c > 0.02:
        for x in XD:
            p = F.solve2(f"cost_reading|{Pi:g}|planner {x}", h, x * c, True, U0=U0)
            out["Gp"].append(p["V"] - b["V"])
            out["Gp2"].append(p["V2"] - b["V2"])
            r = np.maximum(p["r"], 0) * (1 - 1e-7)
            for s in SIG5:
                m = F.solve2(f"cost_reading|{Pi:g}|market {x} {s}", h, s * x * c, True, U0=U0, fix_r=r)
                out["Gm"][s].append(m["V"] - b["V"])
                out["Gm2"][s].append(m["V2"] - b["V2"])
    return key, out, logs()


def cost_reading(w):
    out, log, _ = run(cost_reading_job, [((p,), p) for p in PIS], w, "verify cost_reading")
    pickle.dump(out, open(OUT / "cost_reading_nodes.pkl", "wb"))
    r = pd.DataFrame([dict(Pi=o["Pi"], cstar=o["cstar"], bisection=o["bisection"], D=o["D"], worst_scs=max([abs(a - b) for a, b in zip(o["Gp"], o["Gp2"])] + [abs(a - b) for s in SIG5 for a, b in zip(o["Gm"][s], o["Gm2"][s])], default=0)) for o in out.values()])
    save("cost_reading", r.sort_values("Pi"), log, "cost_reading_nodes")


def trainees_job(task):
    key, name, Pi, sigma = task
    h = REQ / Pi
    b = F.solve2(f"trainees|{name}|none", h, 0.0, False)
    c0 = F.cutoff_lp(b, h)
    X = F.xp(h)
    g = X.gradients(b["Lam"], b["F_L"])[1]
    if getattr(X, "law", "capacity") == "stockflow":
        gf = g - X.Hm.T @ (((1 - sigma) / sigma) * b["Lam"] * (X.g + X.tau * b["F_L"]))
    else:
        gf = g - X.Qm.T @ (((1 - sigma) / sigma) * b["Lam"] * X.m * (X.g + X.tau * b["F_L"]))
    cf = float(X.cutoff(gf, b["Lam"])[0])
    o = {}
    for tag, f in (("below", 0.97), ("above", 1.03)):
        x, it, res = F.wedge(h, f * sigma * cf, sigma, trainee=True)
        o[f"records_{tag}"], o[f"residual_{tag}"] = float(x["r"][:-1].max()), res
    return key, dict(capacity=name, sigma=sigma, benchmark_months=180 * sigma * c0, trainee_months=180 * sigma * cf, ratio_pct=100 * cf / c0, **o), logs()


def trainees(w):
    out, log, _ = run(trainees_job, [((n, s), n, p, s) for n, p in CAPS.items() for s in (0.5, 0.25, 0.75)], w, "verify trainees")
    save("trainees", list(out.values()), log)


def fixed_point_job(task):
    key, cont, h, which, c = task
    hh = {"E": h, "half": 0.5 * (h + 20.0), "whole": 20.0}[which]
    kw = dict(cont=cont)
    x, it, res = F.wedge(hh, c, 0.5, **kw)
    reb = c * np.maximum(x["rec"], 0)
    y = F.solve2(f"fixed_point|{key}|wedge", hh, 2 * c, True, rebate=reb, **kw)
    b, p = F.solve2(f"fixed_point|{key}|none", hh, 0.0, False, **kw), F.solve2(f"fixed_point|{key}|planner", hh, c, True, **kw)
    q = F.solve2(f"fixed_point|{key}|planner at 2c", hh, 2 * c, True, **kw)
    m = F.solve2(f"fixed_point|{key}|market", hh, c, True, fix_r=np.maximum(q["r"], 0) * (1 - 1e-7), **kw)
    W, rp = b["W"], p["r"].sum()
    return key, dict(table="7", continuation=cont, hours=h, capacity=which, c=c, G_planner=CE(p["V"] - b["V"], W), G_market=CE(m["V"] - b["V"], W), G_wedge=CE(y["V"] - b["V"], W), diff=CE(y["V"] - b["V"], W) - CE(m["V"] - b["V"], W),
                     diff_scs=CE(y["V2"] - b["V2"], W) - CE(m["V2"] - b["V2"], W), records_pct_market=100 * m["r"].sum() / rp if rp > 1e-5 else np.nan, records_pct_wedge=100 * y["r"].sum() / rp if rp > 1e-5 else np.nan, iterations=it, residual=res), logs()


def fixed_point(w):
    cs = {}
    for cont in (CONT, "contracting"):
        for h in (13.0, 12.0):
            cs[(cont, h)] = F.cutoff_lp(F.solve(h, 0.0, False, cont=cont), h, cont=cont)
    tasks = [((cont, h, wh, round(c, 4)), cont, h, wh, c) for cont in (CONT, "contracting") for h in (13.0, 12.0) for c in (0.05, 0.75 * cs[(cont, h)]) for wh in ("E", "half", "whole")]
    out, log, _ = run(fixed_point_job, tasks, w, "verify fixed_point")
    save("fixed_point", list(out.values()), log)


def rule_check_job(task):
    import relay
    import relay_numbers as mp
    from mentoring_model import japan_entrants, replace as rep
    from xplanner import XP
    key, which, c, sigma = task
    kap, N = mp.KAP_EXACT["J"], japan_entrants(12)
    e = mp.econ(N, mp.E_imposed(N, {"E": kap, "half": (1 + kap) / 2, "whole": 1.0}[which]))
    X = XP(relay.relay_planner(rep(e, c=c)))
    reb, n = None, 0
    for n in range(1, 40):
        x = X.solve(c / sigma, True, rebate=reb)
        new = (1 / sigma - 1) * c * x["rec_units"]
        done = reb is not None and np.max(np.abs(new - reb)) < 1e-11
        reb = new
        if done:
            break
    W, o = float(np.sum(X.weight)), {}
    for tag, s in (("", "CLARABEL"), ("_scs", "SCS")):
        b, p, q = X.solve(0.0, False, solver=s), X.solve(c, True, solver=s), X.solve(c / sigma, True, solver=s)
        m = X.solve(c, True, fix_r=np.maximum(q["raw"]["r"], 0), solver=s)
        y = X.solve(c / sigma, True, rebate=reb, solver=s)
        o.update({f"G_planner{tag}": CE(p["obj"] - b["obj"], W), f"G_market{tag}": CE(m["obj"] - b["obj"], W), f"G_wedge{tag}": CE(y["obj"] - b["obj"], W), f"status{tag}": "|".join(z["status"] for z in (b, p, q, m, y))})
    return key, dict(table="9", capacity=which, c=c, sigma=sigma, iterations=n, diff=o["G_wedge"] - o["G_market"], diff_scs=o["G_wedge_scs"] - o["G_market_scs"], **o), []


def rule_check(w):
    T = [((wh, c, 0.5), wh, c, 0.5) for c in (0.05, 0.2, 0.5) for wh in ("E", "half", "whole")] + [(("E", c, 0.75), "E", c, 0.75) for c in (0.05, 0.2, 0.5)]
    out, _, _ = run(rule_check_job, T, w, "verify rule_check")
    save("rule_check", list(out.values()), None)


def pure(x, a, delta, hours_too=True, lam=1.0):
    Lam, mu, T = x["Lam"], x["mu"], len(x["mu"])
    gt = x["gamma"] + 0.5 * F.THETA / F.H * Lam * x["F_L"] / 15 * 1.0
    if x.get("law") == "stockflow":
        Qw = np.asarray(x["Q"], float)
        tail = lambda v: np.r_[np.cumsum((Qw * v)[::-1])[::-1][1:], 0.0] / Qw
        num = lam * np.cumsum((Qw * mu * gt)[::-1])[::-1] / Qw - a * (gt + (delta * tail(gt) if hours_too else 0.0))
    else:
        tail = lambda v: np.r_[np.cumsum(v[::-1])[::-1][1:], 0.0]
        num = lam * np.cumsum((mu * gt)[::-1])[::-1] - a * (gt + (delta * tail(gt) if hours_too else 0.0))
    v = num / (Lam + delta * tail(Lam))
    return max(0.0, float(v.max())), int(np.argmax(v)), gt


def rule(w):
    rows = []
    for h in (13.0, 12.0):
        for half in (np.inf, 50.0, 20.0, 10.0, 5.0):
            x = F.solve2(f"rule|1|{h:g}|{half:g}", h, 0.0, False, half=half)
            cap = np.minimum(x["Q"], x["E"] / x["mu"])
            rows.append(dict(statement=1, hours=h, half_life=half, years_u_below_capacity=int(np.sum(x["u"] < cap - 1e-7)), largest_shortfall=float(np.max(cap - x["u"])), V0=x["V"],
                             years_capacity_below_positions=int(np.sum(x["E"] / x["mu"] < x["Q"] - 1e-12)), years_people_multiplier_positive=int(np.sum(x["people"] > 1e-6 * x["Lam"]))))
    for k in (0.25, 0.5, 1.0):
        x = F.solve2(f"rule|2|13|none", 13.0, 0.0, False)
        for half in (20.0,):
            c, s, gt = pure(x, k, F.delta(half))
            c2, s2, _ = pure(x, k, F.delta(half), hours_too=False)
            y = F.solve2(f"rule|2|13|{k}|records", 13.0, 0.05, True, a=k, upkeep=F.delta(half))
            g = y["gamma"] / y["Lam"]
            ck = {v: Cut(13.0, v, k).breakeven(0.05) for v in ("upkeep", "common")}
            f = lambda hl: pure(x, k, F.delta(hl), hours_too=False)[0]
            lo, hi = 0.05, 200.0
            while hi / lo > 1.001:
                mm = math.sqrt(lo * hi)
                lo, hi = (lo, mm) if f(mm) > 0.05 else (mm, hi)
            rows.append(dict(statement=2, hours=13.0, k=k, half_life=half, cstar_formula=c, cstar_lp=Cut(13.0, "upkeep", k)(half), date=2025 + s, cstar_formula_without_upkeep_hours=c2, date_without=2025 + s2,
                             gamma_none_max_2025_33=float(np.max((x["gamma"] / x["Lam"])[:9])), gamma_none_min_2034_69=float(np.min((x["gamma"] / x["Lam"])[9:45])),
                             gamma_records_max_2025_33=float(np.max(g[:9])), years_gamma_records_positive=";".join(str(v) for v in y["years"][g > 1e-4][:3]) + " .. " + str(int(np.sum(g > 1e-4))),
                             upkeep_hours_share_2040_pct=100 * float(k * F.delta(half) * y["S"][15] / y["E"][15]), breakeven_upkeep=ck["upkeep"], breakeven_common=ck["common"], breakeven_upkeep_goods_only_formula=math.sqrt(lo * hi)))
    for nm in e3.S0S:
        for s in (0.1, 0.2, 0.3):
            Pi, hs = e3.type_points(e3.Dist(e3.S0S[nm], s, "truncated"))
            hb, cov = float(np.mean(hs)), np.minimum(1, 1 / Pi)
            ty = [(1 / 7, float(h), float(c)) for h, c in zip(hs, cov)]
            G = {}
            for tag, kw in (("joint", dict(hours=0.0, types=ty)), ("own", dict(hours=hb, U0=min(1.0, hb / REQ))), ("mean", dict(hours=hb, U0=float(cov.mean()))), ("full", dict(hours=hb))):
                for rel in (False, True):
                    h0 = kw["hours"]
                    e = {a: b for a, b in kw.items() if a != "hours"}
                    a = F.solve2(f"rule|3|{nm}|{s}|{tag}|{rel}|none", h0, 0.0, False, relax_people=rel, **e)
                    b = F.solve2(f"rule|3|{nm}|{s}|{tag}|{rel}|rec", h0, 0.05, True, relax_people=rel, **e)
                    G[f"G_{tag}{'_relaxed' if rel else ''}"] = CE(b["V"] - a["V"], a["W"])
                    G[f"V0_{tag}{'_relaxed' if rel else ''}"] = a["V"]
            rows.append(dict(statement=3, S0=nm, s=s, hours=hb, **G))
    save("rule", pd.DataFrame(rows), logs())


def records_timing(w):
    import annual_design as an
    rows = []
    for h in (13.0, 12.0):
        x = F.solve2(f"records_timing|{h:g}|none", h, 0.0, False)
        c, s, gt = pure(x, 1.0, 0.0)
        sfw = x.get("law") == "stockflow"
        V = np.cumsum(((x["Q"] if sfw else 1.0) * x["mu"] * gt)[::-1])[::-1] / (x["Q"] if sfw else 1.0)
        P, _, _ = an.build(bench.nd(CONT), h)
        b = P.solve(0.0, False)
        g2 = b["lam"] * (b["trace"]["rent"] + P.s * b["trace"]["F_L"] * P.k)
        V2 = np.array([np.sum((P.cover[i:] / P.cover[i] if sfw else 1.0) * P.m[i:] * g2[i:]) for i in range(P.t)])
        s2 = int(np.argmax((V2 - g2) / b["lam"]))
        y = F.solve2(f"records_timing|{h:g}|records", h, 0.05, True)
        r = y["r"] * y["pop"] / 1e3
        W, M, ex, pop = F.demography()
        rows.append(dict(hours=h, one_lesson_cstar=c, best_date=2025 + s, value_lessons_saved=float(V[s] / x["Lam"][s]), value_lessons_saved_package=float(V2[s2] / b["lam"][s2]), cstar_package=float(((V2 - g2) / b["lam"]).max()),
                         records_thousand=r.sum(), records_by_2034_pct=100 * r[:10].sum() / r.sum(), record_years=f"{y['years'][r > 1e-6 * pop / 1e3].min()}-{y['years'][r > 1e-6 * pop / 1e3].max()}",
                         prep_hours_2025_millions=0.5 * y["r"][0] * F.THETA * pop / 1e6, avail_hours_2025_millions=h * M[0] * pop / 1e6, mastery_none_pctW=100 * (x["u"] + x["v"])[0] / W[0], mastery_rec_pctW=100 * (y["u"] + y["v"])[0] / W[0],
                         u2070_none=100 * x["u"][45] / x["Q"][45], u2070_rec=100 * y["u"][45] / y["Q"][45], v2070_rec=100 * y["v"][45] / y["Q"][45]))
    for cont in (CONT, "contracting"):
        for h in (13.0, 12.0):
            G = {}
            for rel in (False, True):
                a, b = (F.solve2(f"records_timing|people|{cont}|{h:g}|{rel}|{rec}", h, 0.05 if rec else 0.0, rec, cont=cont, relax_people=rel) for rec in (False, True))
                G[rel] = b["V"] - a["V"]
            rows.append(dict(hours=h, continuation=cont, gain=1e3 * G[False], gain_relaxed=1e3 * G[True], raises_pct=100 * (G[True] / G[False] - 1), lowers_pct=100 * (1 - G[False] / G[True])))
    save("records_timing", pd.DataFrame(rows), logs())


def user_cost_job(task):
    key, variant, k = task
    be = Cut(12.0, variant, k).breakeven(1 / 180)
    s = straddle(f"user_cost|{key}", 12.0, 1 / 180, variant, k, be, eps=0.02)
    mubar, rho = -math.log(1 - float(0.5 * F.demography()[2][0])), -math.log(0.97)
    return key, dict(variant=variant, k=k, breakeven=be, rule=math.log(2) / (mubar / k - rho), records_2pct_below=s[0], records_2pct_above=s[1]), logs()


def user_cost(w):
    out, log, _ = run(user_cost_job, [((v, k), v, k) for v in ("upkeep", "common") for k in (0.125, 0.25, 0.5, 0.75, 1.0, 1.5)], w, "verify user_cost")
    save("user_cost", list(out.values()), log)


BR = {"Table 6 reference, 12 h": (12.0, 0.8356824, {}), "file serves two positions, 12 h": (12.0, 0.517757, dict(a=1.0)), "lambda = 1/2, 12 h": (12.0, 0.2588787, dict(lam=0.5)),
      "f = 0.75, 12 h": (18.0, 0.853847, dict(f=0.75)), "successor's time 900 hours, 12 h": (12.0, 0.890106, dict(tau=1 / 30))}


def headline_horizon_job(task):
    key, (h, c, kw) = task
    F.solve2(f"headline_horizon|{key}", h, 0.5 * c, True, **kw)
    return key, dict(cell=key, lp=c, bisection=F.bisect_c(h, c, tol=2e-6, rec=3e-7, **kw)), logs()


def headline_horizon(w):
    out, log, _ = run(headline_horizon_job, list(BR.items()), w, "verify headline_horizon")
    save("headline_horizon", list(out.values()), log)


def rule_slope(w):
    rows = []
    for nm in e3.S0S:
        for s in (0.1, 0.2, 0.3):
            Pi, hs = e3.type_points(e3.Dist(e3.S0S[nm], s, "truncated"))
            hb, cov = float(np.mean(hs)), np.minimum(1, 1 / Pi)
            r = dict(S0=nm, s=s, hbar=hb, coverage_own=min(1.0, hb / REQ), coverage_mean=float(cov.mean()))
            for tag, U0 in (("own", min(1.0, hb / REQ)), ("mean", float(cov.mean()))):
                for rel in (False, "later"):
                    a, b = (F.solve2(f"rule_slope|{nm}|{s}|{tag}|{rel}|{rec}", hb, 0.05 if rec else 0.0, rec, U0=U0, relax_people=rel) for rec in (False, True))
                    r[f"G_{tag}{'_rebuilt' if rel else ''}"] = CE(b["V"] - a["V"], a["W"])
                    if not rel:
                        c = np.minimum(1.0, a["E"] / (a["mu"] * a["Q"]))
                        r[f"mean_unused_capacity_{tag}_pct"] = 100 * float(np.mean(np.maximum(0, c - a["u"] / a["Q"])[:45]))
            rows.append(r)
    save("rule_slope", rows, logs())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--workers", type=int, default=5)
    A = ap.parse_args()
    for s in A.parts:
        globals()[s](A.workers)
