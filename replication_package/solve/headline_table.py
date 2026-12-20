"""The benchmark's cells as one long table: results/benchmark/out/headline.csv (and headline_checks.csv).

Reads the solves of results/benchmark/out/headline_raw.pkl (solve/headline.py, solve/headline_extra.py). Groups of rows:
  headline     the four plants (12 to 13.5 hours spared): cutoff, value of recording, value of added hours without and with records,
               share of that value records remove, price of an added hour, mean mastery, years records are prepared
  policy       the market and the policies, at the reference cost and inside the window (13 and 12 hours)
  retention    eight added hours a year, every year, in 2025-2034 only, from 2035
  sensitivity  the reference plant under each alternative assumption
Columns: the stationary continuation after 2070 and, where solved, the contracting one.

    python solve/headline_table.py
"""
import pickle

import bench
from bench import np, pd
import jobs

raw = pickle.load(open(bench.OUT / "headline_raw.pkl", "rb"))
rows, checks = [], []


def add(table, row, hours, col, contracting, stationary):
    rows.append(dict(table=table, row=row, hours=hours, column=col, contracting=contracting, stationary=stationary,
                     difference=(stationary - contracting) if isinstance(contracting, (int, float, np.floating))
                     and isinstance(stationary, (int, float, np.floating)) else ""))


def four(r):
    W = r["weight"]
    V = {k: dict(lo=r[k]["lo"], hi=r[k]["hi"]) for k in ("V00", "Va0", "V01", "Va1")}
    D, G0, G1, Rg = (jobs.gain(V[x], V[y], W) for x, y in (("V01", "V00"), ("Va0", "V00"), ("Va1", "V01"), ("Va1", "Va0")))
    s, o = {k: r[k]["scs_obj"] for k in V}, {k: r[k]["obj"] for k in V}
    ident = (abs((s["Va1"] - s["Va0"]) - ((o["V01"] - o["V00"]) - (o["Va0"] - o["V00"]) + (o["Va1"] - o["V01"])))
             if all(isinstance(v, float) for v in s.values()) else np.nan)
    return dict(G=G0["ce"], D=D["ce"], R=Rg["ce"], G1=G1["ce"], share=100 * (G0["value"] - G1["value"]) / D["value"] if D["value"] > 1e-9 else np.nan,
                ident=ident, status="|".join(r[k]["status"] for k in V))


def check(key, r, f):
    c = r.get("cut", {})
    checks.append(dict(key=str(key), lp=c.get("lp_dual"), bisection=c.get("bisection"), bracket_ok=c.get("bracket_ok"),
                       below_gain=c.get("below_gain"), above_max_record=c.get("above_max_record"), above_gain=c.get("above_gain"),
                       identity_cross_solver=f["ident"], status=f["status"]))


def ranges(ys):
    out, ys = [], sorted(ys)
    if not ys:
        return "none"
    a = b = ys[0]
    for y in ys[1:]:
        if y == b + 1:
            b = y
        else:
            out.append((a, b))
            a = b = y
    out.append((a, b))
    return ", ".join(f"{x}-{y}" if x != y else f"{x}" for x, y in out)


SPAN_MIN = 1e-4


def record_spans(path):
    """Years in which records are prepared, leaving out spans in which no year reaches SPAN_MIN of positions."""
    p = path[path.r > 1e-6]
    if p.empty:
        return "none"
    yrs = p.year.astype(int).tolist()
    share = dict(zip(yrs, (p.r / p.Q).tolist()))
    kept = []
    for part in ranges(yrs).split(", "):
        a, _, b = part.partition("-")
        lo, hi = int(a), int(b or a)
        if max(share[y] for y in range(lo, hi + 1) if y in share) >= SPAN_MIN:
            kept.append(part)
    return ", ".join(kept) if kept else "none"


NAN = pd.Series(dict(cstar=np.nan, G0_ce=np.nan, D_ce=np.nan, Rgain_ce=np.nan, share_removed_pct=np.nan, V00_mastery_Q_window=np.nan,
                     Va0_mastery_Q_window=np.nan, first_year=np.nan, years=""))


def contracting(h):
    """The same cell under the contracting continuation, if it was solved."""
    rc = raw.get(("headline_contracting", h))
    if rc is None:
        return NAN
    f = four(rc)
    pc = pd.DataFrame([p for p in rc["paths"] if p["economy"] == "Va0"]) if rc.get("paths") else None
    p0c = pd.DataFrame([p for p in rc["paths"] if p["economy"] == "V00"]) if rc.get("paths") else None
    return pd.Series(dict(cstar=rc["cut"]["lp_dual"], G0_ce=f["G"], D_ce=f["D"], Rgain_ce=f["R"], share_removed_pct=f["share"],
                          V00_mastery_Q_window=rc["V00"]["mastery_Q_window"], Va0_mastery_Q_window=rc["Va0"]["mastery_Q_window"],
                          first_year=int(p0c[p0c.U.notna() & (p0c.E < p0c.mu * p0c.Q - 1e-12)].year.min()) if p0c is not None else np.nan,
                          years=record_spans(pc) if pc is not None else ""))


for h in (12.0, 12.5, 13.0, 13.5):
    r = raw[("headline", h)]
    f = four(r)
    check(("headline", h), r, f)
    pr = raw[("price", h)]
    o = contracting(h)
    path = pd.DataFrame([p for p in r["paths"] if p["economy"] == "Va0"])
    p0 = pd.DataFrame([p for p in r["paths"] if p["economy"] == "V00"])
    short = p0[p0.U.notna() & (p0.E < p0.mu * p0.Q - 1e-12)]
    add("headline", "Shortage begins", h, "year", o.first_year, int(short.year.min()))
    add("headline", "Cutoff c*", h, "goods", o.cstar, r["cut"]["lp_dual"])
    add("headline", "Cutoff c*", h, "months of output", 180 * o.cstar, 180 * r["cut"]["lp_dual"])
    add("headline", "Value of recording, c = 0.05", h, "%", o.G0_ce, f["G"])
    add("headline", "Value of added hours, no records", h, "%", o.D_ce, f["D"])
    add("headline", "Value of added hours, records", h, "%", o.Rgain_ce, f["R"])
    add("headline", "Share removed", h, "%", o.share_removed_pct, f["share"])
    for tag, lab in (("no_records", "Price per added hour, no records"), ("records", "Price per added hour, records")):
        ok = pr[tag]["status"] == "bracketed"
        add("headline", lab, h, "hours of skilled output", np.nan, 27000 * (pr[tag]["lower"] + pr[tag]["upper"]) / 2 if ok else pr[tag]["status"])
    add("headline", "Mean mastery 2025-2069, no records", h, "% of Q", o.V00_mastery_Q_window, r["V00"]["mastery_Q_window"])
    add("headline", "Mean mastery 2025-2069, records", h, "% of Q", o.Va0_mastery_Q_window, r["Va0"]["mastery_Q_window"])
    add("headline", "Records prepared in", h, "years", o.years, record_spans(path))

for h in (13.0, 12.0):
    for case, key in (("reference", ("policy_reference", h)), ("in_window", ("policy_window", h))):
        if key not in raw:
            continue
        r = raw[key]
        W = r["weight"]
        g = lambda x, y: jobs.gain(x, y, W)["ce"]  # noqa: E731
        V0, Va, M5, hf, wh = r["V0"], r["Va"], r["market"][0.5], r["half"], r["whole"]
        sub, outlay = g(Va, M5), bench.ce(0.5 * r["outlay_planner"], W)
        for lab, new in (("Recording cost per position (goods)", r["c"]), ("Recording cost per position (months)", 180 * r["c"]),
                         ("A. Planner", g(Va, V0)), ("A. Market, sigma = 0.5", g(M5, V0)),
                         ("A. Market records, % of planner's", 100 * M5["rec"] / r["rec_planner"]),
                         ("B. Codification subsidy", sub), ("B. Retention that closes the shortfall", g(hf["market_0.5"], M5)),
                         ("B. Retention to 20 hours", g(wh["market_0.5"], M5)),
                         ("C. Retention, records unavailable", g(hf["V0"], V0)),
                         ("C. Retention, subsidy in place", g(hf["Va"], Va)),
                         ("Marginal cost of public funds below which the subsidy pays", 1 + sub / outlay if outlay > 1e-12 else np.nan)):
            add("policy", lab, h, case, np.nan, new)

for h in (13.0, 12.0):
    for v, lab in (("a", "8 hours every year"), ("b", "8 hours 2025-2034"), ("c", "8 hours from 2035")):
        f = four(raw[("retention", h, v)])
        check(("retention", h, v), raw[("retention", h, v)], f)
        if v == "a":
            add("retention", "None", h, "value of recording", np.nan, f["G"])
        add("retention", lab, h, "value, no records", np.nan, f["D"])
        add("retention", lab, h, "value, records", np.nan, f["R"])
        add("retention", lab, h, "value of recording", np.nan, f["G1"])

LAB = [("reference", "Reference"), ("output_075", "Skilled output p = 0.75"), ("output_125", "Skilled output p = 1.25"),
       ("learner_900", "Successor's time 900 hours"), ("learner_450", "Successor's time 450 hours"), ("reuse_1", "A file serves one position"),
       ("reuse_2", "A file serves two positions"), ("supplement_50", "Half a lesson of help, lambda = 1/2"), ("f_0.25", "Handoff share f = 0.25"),
       ("f_0.75", "Handoff share f = 0.75"), ("half_50", "Obsolescence, half-life 50 years"), ("half_20", "Obsolescence, half-life 20 years"),
       ("block_count", "Five-year dates"), ("horizon_2069", "Horizon 2025-2069"), ("fixed_composition", "Fixed 2025 age composition"),
       ("pi_half", "Value of a filled position halved")]
for name, lab in LAB:
    for h in (13.0, 12.0):
        r = raw[("headline", h)] if name == "reference" else raw[("sensitivity", name, h)]
        f = four(r)
        if name != "reference":
            check(("sensitivity", name, h), r, f)
        o = contracting(h) if name == "reference" else NAN
        old = dict(cstar=o.cstar, G=o.G0_ce, D=o.D_ce, R=o.Rgain_ce, share=o.share_removed_pct)
        new = dict(cstar=r["cut"]["lp_dual"], G=f["G"], D=f["D"], R=f["R"], share=f["share"])
        for c in ("cstar", "G", "D", "R", "share"):
            add("sensitivity", lab, h, c, old[c], new[c])

df = pd.DataFrame(rows)
df.to_csv(bench.OUT / "headline.csv", index=False)
pd.DataFrame(checks).to_csv(bench.OUT / "headline_checks.csv", index=False)
if __name__ == "__main__":
    pd.set_option("display.width", 220)
    print(df.to_string(float_format=lambda v: f"{v:.4f}"))
