"""The cutoff, the value of recording and the share of the value of added hours that records remove, as functions of
teaching pressure in 2025 (results/benchmark/out/pressure.csv).

    python solve/pressure.py [--workers N]
"""
import argparse
import pickle

import bench
from bench import np, pd
import jobpool
from jobpool import econ_pair

REQ = None
NAMED_H = (12.0, 12.5, 13.0, 13.5)


def req():
    global REQ
    if REQ is None:
        REQ = bench.required_2025()
    return REQ


def grid():
    a = {round(x, 6): "asked" for x in np.arange(0.80, 1.3001, 0.02)}
    a.update({round(x, 6): "asked" for x in np.arange(0.88, 1.0401, 0.005)})
    for x in (0.20, 0.35, 0.5, 0.65, 0.75):
        a[round(x, 6)] = "extended"
    for x in (1.35, 1.4, 1.5, 1.6, 1.8, 2.0, 2.4, 3.0, 4.0, 5.0):
        a[round(x, 6)] = "extended"
    for h in NAMED_H:
        a[round(req() / h, 9)] = "named"
    return a


def job(task):
    key, Pi, ic, bis = task
    h = req() / Pi
    share0 = 1.0 if ic == "full" else min(1.0, 1.0 / Pi)
    row, obj, logs = econ_pair(bench.nd("stationary"), h, bench.E1H, U0_share=share0, cut=True, bisection=bis, scs=True,
                               label=f"pressure|{ic}|{Pi:g}", phase="pressure")
    X0, res, years, pop = obj["X0"], obj["res"], obj["years"], obj["pop"]
    row.update(ic=ic, Pi=Pi, U0_share=share0,
               cstar_E1=X1_cut(obj), r_first=float(res["Va0"]["trace"]["r"][0]),
               )
    paths = dict(year=years[:46].tolist(), q_no=(res["V00"]["trace"]["q"] / X0.cover)[:46].tolist(),
                 q_rec=(res["Va0"]["trace"]["q"] / X0.cover)[:46].tolist(), r=res["Va0"]["trace"]["r"][:46].tolist())
    return key, dict(row=row, paths=paths), logs


def X1_cut(obj):
    r = obj["res"]["V01"]
    X = obj["X1"]
    g = X.gradients(r["lam"], r["trace"]["F_L"])[1]
    return float(X.cutoff(g, r["lam"])[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    A = ap.parse_args()
    G = grid()
    tasks = []
    for Pi, tag in sorted(G.items()):
        tasks.append((("full", Pi), Pi, "full", True))
        if Pi > 1 and tag != "extended":
            tasks.append((("cov", Pi), Pi, "cov", True))
        elif Pi > 1:
            tasks.append((("cov", Pi), Pi, "cov", False))
    out, log, fails = jobpool.pool(job, tasks, A.workers, "pressure")
    pickle.dump(dict(out=out, fails=fails, grid=G), open(bench.OUT / "pressure_raw.pkl", "wb"))
    jobpool.save_log(bench.OUT / "pressure_solver_log.csv", log)
    rows = []
    for (ic, Pi), r in sorted(out.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        x = dict(r["row"])
        x["grid"] = G[Pi] if Pi in G else "named"
        rows.append(x)
    df = pd.DataFrame(rows)
    df.to_csv(bench.OUT / "pressure.csv", index=False)
    print(df[df.grid != "extended"][["ic", "Pi", "hours", "cstar", "cstar_bisection", "G", "D", "R", "share", "onset_requirement", "onset_priced",
                                      "mastery_no", "mastery_rec", "record_years"]].to_string(max_rows=200))


if __name__ == "__main__":
    main()
