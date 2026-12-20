"""Summaries of the plant runs from saved results (results/benchmark/out/plants_groups.csv and others).
"""
import bench
from bench import np, pd
import plants as e3

OUT = bench.OUT


def groups():
    rows = []
    f = e3.functions("cov")
    lp, W = np.log(f.Pi.to_numpy()), float(f.weight.iloc[0])
    for nm, S0 in e3.S0S.items():
        for s in (0.1, 0.2, 0.3):
            D = e3.Dist(S0, s, "truncated")
            x = D.quantile((np.arange(e3.NQ) + 0.5) / e3.NQ)
            y = {c: np.interp(x, lp, f[c].to_numpy()) for c in ("G_value", "D_value", "G1_value", "records_total")}
            R = y["D_value"] - y["G_value"] + y["G1_value"]
            Pi = np.exp(x)
            for g, m in (("never short", Pi < 0.8925), ("short later", (Pi >= 0.8925) & (Pi <= 1)), ("short from 2025", Pi > 1)):
                rows.append(dict(S0_source=nm, s=s, group=g, plants=100 * m.mean(), share_of_records=100 * y["records_total"][m].sum() / y["records_total"].sum(),
                                 share_of_G=100 * y["G_value"][m].sum() / y["G_value"].sum(), share_of_D=100 * y["D_value"][m].sum() / y["D_value"].sum(),
                                 share_of_R=100 * R[m].sum() / R.sum(), mean_G=bench.ce(y["G_value"][m].mean(), W), mean_D=bench.ce(y["D_value"][m].mean(), W),
                                 share_removed=100 * (y["G_value"] - y["G1_value"])[m].sum() / y["D_value"][m].sum() if g != "never short" else np.nan))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "plants_groups.csv", index=False)
    return d


def immobility():
    l = pd.read_csv(OUT / "plants_solver_log.csv").set_index("problem")
    W, rows = float(pd.read_csv(OUT / "plants_joint.csv").weight.iloc[0]), []
    for nm, S0 in e3.S0S.items():
        for s in e3.SDS:
            d = {k: l.lower_bound[f"plants_pooled|{S0:.4f}|{s}|truncated|full|own|{k}"] - l.lower_bound[f"plants_joint|{S0:.4f}|{s}|truncated|full|{k}"] for k in ("V00", "Va0", "V01", "Va1")}
            w = {k: l.upper_bound[f"plants_joint|{S0:.4f}|{s}|truncated|full|{k}"] - l.lower_bound[f"plants_joint|{S0:.4f}|{s}|truncated|full|{k}"] for k in ("V00", "Va0")}
            rows.append(dict(S0_source=nm, s=s, cost_no_records=bench.ce(d["V00"], W), cost_records=bench.ce(d["Va0"], W), removed_by_records_pct=100 * (1 - d["Va0"] / d["V00"]),
                             check_20h_no_records=d["V01"], check_20h_records=d["Va1"], certified_width_joint=max(w.values())))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "plants_immobility.csv", index=False)
    return d


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(groups().round(2).to_string())
    print(immobility().to_string())
