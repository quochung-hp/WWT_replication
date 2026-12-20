"""The shrinking workforce: the shrink rate, and closures as shares of departures
(results/benchmark/stockflow/contraction/summary.json).
"""
import stockflow_env
import json
import sys

import numpy as np
import pandas as pd

import annual

sys.path.insert(0, str(stockflow_env.PKG / "solve"))
OUT = stockflow_env.RESULTS / "contraction"
F = 0.5
THETA = 200.0


def main():
    import plants as e3
    OUT.mkdir(parents=True, exist_ok=True)
    path = annual.profile_continued("Manufacturing", 2300, "stationary").loc[:2299]
    years = path.index.to_numpy()
    W, M, x = path.W.to_numpy(), path.M.to_numpy(), path.exposure.to_numpy()
    Q = float(pd.read_csv(annual.INPUT / "occupational_proxies.csv").set_index("sector").loc["Manufacturing", "broad_share"]) * W
    g = annual.shrink_rate(W)
    rows = pd.DataFrame(dict(year=years, workforce_thousands=W, potential_mentors_thousands=M, departure_rate=x, shrink_rate=g,
                             closures_share_of_departures=g / x, closures_share_of_no_handoff=g / ((1 - F) * x)))
    out = {}
    w = (years >= 2025) & (years < 2070)
    for col in ("shrink_rate", "closures_share_of_departures", "closures_share_of_no_handoff", "departure_rate"):
        out[col] = dict(mean_2025_2069=float(rows[col][w].mean()), min=float(rows[col][w].min()), max=float(rows[col][w].max()))
    paths = {}
    for rule in ("f", "f_net", "minus_g"):
        mu = annual.handoff_rate(F, x, W, rule)
        req = THETA * mu * Q / M
        rows[f"mu_{rule}"] = mu
        rows[f"required_hours_{rule}"] = req
        win = years <= 2070
        pk = int(np.argmax(req[win]))
        paths[rule] = req / req[0]
        pre = years < 2070
        pk0 = int(np.argmax(req[pre]))
        out[f"rule_{rule}"] = dict(mu_2025=float(mu[0]), required_2025=float(req[0]), required_2040=float(req[years == 2040][0]),
                                   required_2070=float(req[years == 2070][0]), peak=float(req[win][pk]), peak_year=int(years[win][pk]),
                                   peak_2025_2069=float(req[pre][pk0]), peak_year_2025_2069=int(years[pre][pk0]),
                                   rise_to_2040_pct=100 * float(req[years == 2040][0] / req[0] - 1), rise_to_peak_pct=100 * float(req[win][pk] / req[0] - 1),
                                   rise_to_peak_2025_2069_pct=100 * float(req[pre][pk0] / req[0] - 1), never_short_below_Psi=float(req[0] / req.max()))
        for s in (0.1, 0.2, 0.3):
            D = e3.Dist(e3.S0S["manufacturing"], s, "truncated")
            r = req / req[0]
            out[f"rule_{rule}"][f"short_2040_s{s:g}"] = 100 * float(D.above(-np.log(r[years == 2040][0])))
            out[f"rule_{rule}"][f"short_peak_s{s:g}"] = 100 * float(D.above(-np.log(r[win][pk])))
            out[f"rule_{rule}"][f"short_peak_2025_2069_s{s:g}"] = 100 * float(D.above(-np.log(r[pre][pk0])))
            out[f"rule_{rule}"][f"short_never_s{s:g}"] = 100 * float(1 - D.above(-np.log(r.max())))
    rows.to_csv(OUT / "paths.csv", index=False)
    nodes = rows[rows.year.isin([2025, 2030, 2035, 2040, 2045, 2050, 2055, 2060, 2065, 2070])]
    nodes.to_csv(OUT / "nodes.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(nodes[["year", "shrink_rate", "departure_rate", "closures_share_of_departures", "closures_share_of_no_handoff", "required_hours_f", "required_hours_f_net",
                 "required_hours_minus_g"]].round(4).to_string(index=False))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
