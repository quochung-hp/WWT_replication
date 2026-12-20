"""The control cell of solve/durability.py part (b), solved without bisection.
"""
import pickle

import bench
from bench import np, pd
from jobpool import econ_pair, write_csv
from common import LOG_FIELDS
from durability import SIGS, delta_of, design_of

if __name__ == "__main__":
    raw = pickle.load(open(bench.OUT / "durability_lapse_raw.pkl", "rb"))
    todo = [k for k, _ in raw["fails"]]
    df, log = pd.read_csv(bench.OUT / "durability_lapse.csv"), pd.read_csv(bench.OUT / "durability_lapse_solver_log.csv")
    for cont, h, half, mode in todo:
        assert half == 1e9 and mode == "lapse", "only the control cell may be completed this way"
        row, obj, logs = econ_pair(design_of(cont), h, bench.E1H, bisection=False, scs=True, label=f"durability|{mode}|{cont}|{half:g}|{h:g}", phase="durability", c=0.05,
                                   upkeep=delta_of(half), upkeep_mode=mode)
        for y in (2070, 2100, 2200):
            i = int(np.where(obj["years"] == y)[0][0])
            for n, tag in (("V00", "no"), ("Va0", "rec")):
                row[f"u_{tag}_{y}"] = 100 * float(obj["res"][n]["trace"]["u"][i] / obj["X0"].cover[i])
        for s in SIGS:
            row[f"win_lo_{s}"], row[f"win_lo_months_{s}"] = s * row["cstar"], bench.MONTHS * s * row["cstar"]
        row.update(win_hi_months=bench.MONTHS * row["cstar"], continuation=cont, half_life=half, mode=mode)
        row["flags"] = (row["flags"] + "; " if row["flags"] else "") + "CLARABEL failed inside the bisection: cutoff not bisected"
        df = df[~((df.continuation == cont) & (df.hours == h) & (df.half_life == half) & (df["mode"] == mode))]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        raw["out"][(cont, h, half, mode)] = row
        log = pd.concat([log, pd.DataFrame(logs)], ignore_index=True)
        print(cont, h, half, "c*", row["cstar"], "G", row["G"], "R", row["R"], row["status"])
    df.sort_values(["continuation", "mode", "hours", "half_life"]).to_csv(bench.OUT / "durability_lapse.csv", index=False)
    write_csv(bench.OUT / "durability_lapse_solver_log.csv", log.to_dict("records"), LOG_FIELDS)
    raw["fails_completed_without_bisection"] = raw["fails"]
    raw["fails"] = []
    pickle.dump(raw, open(bench.OUT / "durability_lapse_raw.pkl", "wb"))
