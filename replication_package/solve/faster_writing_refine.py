"""Re-solves the faster-writing problems whose certified width is too wide.
"""
import batch_env
import argparse
import math
import shutil
import time

import numpy as np
import pandas as pd

import faster_writing as i3
from batch_env import S2, OUTD, WIDTH, refine, pool

KEEP = S2 / "faster_writing_unrefined"
FILES = ("faster_writing_plants.csv", "faster_writing_aggregate.csv", "faster_writing_solver_log.csv")
_first = i3.solve_logged


def solve_refined(X, c, rec, label, phase, model, **kw):
    r, row = _first(X, c, rec, label, phase, model, **kw)
    if r["hi"] - r["lo"] > WIDTH:
        first_obj, first_lo = r["obj"], r["lo"]
        r = refine(X, c, rec, r)
        row.update(lower_bound=r["lo"], upper_bound=r["hi"],
                   flag=((row.get("flag") or "") + " | refine: " + r["refined"]).lstrip(" |"))
        q = r.get("second")
        if q is not None and row.get("second_objective") is None:
            gap = abs(q["obj"] - first_obj)
            row.update(second_solver="SCS", second_objective=q["obj"], second_status=q["status"], second_iterations=q["iters"],
                       gap_abs=gap, gap_rel=gap / max(abs(first_obj), 1e-12), gap_lower_bound=abs(q["lo"] - first_lo),
                       second_max_violation=q["raw_violation"])
    return r, row


i3.solve_logged = solve_refined


def job(task):
    try:
        return i3.job_c(task)
    except Exception as exc:
        import traceback
        return task[0], dict(error=repr(exc), tb=traceback.format_exc()), []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    A = ap.parse_args()
    KEEP.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        if not (KEEP / f).exists():
            shutil.copy2(OUTD / f, KEEP / f)
    t0 = time.time()
    tasks = [(("C", p, hl), p, hl) for p in i3.PIS for hl in (math.inf, 20.0, 10.0)]
    out, logs, fails = pool(job, tasks, A.workers, "faster_writing part (C), refined")
    assert not fails, fails
    pc = pd.DataFrame([r for v in out.values() for r in v]).sort_values(["half_life", "theta_R", "Pi"])
    pc.to_csv(OUTD / "faster_writing_plants.csv", index=False)
    ag = i3.aggregate(pc)
    ag.to_csv(OUTD / "faster_writing_aggregate.csv", index=False)
    log = pd.read_csv(KEEP / "faster_writing_solver_log.csv", low_memory=False)
    new = pd.DataFrame(logs).reindex(columns=log.columns)
    pd.concat([log[~log.problem.str.startswith("faster_writing|C|")], new], ignore_index=True).to_csv(OUTD / "faster_writing_solver_log.csv", index=False)
    old = pd.read_csv(KEEP / "faster_writing_aggregate.csv")
    key = ["S0_source", "s", "half_life", "theta_R"]
    cmp = old[key + ["G", "share_removed"]].merge(ag[key + ["G", "share_removed"]], on=key, suffixes=("_unrefined", "_refined"))
    cmp["share_change"] = cmp.share_removed_refined - cmp.share_removed_unrefined
    cmp.to_csv(S2 / "faster_writing_refine.csv", index=False)
    w0 = pd.read_csv(KEEP / "faster_writing_plants.csv").width
    pd.set_option("display.width", 220)
    print(cmp.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"plant economies: largest certified width {w0.max():.1e} before, {pc.width.max():.1e} after; above 1e-8: {int((w0 > 1e-8).sum())} "
          f"before, {int((pc.width > 1e-8).sum())} after; refined solves {int(new.flag.fillna('').str.contains('refine').sum())}; "
          f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
