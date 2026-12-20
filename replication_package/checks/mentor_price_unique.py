"""At the four plants, the price of mentor time is unique at every date before 2156, and the cutoff is
convex in the preparation time (checks/out/).

    python checks/mentor_price_unique.py [contracting]
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
for k, v in dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONHASHSEED="0", PYTHONWARNINGS="ignore").items():
    os.environ.setdefault(k, v)
sys.path.insert(0, str(PKG / "solve"))
os.chdir(PKG / "solve")
import batch_env
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linprog

import bench
from jobpool import xbuild

HOURS = (12.0, 12.5, 13.0, 13.5)
CONT = sys.argv[1] if len(sys.argv) > 1 else "stationary"
SUF = "" if CONT == "stationary" else f"_{CONT}"
OUTD = PKG / "checks" / "out"
REL = 1e-6


def lp(c, A_ub, b_ub, A_eq, b_eq, bounds):
    return linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs",
                   options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10))


def plant(h):
    X, years, _, _ = xbuild(bench.nd(CONT), h)
    assert X.sf and not X.reserve and not X.upkeep and not X.idle and X.J == 1, "the benchmark's rows"
    b = X.solve(0.0, False)
    lam, wage = np.asarray(b["lam"], float), np.asarray(b["trace"]["F_L"], float)
    grad = X.gradients(lam, wage)[1]
    t = X.t
    yrs = np.asarray(years, int)
    cref, _ = X.cutoff(grad, lam)
    base, _ = X.tangent(grad, "none")
    nr, nc = X.b_rhs.size // t, X.n // t
    Bs = sp.diags(np.tile(lam, nr)) @ X.B @ sp.diags(1 / np.tile(lam, nc))
    prices = grad / np.tile(lam, nc)
    col = X.col[0]
    cols = np.r_[np.arange(col["u"].start, col["u"].stop), np.arange(col["y"].start, col["y"].stop)]
    BT = Bs.T.tocsr()[cols]
    positive = base.x[cols] > 1e-10
    active = X.b_rhs - X.B @ base.x < 1e-9
    bounds = [(0, None if f else 0) for f in active]
    A_ub, b_ub = -BT[~positive], -prices[cols][~positive]
    A_eq, b_eq = BT[positive], prices[cols][positive]
    ment = slice(X.mentor_block * t, (X.mentor_block + 1) * t)
    disp = X.s * wage * X.k + X.xibar
    rows, dates = [], []
    probe = lp(np.zeros(nr * t), A_ub, b_ub, A_eq, b_eq, bounds)
    assert probe.status == 0, f"M is empty at {h} h: {probe.message}"
    for j in range(t):
        e = np.zeros(nr * t)
        e[ment.start + j] = 1.0
        if not active[ment.start + j]:
            lo = hi = 0.0
        else:
            rmin, rmax = lp(e, A_ub, b_ub, A_eq, b_eq, bounds), lp(-e, A_ub, b_ub, A_eq, b_eq, bounds)
            assert rmin.status == 0, (h, yrs[j], rmin.message)
            lo = rmin.fun
            hi = np.inf if rmax.status == 3 else -rmax.fun
        full_lo, full_hi = lo + disp[j], hi + disp[j]
        rel = (full_hi - full_lo) / max(abs(full_hi), 1e-12) if np.isfinite(full_hi) else np.inf
        rows.append(dict(hours=h, year=int(yrs[j]), mentor_row_active=bool(active[ment.start + j]), gamma_min=lo, gamma_max=hi,
                         full_min=full_lo, full_max=full_hi, full_min_months=bench.MONTHS * full_lo, full_max_months=bench.MONTHS * full_hi,
                         rel_diff=rel, lessons=float(b["trace"]["y"][j])))
        if rel > REL:
            dates.append(int(yrs[j]))
    e4 = pd.read_csv(bench.OUT / "technology.csv", dtype={"point": str})
    grid = sorted(e4[(e4.lam == 1.0) & (e4.k <= 4.0001)].k.unique())
    ref = e4[(e4.point == f"{h:g}h") & (e4.lam == 1.0)].set_index("k").cstar_over_lam if CONT == "stationary" else pd.Series(dtype=float)
    C = []
    for k in grid:
        Xa, _, _, _ = xbuild(bench.nd(CONT), h, lam=1.0, a=k)
        ck, _ = Xa.cutoff(Xa.gradients(lam, wage)[1], lam)
        C.append(ck)
    C = np.array(C)
    kk = np.array(grid)
    slope = np.diff(C) / np.diff(kk)
    dslope = np.diff(slope)
    conv = [dict(hours=h, k=float(k), cstar=float(c), cstar_months=bench.MONTHS * float(c),
                 technology=float(ref[k]) if k in ref.index else np.nan,
                 slope_change=float(dslope[i - 1]) if 0 < i < len(kk) - 1 else np.nan) for i, (k, c) in enumerate(zip(kk, C))]
    return dict(h=h, cref=cref, status=b["status"], dates=dates, rows=rows, conv=conv, min_dslope=float(dslope.min()))


def main():
    OUTD.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(plant, HOURS))
    pd.DataFrame([r for x in res for r in x["rows"]]).to_csv(OUTD / f"price_ranges{SUF}.csv", index=False)
    conv = pd.DataFrame([r for x in res for r in x["conv"]])
    conv.to_csv(OUTD / f"convexity{SUF}.csv", index=False)
    print(f"Mentor-time price ({CONT} continuation): the price of mentor time over the supporting multipliers, and the convexity of C(chi)\n")
    for x in res:
        rr = pd.DataFrame(x["rows"])
        act = rr[rr.mentor_row_active]
        print(f"{x['h']:g} h: base solve {x['status']}; reference cutoff {bench.MONTHS * x['cref']:.2f} months; "
              f"mentor row binding in {len(act)} of {len(rr)} years ({act.year.min() if len(act) else '-'}-{act.year.max() if len(act) else '-'})")
        if x["dates"]:
            bad = rr[rr.rel_diff > REL]
            print(f"   price NOT unique in {len(bad)} years: {', '.join(map(str, bad.year.tolist()))}")
            for _, r in bad.iterrows():
                print(f"      {r.year}: full price {r.full_min_months:.4f} to {r.full_max_months:.4f} months per lesson "
                      f"(relative {r.rel_diff:.2e}; lessons {r.lessons:.4g})")
        else:
            print(f"   price unique at every date (largest relative range {rr.rel_diff.max():.1e})")
        c = conv[conv.hours == x["h"]]
        chk = c.dropna(subset=["technology"])
        agree = f"; agrees with technology.csv to {np.max(np.abs(chk.cstar - chk.technology)):.1e}" if len(chk) else ""
        print(f"   C(chi) on Figure 3's grid, months: " + ", ".join(f"{k:g}: {m:.2f}" for k, m in zip(c.k, c.cstar_months)) + agree)
        print(f"   smallest change of slope {x['min_dslope']:.2e} goods per lesson: convex = {x['min_dslope'] >= -1e-6}")


if __name__ == "__main__":
    main()
