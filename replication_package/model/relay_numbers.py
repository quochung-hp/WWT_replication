"""Economies of the relay: demographic paths, imposed mentor capacity and the one-class economies of model/relay_runs.py.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mentoring_model import EXTRA, NBAR, OneClass, japan_entrants

N0, Q0 = 2.0, 1.0
CS = (0.05, 0.20, 0.50)
SIG, SIGHI = 0.5, 0.75
B95, B99 = 0.95 ** 15, 0.99 ** 15
Z3, Z6 = 1 - 0.97 ** 15, 1 - 0.94 ** 15

JILPT_SHARE = dict(mid_centred=0.227, mid_gap=0.232, veteran=0.321)
SHARE_T = JILPT_SHARE["mid_gap"] + JILPT_SHARE["veteran"]
GAPS = dict(hi=0.244, mid=0.254, J=0.200)
KAP_EXACT = {k: 1 - SHARE_T * g for k, g in GAPS.items()}
KAP_ALT = dict(J=0.889, hi=0.865, mid=0.860)
N_ALT = (1.168, 1.016, 0.804, 0.685, 0.545, 0.454)


def path(inputs: str, extra: int = EXTRA, nbar: float = NBAR, pad: bool = False) -> tuple:
    if inputs == "exact":
        return japan_entrants(extra, nbar, pad)
    N = list(N_ALT)
    if pad:
        return tuple(N + [N[-1]])
    for _ in range(extra):
        N.append(N[-1] / nbar)
    return tuple(N)


def E_imposed(N, kappa, start=3, end=None, Q0_=Q0, theta=1.0) -> tuple:
    end = len(N) if end is None else end
    return tuple(theta * (kappa if start <= t + 1 <= end else 1.0) * min(N[t], Q0_) for t in range(len(N)))


def E_cohort(N, ephi) -> tuple:
    return tuple(ephi * x for x in (N0,) + tuple(N[:-1]))


def econ(N, E=None, **kw) -> OneClass:
    return OneClass(N=tuple(N), E=None if E is None else tuple(E), **kw)


def relay_rows(inputs):
    N, k = path(inputs), (KAP_EXACT if inputs == "exact" else KAP_ALT)
    NTR = (1.6, 1.0, 1.4, 1.2, 1.2, 1.2) + (1.2,) * EXTRA
    return [
        ("nobot", r"No bottleneck ($\kappa_t=1$)", econ(N, E_imposed(N, 1.0))),
        ("survey", r"Survey scenario: persistent, $\kappa=0.889$", econ(N, E_imposed(N, k["J"]))),
        ("narrow", r"\quad narrow reference group, $\kappa=0.865$", econ(N, E_imposed(N, k["hi"]))),
        ("base", r"Persistent 20\% shortfall, $\kappa=0.8$", econ(N, E_imposed(N, 0.8))),
        ("q4", r"\quad same, $Q_0=0.4$", econ(N, E_imposed(N, 0.8, Q0_=0.4), Q0=0.4)),
        ("q25", r"\quad same, $Q_0=0.25$", econ(N, E_imposed(N, 0.8, Q0_=0.25), Q0=0.25)),
        ("trans", r"\quad same, lasting two dates", econ(N, E_imposed(N, 0.8, end=4))),
        ("severe", r"Persistent 40\% shortfall, $\kappa=0.6$", econ(N, E_imposed(N, 0.6))),
        ("sevq4", r"\quad same, $Q_0=0.4$", econ(N, E_imposed(N, 0.6, Q0_=0.4), Q0=0.4)),
        ("const", r"Constant shortfall, $\kappa=0.9$, from date~1", econ(N, E_imposed(N, 0.9, start=1))),
        ("r2", r"20\% shortfall, recording uses $2\theta$", econ(N, E_imposed(N, 0.8), theta_R=2.0)),
        ("r3", r"20\% shortfall, recording uses $3\theta$", econ(N, E_imposed(N, 0.8), theta_R=3.0)),
        ("b95", r"20\% shortfall, $\beta=0.95^{15}$", econ(N, E_imposed(N, 0.8), beta=B95, zeta=Z3)),
        ("b99", r"20\% shortfall, $\beta=0.99^{15}$", econ(N, E_imposed(N, 0.8), beta=B99, zeta=Z3)),
        ("dep6", r"20\% shortfall, depreciation 6\%/yr", econ(N, E_imposed(N, 0.8), zeta=Z6)),
        ("PANEL", None, None),
        ("c1", r"Japan path, $\bar e\phi=1$", econ(N, E_cohort(N, 1.0))),
        ("c889", r"Japan path, pooled, $\bar e\phi=0.889$", econ(N, E_cohort(N, k["J"]))),
        ("c8", r"Japan path, constrained, $\bar e\phi=0.8$", econ(N, E_cohort(N, 0.8))),
        ("trough", r"Trough then recovery, $\bar e\phi=0.9$", econ(NTR, E_cohort(NTR, 0.9))),
    ]
