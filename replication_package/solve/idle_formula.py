"""Closed forms of the cutoff when records may sit idle.
"""
from __future__ import annotations

import numpy as np


def _blocks(P, d):
    rows = P.rows
    return {k: np.asarray(d[rows[k]], float) for k in ("keep", "teach", "access", "positions", "mentor", "carry")}


def closed_form(P, base, d):
    assert getattr(P, "idle", False), "idle records only"
    t = P.t
    lam, wage = base["lam"], base["trace"]["F_L"]
    grad = P.gradients(lam, wage)[1]
    price = lam * (P.s * wage * P.k + P.xibar)
    b = _blocks(P, d)
    gam = np.maximum(b["mentor"], 0.0)
    m = P.m
    psi = grad[2 * t:3 * t] - P.phi * m * gam
    A = (1 - m) * b["keep"] + m * b["teach"]
    rec_time = P.a * (gam + price)
    x = P.cont_R * P.sR
    eta = np.maximum(psi, 0.0)
    sig, rho_next = np.zeros(t), 0.0
    for j in range(t - 1, -1, -1):
        sig[j] = eta[j] - b["positions"][j] + x[j] * rho_next
        rho_next = max(0.0, sig[j])
    ratio = (sig - A - rec_time) / lam
    return max(0.0, float(ratio.max())), int(np.argmax(ratio)), dict(psi=psi, eta=eta, sig=sig, A=A, rec_time=rec_time, iota=b["positions"])


def lp_block_residuals(P, base, cstar_goods, mult_goods):
    t, nrb = P.t, P.nrb
    lam = base["lam"]
    d = mult_goods[:nrb * t] * np.tile(lam, nrb)
    cbar = float(mult_goods[-1])
    b = _blocks(P, d)
    grad = P.gradients(lam, base["trace"]["F_L"])[1]
    gam = b["mentor"]
    price = lam * (P.s * base["trace"]["F_L"] * P.k + P.xibar)
    psi = grad[2 * t:3 * t] - P.phi * P.m * gam
    eta, iota, rho = b["access"], b["positions"], b["carry"]
    x = P.cont_R * P.sR
    rho_next = np.r_[rho[1:], 0.0]
    sig = eta - iota + x * rho_next
    A = (1 - P.m) * b["keep"] + P.m * b["teach"]
    rhs = cbar * lam + A + P.a * (gam + price)
    viol = dict(eta_ge_psi=float(np.max((psi - eta) / lam)), eta_ge_0=float(np.max(-eta / lam)),
                rho_prev_ge_sig=float(np.max((sig[1:] - rho[1:]) / lam[1:])), rho_ge_0=float(np.max(-rho / lam)),
                sig_le_rhs=float(np.max((sig - rhs) / lam)))
    cf, date, _ = closed_form(P, base, d)
    return dict(cbar=cbar, cstar_lp=float(cstar_goods), closed_form_at_lp_multipliers=cf, closed_form_date=date,
                binding=int(np.argmax((sig - A - P.a * (gam + price)) / lam)), violations=viol,
                max_violation=max(viol.values()))


def all_forms(P, base):
    grad = P.gradients(base["lam"], base["trace"]["F_L"])[1]
    lp, _ = P.tangent(grad, "none")
    d_lp = np.maximum(0, -lp.ineqlin.marginals)
    d_cl = np.maximum(0, np.asarray(base["cap_duals"], float))
    out = {}
    for tag, d in (("lp", d_lp), ("clarabel", d_cl)):
        c, date, s = closed_form(P, base, d)
        out[tag] = c
        out[tag + "_date"] = date
        out[tag + "_psi_negative_dates"] = int(np.sum(s["psi"] / base["lam"] < -1e-10))
    return out
