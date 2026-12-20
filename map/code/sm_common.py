#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared constants, loggers and SM running utilities for the frame audit paper."""
import json
import logging
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(ROOT, "logs")
OUT = os.path.join(ROOT, "outputs")
FIG = os.path.join(ROOT, "figures")

# --- PDG-scale inputs (PDG 2024; see paper Appendix A) -----------------------
MZ = 91.1876                 # GeV
ALPHA_EM_INV_MZ = 127.930    # alpha_em^{-1}(M_Z), +-0.008 (hadronic)
ALPHA_EM_INV_0 = 137.035999  # alpha_em^{-1}(0)
SIN2_MS = 0.23122            # sin^2 theta_W, MS-bar at M_Z
SIN2_OS = 0.22305            # on-shell sin^2 theta_W
ALPHA_S_MZ = 0.1180          # alpha_s(M_Z), 5-flavor MS-bar
ALPHA_S_MZ_ERR = 0.0009
MT_POLE = 172.57             # GeV
MT_MS = 162.5                # m_t(m_t), MS-bar
MB_MS = 4.18

# --- SM 1- and 2-loop coefficients (GUT normalization alpha_1=(5/3)alpha_Y) ---
B1L = np.array([41.0 / 10.0, -19.0 / 6.0, -7.0])
B2L = np.array([
    [199.0 / 50.0, 27.0 / 10.0, 44.0 / 5.0],
    [9.0 / 10.0, 35.0 / 6.0, 12.0],
    [11.0 / 10.0, 9.0 / 2.0, -26.0],
])


def sm_alpha0():
    """alpha_1, alpha_2, alpha_3 at M_Z in the GUT-normalized MS-bar convention."""
    a_em = 1.0 / ALPHA_EM_INV_MZ
    a1 = (5.0 / 3.0) * a_em / (1.0 - SIN2_MS)
    a2 = a_em / SIN2_MS
    a3 = ALPHA_S_MZ
    return np.array([a1, a2, a3])


def sm_rge(t, u, two_loop=True):
    """du_i/dt = -b_i/(2pi) - (1/8pi^2) sum_j B_ij / u_j."""
    u = np.asarray(u, dtype=complex)
    rhs = -B1L / (2.0 * np.pi)
    if two_loop:
        rhs = rhs - (B2L @ (1.0 / u)) / (8.0 * np.pi ** 2)
    return rhs


def run_sm(u0, t_end, two_loop=True, npts=400):
    t_eval = np.linspace(0.0, t_end, npts)
    sol = solve_ivp(lambda t, y: sm_rge(t, y, two_loop), (0.0, t_end),
                    np.asarray(u0, dtype=complex), t_eval=t_eval,
                    rtol=1e-11, atol=1e-14, method="DOP853")
    if not sol.success:
        raise RuntimeError("SM ODE failed: " + sol.message)
    return t_eval, sol.y


def get_logger(name):
    """Logger writing to logs/<name>.log and stdout, with a fixed format."""
    os.makedirs(LOGS, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(os.path.join(LOGS, name + ".log"), mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    log.addHandler(sh)
    log.addHandler(fh)
    return log


def dump(name, obj):
    path = os.path.join(OUT, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    return path
