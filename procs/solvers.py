"""Newmark–β penalty solver and linear-superposition fast solver."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import factorized, spsolve
from tqdm import tqdm

from procs.model import POCRSystem

BETA, GAMMA = 0.25, 0.5


@dataclass
class SimResult:
    t: np.ndarray
    x: np.ndarray
    F: np.ndarray
    y_p: np.ndarray
    y_cw: np.ndarray
    n_newton: float = 0.0


def _newmark_coeff(M, C, dt: float):
    b, g = BETA, GAMMA
    a1 = M / (b * dt * dt) + C * (g / (b * dt))
    a2 = M / (b * dt) + C * (g / b - 1.0)
    a3 = M * (1.0 / (2.0 * b) - 1.0) + C * ((g / (2.0 * b) - 1.0) * dt)
    return a1, a2, a3


def _newmark_va(e1, e0, v0, a0, dt: float):
    b, g = BETA, GAMMA
    a1 = (e1 - e0) / (b * dt * dt) - v0 / (b * dt) - (1.0 / (2.0 * b) - 1.0) * a0
    v1 = v0 + dt * ((1.0 - g) * a0 + g * a1)
    return v1, a1


def _dP_contact(h: np.ndarray, tvec: np.ndarray, kc: float) -> sparse.csr_matrix:
    """dP/de = kc outer(h, t) while in contact. Sparse via the few nonzero rows of h, t."""
    ih = np.flatnonzero(h)
    it = np.flatnonzero(tvec)
    rows = np.repeat(ih, it.size)
    cols = np.tile(it, ih.size)
    data = kc * np.outer(h[ih], tvec[it]).ravel()
    n = h.size
    return sparse.coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()


def simulate_standard(
    sys: POCRSystem,
    v_kmh: float,
    dt: float = 1.0e-4,
    kc: float = 82300.0,
    tol: float = 1e-7,
    max_newton: int = 15,
    x0: float = 0.0,
    x1: float | None = None,
    show: bool = True,
) -> SimResult:
    """Chen §2.3.2: Newmark + Newton, ANCF tangent updated each iteration."""
    v = v_kmh / 3.6
    if x1 is None:
        x1 = float(sys.x_nodes[-1])
    nstep = int(np.ceil((x1 - x0) / max(v, 1e-12) / dt))
    e = sys.init_state(x0, kc=kc)
    J0 = sys.tangent_at(e)
    C = sys.rayleigh_C(J0)
    a1M, a2M, a3M = _newmark_coeff(sys.M, C, dt)
    vel = np.zeros(sys.ndof)
    F0, h0, _, _ = _contact_state(sys, e, x0, kc)
    Q, _ = sys.elastic_Q_J_sparse(e)
    acc = spsolve(sys.M, sys.Pg + F0 * h0 - Q)

    t = np.zeros(nstep + 1)
    xh = np.zeros(nstep + 1)
    Fh = np.zeros(nstep + 1)
    yp = np.zeros(nstep + 1)
    yw = np.zeros(nstep + 1)
    xh[0], Fh[0], yp[0] = x0, F0, e[sys.ip] + sys.y_ref
    yw[0] = sys.wire_y(e[: sys.ndof_c], x0)[0]
    nsum = 0
    steps = tqdm(range(nstep), desc='Newmark (standard)') if show else range(nstep)
    for i in steps:
        xp = min(x0 + (i + 1) * dt * v, x1)
        rhs0 = a1M @ e + a2M @ vel + a3M @ acc
        e1 = e.copy()
        for _ in range(max_newton):
            Q, J = sys.elastic_Q_J_sparse(e1)
            F, h, tvec, _ycw = _contact_state(sys, e1, xp, kc)
            P = sys.Pg + F * h
            A = J + a1M
            if F > 0.0:
                A = A - _dP_contact(h, tvec, kc)
            de = spsolve(A, P - Q - a1M @ e1 + rhs0)
            e1 = e1 + de
            nsum += 1
            if np.max(np.abs(de)) < tol:
                break
        vel, acc = _newmark_va(e1, e, vel, acc, dt)
        e = e1
        t[i + 1] = (i + 1) * dt
        xh[i + 1] = xp
        Fh[i + 1] = sys.penalty_force(e, xp, kc)
        yp[i + 1] = e[sys.ip] + sys.y_ref
        yw[i + 1] = sys.wire_y(e[: sys.ndof_c], xp)[0]
    return SimResult(t, xh, Fh, yp, yw, n_newton=nsum / max(nstep, 1))


def simulate_fast(
    sys: POCRSystem,
    v_kmh: float,
    dt: float = 1.0e-4,
    kc: float = 82300.0,
    x0: float = 0.0,
    x1: float | None = None,
    show: bool = True,
) -> SimResult:
    """freeze tangent at equilibrium, linear superposition, one LU."""
    v = v_kmh / 3.6
    if x1 is None:
        x1 = float(sys.x_nodes[-1])
    nstep = int(np.ceil((x1 - x0) / max(v, 1e-12) / dt))
    e0 = sys.init_state(x0, kc=kc)
    Q0, J0 = sys.elastic_Q_J_sparse(e0)
    C = sys.rayleigh_C(J0)
    a1M, a2M, a3M = _newmark_coeff(sys.M, C, dt)
    Jhat = (J0 + a1M).tocsc()
    solve = factorized(Jhat)
    C2 = solve(sys.Pg + J0 @ e0 - Q0)
    vel = np.zeros(sys.ndof)
    F0, h0, _, _ = _contact_state(sys, e0, x0, kc)
    acc = spsolve(sys.M, sys.Pg + F0 * h0 - Q0)
    e = e0.copy()

    t = np.zeros(nstep + 1)
    xh = np.zeros(nstep + 1)
    Fh = np.zeros(nstep + 1)
    yp = np.zeros(nstep + 1)
    yw = np.zeros(nstep + 1)
    xh[0], Fh[0], yp[0] = x0, F0, e[sys.ip] + sys.y_ref
    yw[0] = sys.wire_y(e[: sys.ndof_c], x0)[0]

    steps = tqdm(range(nstep), desc='Newmark (fast)') if show else range(nstep)
    for i in steps:
        xp = min(x0 + (i + 1) * dt * v, x1)
        C1 = solve(a1M @ e + a2M @ vel + a3M @ acc)
        h, tvec, _, _ = sys.contact_vectors(xp)
        E = solve(h)
        # (3-3) closed form of the inner Newton: e = C1+C2 + F E, F = kc max(t·e, 0)
        e_free = C1 + C2
        gap_free = float(tvec @ e_free) + sys.y_ref
        E_gap = float(tvec @ E)
        denom = 1.0 - kc * E_gap
        F = kc * gap_free / denom if denom != 0.0 else 0.0
        if F < 0.0:
            F = 0.0
            e1 = e_free
        else:
            e1 = e_free + F * E
        vel, acc = _newmark_va(e1, e, vel, acc, dt)
        e = e1
        t[i + 1] = (i + 1) * dt
        xh[i + 1] = xp
        Fh[i + 1] = F
        yp[i + 1] = e[sys.ip] + sys.y_ref
        yw[i + 1] = sys.wire_y(e[: sys.ndof_c], xp)[0]
    return SimResult(t, xh, Fh, yp, yw, n_newton=1.0)


def _contact_state(sys: POCRSystem, e: np.ndarray, x_p: float, kc: float):
    F = sys.penalty_force(e, x_p, kc)
    h, tvec, _, _ = sys.contact_vectors(x_p)
    ycw = sys.wire_y(e[: sys.ndof_c], x_p)[0]
    return F, h, tvec, ycw


def filter_20hz(F: np.ndarray, dt: float) -> np.ndarray:
    """Sixth-order single-pass Butterworth filter with a steady initial state."""
    from scipy.signal import butter, sosfilt, sosfilt_zi

    fs = 1.0 / dt
    if fs <= 40.0:
        return F
    sos = butter(6, 20.0, fs=fs, output='sos')
    zi = sosfilt_zi(sos) * F[0]
    return sosfilt(sos, F, zi=zi)[0]


def contact_stats(F: np.ndarray, x: np.ndarray, span: float, n_span: int, dt: float) -> dict:
    """Statistics for the full run and the window after skipping eight spans at each end."""
    Ff = filter_20hz(F, dt)
    x0, x1 = 8 * span, (n_span - 8) * span
    m = (x >= x0) & (x <= x1)
    if not np.any(m):
        m = np.ones_like(x, dtype=bool)

    def summary(s: np.ndarray) -> dict[str, float]:
        return {
            'mean': float(np.mean(s)),
            'std': float(np.std(s, ddof=1)),
            'max': float(np.max(s)),
            'min': float(np.min(s)),
        }

    return {
        'F_filt': Ff,
        'stable_mask': m,
        'full': {'raw': summary(F), 'filtered': summary(Ff)},
        'stable': {'raw': summary(F[m]), 'filtered': summary(Ff[m])},
    }
