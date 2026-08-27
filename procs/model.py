"""OCR mesh, TCUD shape-finding, lumped pantograph, penalty contact (Chen 2024 §2)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from procs.ancf import ElementCache, Sy_row, y_from_element


@dataclass
class OCRParams:
    n_span: int = 30
    span: float = 8.0
    n_elem_per_span: int = 4
    EA: float = 1.68e8
    EI: float = 2.69e5
    rhoA: float = 7.25
    k_hanger: float = 6.0e4
    m_hanger: float = 7.0
    stagger_amp: float = 0.25
    stagger_wave: float = 224.0
    stagger: str = 'sine'  # sine | polyline | none
    joint_mass: float = 2.84
    joint_spacing: float = 12.0
    g: float = 9.80


@dataclass
class PantographParams:
    # Table 2-2. Masses 1=pan-head, 2=upper frame, 3=lower frame.
    m: tuple[float, float, float] = (10.31, 6.15, 15.30)
    k: tuple[float, float, float] = (53415.8, 6754.2, 40687.0)
    c: tuple[float, float, float] = (29.60, 0.20, 1.14)
    F_lift: float = 110.0


OCR_PRESETS = {
    1: OCRParams(EI=1.75e5, rhoA=8.1, k_hanger=6.7e7),  # 1
    2: OCRParams(span=8.5, EI=2.70e5, rhoA=7.1, k_hanger=6.0e5),  # 2
    3: OCRParams(),  # 3
}

PANTOGRAPH_PRESETS = {
    1: PantographParams(
        m=(7.12, 6.00, 5.80),
        k=(9430.0, 14100.0, 0.1),
        c=(0.0, 0.0, 70.0),
        F_lift=120.0,
    ),  # DSA380
    2: PantographParams(
        m=(7.51, 5.855, 4.645),
        k=(8380.0, 6200.0, 80.0),
        c=(0.0, 0.0, 70.0),
        F_lift=120.0,
    ),  # DSA250
    3: PantographParams(),  # TSG18F
}


def pantograph_MKC(p: PantographParams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coupled 3-DOF matrices matching (2-58), not the diagonal listing in (2-21)–(2-23)."""
    m1, m2, m3 = p.m
    k1, k2, k3 = p.k
    c1, c2, c3 = p.c
    M = np.diag([m1, m2, m3])
    K = np.array(
        [
            [k1, -k1, 0.0],
            [-k1, k1 + k2, -k2],
            [0.0, -k2, k2 + k3],
        ]
    )
    C = np.array(
        [
            [c1, -c1, 0.0],
            [-c1, c1 + c2, -c2],
            [0.0, -c2, c2 + c3],
        ]
    )
    return M, K, C


def _stagger_z(x: np.ndarray, p: OCRParams) -> np.ndarray:
    if p.stagger == 'none' or p.stagger_amp == 0.0:
        return np.zeros_like(x)
    phase = 2.0 * np.pi * x / p.stagger_wave
    if p.stagger == 'polyline':
        return p.stagger_amp * (2.0 / np.pi) * np.arcsin(np.clip(np.sin(phase), -1.0, 1.0))
    return p.stagger_amp * np.sin(phase)


def _stagger_dzdx(x: np.ndarray, p: OCRParams) -> np.ndarray:
    if p.stagger == 'none' or p.stagger_amp == 0.0:
        return np.zeros_like(x)
    if p.stagger == 'polyline':
        return np.gradient(_stagger_z(x, p), x)
    k = 2.0 * np.pi / p.stagger_wave
    return p.stagger_amp * k * np.cos(k * x)


class POCRSystem:
    def __init__(self, ocr: OCRParams | None = None, pan: PantographParams | None = None):
        self.ocr = ocr or OCRParams()
        self.pan = pan or PantographParams()
        self._build_mesh()
        self._assemble_constant()

    # 生成接触线节点、单元、自由度和设计几何
    def _build_mesh(self) -> None:
        p = self.ocr
        n_elem = p.n_span * p.n_elem_per_span
        n_node = n_elem + 1
        x = np.linspace(0.0, p.n_span * p.span, n_node)
        z = _stagger_z(x, p)
        dzdx = _stagger_dzdx(x, p)
        ds = np.sqrt(1.0 + dzdx * dzdx)
        e = np.zeros(6 * n_node)
        for i in range(n_node):
            e[6 * i : 6 * i + 3] = (x[i], 0.0, z[i])
            e[6 * i + 3 : 6 * i + 6] = (1.0 / ds[i], 0.0, dzdx[i] / ds[i])
        L = np.hypot(np.diff(x), np.diff(z))
        self.n_elem = n_elem
        self.n_node = n_node
        self.x_nodes = x
        self.e_design = e
        self.L = L
        self.ndof_c = 6 * n_node
        self.ndof_p = 3
        self.ndof = self.ndof_c + 3
        self.ip = self.ndof_c

        self.support_nodes = np.arange(0, n_node, p.n_elem_per_span)
        n_joint = int(np.floor(p.n_span * p.span / p.joint_spacing))
        joint_x = np.arange(1, n_joint + 1) * p.joint_spacing
        self.joint_nodes = np.unique(
            np.array([int(np.argmin(np.abs(x - xj))) for xj in joint_x if xj < x[-1] - 1e-9], dtype=int)
        )
        self.e_p0 = np.zeros(3)
        self.y_ref = 0.0
        self.elem_dofs = [
            np.concatenate([np.arange(6 * i, 6 * i + 6), np.arange(6 * i + 6, 6 * i + 12)]) for i in range(n_elem)
        ]
        caches: dict[float, ElementCache] = {}
        self.cache: list[ElementCache] = []
        for Li in L:
            key = round(Li, 12)
            if key not in caches:
                caches[key] = ElementCache(Li, p.EA, p.EI, p.rhoA, p.g)
            self.cache.append(caches[key])
        self.L_s = e.reshape(n_node, 6)[self.support_nodes, :3].copy()  # spring rest pos

    def _assemble_constant(self) -> None:
        p = self.ocr
        ndof, ndof_c = self.ndof, self.ndof_c
        rows, cols, data = [], [], []
        Pg = np.zeros(ndof)
        for ie, dofs in enumerate(self.elem_dofs):
            c = self.cache[ie]
            Pg[dofs] += c.Pg
            ii, jj = np.meshgrid(dofs, dofs, indexing='ij')
            rows.append(ii.ravel())
            cols.append(jj.ravel())
            data.append(c.M.ravel())
        for n in self.support_nodes:
            for a in range(3):
                rows.append(np.array([6 * n + a]))
                cols.append(np.array([6 * n + a]))
                data.append(np.array([p.m_hanger]))
        for n in self.joint_nodes:
            for a in range(3):
                rows.append(np.array([6 * n + a]))
                cols.append(np.array([6 * n + a]))
                data.append(np.array([p.joint_mass]))
        Mp, Kp, Cp = pantograph_MKC(self.pan)
        self.Kp = Kp
        self.Cp = Cp
        Pg[ndof_c] = self.pan.F_lift  # static lift already balanced in pan DOFs; see init_state
        for i in range(3):
            for j in range(3):
                rows.append(np.array([ndof_c + i]))
                cols.append(np.array([ndof_c + j]))
                data.append(np.array([Mp[i, j]]))
        self.M = sparse.coo_matrix(
            (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
            shape=(ndof, ndof),
        ).tocsc()
        self.Pg = Pg
        self._build_C_and_Kspring()

    def _build_C_and_Kspring(self) -> None:
        self.rayleigh_alpha = 0.0125
        self.rayleigh_beta = 0.0001
        kh = self.ocr.k_hanger
        self._kh = kh
        self._spring_dofs = np.array([6 * n + a for n in self.support_nodes for a in range(3)])

    def hanger_Q(self, e: np.ndarray) -> np.ndarray:
        Q = np.zeros(self.ndof)
        es = e.reshape(-1)[: self.ndof_c].reshape(self.n_node, 6)[self.support_nodes, :3]
        d = es - self.L_s
        Q[self._spring_dofs] = self._kh * d.ravel()
        Q[self.ndof_c :] += self.Kp @ (e[self.ndof_c :] - self.e_p0)
        return Q

    def elastic_Q_J_sparse(self, e: np.ndarray) -> tuple[np.ndarray, sparse.csc_matrix]:
        ndof, ndof_c = self.ndof, self.ndof_c
        Q = np.zeros(ndof)
        rows, cols, data = [], [], []
        for ie, dofs in enumerate(self.elem_dofs):
            q, j = self.cache[ie].elastic_Q_J(e[dofs])
            Q[dofs] += q
            ii, jj = np.meshgrid(dofs, dofs, indexing='ij')
            rows.append(ii.ravel())
            cols.append(jj.ravel())
            data.append(j.ravel())
        Q += self.hanger_Q(e)
        sd = self._spring_dofs
        rows.append(sd)
        cols.append(sd)
        data.append(np.full(sd.size, self._kh))
        ip = ndof_c
        ii, jj = np.meshgrid(np.arange(ip, ip + 3), np.arange(ip, ip + 3), indexing='ij')
        rows.append(ii.ravel())
        cols.append(jj.ravel())
        data.append(self.Kp.ravel())
        J = sparse.coo_matrix(
            (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
            shape=(ndof, ndof),
        ).tocsc()
        return Q, J

    def tangent_at(self, e: np.ndarray) -> sparse.csc_matrix:
        _, J = self.elastic_Q_J_sparse(e)
        return J

    def shape_find(self, tol: float = 1e-8, maxiter: int = 40) -> np.ndarray:
        """TCUD: hangers' rest length unknown, support xyz fixed at design (Chen §2.2.2)."""
        e = self.e_design.copy()
        e = np.concatenate([e, np.zeros(3)])  # dummy pan DOFs, unused here
        e = e[: self.ndof_c]
        nsup = len(self.support_nodes)
        cons = np.array([6 * n + a for n in self.support_nodes for a in range(3)])
        free = np.setdiff1d(np.arange(self.ndof_c), cons)
        self.L_s = e.reshape(self.n_node, 6)[self.support_nodes, :3].copy()
        P = self.Pg[: self.ndof_c]

        for _ in range(maxiter):
            Q, J = self._ocr_Q_J(e)
            R = P - Q
            JL = np.zeros((self.ndof_c, 3 * nsup))
            for k, n in enumerate(self.support_nodes):
                for a in range(3):
                    JL[6 * n + a, 3 * k + a] = -self._kh
            Jhat = np.hstack([J[:, free], JL])
            dU = np.linalg.solve(Jhat, R)
            de, dL = dU[: free.size], dU[free.size :]
            if np.max(np.abs(dU)) < tol:
                e[free] += de
                self.L_s += dL.reshape(nsup, 3)
                break
            e[free] += de
            self.L_s += dL.reshape(nsup, 3)
        else:
            raise RuntimeError('shape-finding did not converge')
        self.e0_c = e
        return e

    def _ocr_Q_J(self, e_c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Q = np.zeros(self.ndof_c)
        J = np.zeros((self.ndof_c, self.ndof_c))
        for ie, dofs in enumerate(self.elem_dofs):
            q, j = self.cache[ie].elastic_Q_J(e_c[dofs])
            Q[dofs] += q
            J[np.ix_(dofs, dofs)] += j
        es = e_c.reshape(self.n_node, 6)[self.support_nodes, :3]
        Q[self._spring_dofs] += self._kh * (es - self.L_s).ravel()
        J[self._spring_dofs, self._spring_dofs] += self._kh
        return Q, J

    def init_state(self, x_p: float = 0.0, kc: float = 5.30e4) -> np.ndarray:
        """Pan DOFs are displacements from static equilibrium at the starting wire height.

        Static lift is applied on the pan-head so that Mÿ + Ky = [-(F-F_l), 0, 0],
        matching the small-vibration form (2-58) and keeping mean(F) ≈ F_l.
        """
        if not hasattr(self, 'e0_c'):
            self.shape_find()
        ycw, _, _ = self.wire_y(self.e0_c, x_p)
        self.e_p0 = np.zeros(3)
        self.y_ref = ycw + self.pan.F_lift / kc
        return np.concatenate([self.e0_c, np.zeros(3)])

    def wire_y(self, e_c: np.ndarray, x_p: float) -> tuple[float, int, float]:
        """Return (y_cw, element index, ξ). ξ from X-linear interpolation."""
        x = self.x_nodes
        if x_p <= x[0]:
            ie, xi = 0, 0.0
        elif x_p >= x[-1]:
            ie, xi = self.n_elem - 1, 1.0
        else:
            i = int(np.searchsorted(x, x_p) - 1)
            i = max(0, min(i, self.n_elem - 1))
            ie = i
            xi = (x_p - x[i]) / (x[i + 1] - x[i])
        L = self.L[ie]
        y = y_from_element(e_c[self.elem_dofs[ie]], xi, L)
        return y, ie, xi

    def contact_vectors(self, x_p: float) -> tuple[np.ndarray, np.ndarray, int, float]:
        """h: unit vertical force pattern (F=1). t: gap = y_p − y_cw = t·e."""
        _, ie, xi = self.wire_y(self.e0_c if hasattr(self, 'e0_c') else self.e_design, x_p)
        L = self.L[ie]
        Sy = Sy_row(xi, L)
        dofs = self.elem_dofs[ie]
        h = np.zeros(self.ndof)
        t = np.zeros(self.ndof)
        h[dofs] += Sy  # +Y on wire
        h[self.ip] = -1.0  # −Y on pan-head
        t[dofs] -= Sy
        t[self.ip] = 1.0
        return h, t, ie, xi

    def penalty_force(self, e: np.ndarray, x_p: float, kc: float) -> float:
        ycw, _, _ = self.wire_y(e[: self.ndof_c], x_p)
        yp = e[self.ip] + self.y_ref
        gap = yp - ycw
        return kc * gap if gap >= 0.0 else 0.0

    def rayleigh_C(self, J0: sparse.spmatrix) -> sparse.csc_matrix:
        """C = αM + βJ on the full system, then overwrite pantograph block with Table 2-2."""
        C = self.rayleigh_alpha * self.M + self.rayleigh_beta * J0
        C = C.tolil()
        ip = self.ndof_c
        C[ip : ip + 3, :] = 0.0
        C[:, ip : ip + 3] = 0.0
        C[ip : ip + 3, ip : ip + 3] = self.Cp
        return C.tocsc()
