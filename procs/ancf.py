"""梯度缺失三维ANCF梁单元"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss

N_GAUSS = 5


# 标准三次Hermite插值函数
def hermite(xi: float, L: float) -> tuple[float, float, float, float]:
    x2, x3 = xi * xi, xi * xi * xi
    return (
        1.0 - 3.0 * x2 + 2.0 * x3,
        L * (xi - 2.0 * x2 + x3),
        3.0 * x2 - 2.0 * x3,
        L * (x3 - x2),
    )


def hermite_d1(xi: float, L: float) -> tuple[float, float, float, float]:
    """ds/dx, with $xi = x/L$."""
    return (
        (-6.0 * xi + 6.0 * xi * xi) / L,
        1.0 - 4.0 * xi + 3.0 * xi * xi,
        (6.0 * xi - 6.0 * xi * xi) / L,
        3.0 * xi * xi - 2.0 * xi,
    )


def hermite_d2(xi: float, L: float) -> tuple[float, float, float, float]:
    """$d^2s/dx^2$."""
    return (
        (-6.0 + 12.0 * xi) / (L * L),
        (-4.0 + 6.0 * xi) / L,
        (6.0 - 12.0 * xi) / (L * L),
        (6.0 * xi - 2.0) / L,
    )


# 三维形函数矩阵
def _S_from_s(s: tuple[float, float, float, float]) -> np.ndarray:
    S = np.zeros((3, 12))
    for a, sa in enumerate(s):
        S[:, 3 * a : 3 * a + 3] = sa * np.eye(3)
    return S


def shape_S(xi: float, L: float) -> np.ndarray:
    return _S_from_s(hermite(xi, L))


def shape_Sx(xi: float, L: float) -> np.ndarray:
    return _S_from_s(hermite_d1(xi, L))


def shape_Sxx(xi: float, L: float) -> np.ndarray:
    return _S_from_s(hermite_d2(xi, L))


# 高斯积分：5点高斯积分
def gauss_interval(L: float, n: int = N_GAUSS) -> tuple[np.ndarray, np.ndarray]:
    xi, w = leggauss(n)
    chi = 0.5 * L * (xi + 1.0)
    wt = 0.5 * L * w
    return chi, wt


class ElementCache:
    """Constant element matrices for one undeformed length L."""

    def __init__(self, L: float, EA: float, EI: float, rhoA: float, g: float = 9.81):
        self.L = L  # 单元长度
        self.EA = EA  # 轴线刚度
        # 单元上的积分点，每个积分点的权重
        chi, wt = gauss_interval(L)
        self.xi = chi / L
        self.w = wt
        self.S = [shape_S(x, L) for x in self.xi]
        self.Sx = [shape_Sx(x, L) for x in self.xi]
        self.Sxx = [shape_Sxx(x, L) for x in self.xi]
        self.D = [Sx.T @ Sx for Sx in self.Sx]  # ∂ε/∂e kernel, 12×12

        M = np.zeros((12, 12))  # 质量矩阵
        Kb = np.zeros((12, 12))  # 弯曲刚度矩阵
        Pg = np.zeros(12)  # 重力载荷向量
        gvec = np.array([0.0, -g * rhoA, 0.0])
        for S, Sxx, w in zip(self.S, self.Sxx, self.w):
            M += rhoA * (S.T @ S) * w
            Kb += EI * (Sxx.T @ Sxx) * w
            Pg += S.T @ gvec * w
        self.M = M
        self.Kb = Kb
        self.Pg = Pg

    # 轴向弹性广义内力Qa和弹性刚度Ja
    def axial_Q_J(self, e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Q = np.zeros(12)
        J = np.zeros((12, 12))
        EA = self.EA
        for Sx, D, w in zip(self.Sx, self.D, self.w):
            r_chi = Sx @ e
            eps = 0.5 * (r_chi @ r_chi - 1.0)
            De = Sx.T @ r_chi
            Q += EA * eps * De * w
            J += EA * (np.outer(De, De) + eps * D) * w
        return Q, J

    # 单元总弹性内力+切线刚度
    def elastic_Q_J(self, e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Qa, Ja = self.axial_Q_J(e)
        return Qa + self.Kb @ e, Ja + self.Kb


# 接触点处接触线竖向坐标
def y_from_element(e: np.ndarray, xi: float, L: float) -> float:
    """Contact-wire vertical coordinate at local ξ ∈ [0, 1]."""
    s1, s2, s3, s4 = hermite(xi, L)
    return s1 * e[1] + s2 * e[4] + s3 * e[7] + s4 * e[10]


# 接触几何对 DOF 的灵敏度
def Sy_row(xi: float, L: float) -> np.ndarray:
    """∂y/∂e at ξ (length-12)."""
    s1, s2, s3, s4 = hermite(xi, L)
    t = np.zeros(12)
    t[1], t[4], t[7], t[10] = s1, s2, s3, s4
    return t
