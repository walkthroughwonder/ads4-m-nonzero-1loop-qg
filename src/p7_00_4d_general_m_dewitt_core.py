#!/usr/bin/env python3
"""
Paper VII — Gate P7-00 (`p7_00_4d_general_m_dewitt_core.py`):
=============================================================
100% standalone, zero-FD (ComplexDual), cancellation-free, general-(n_tau, m_phi)
14-component 4D Kerr-Newman-AdS4 / Flat-Kerr DeWitt-Metric Two-Parameter R_xi
Operator Core + Exact Analytic 5-Component Covariant Ghost Core K_cov.

Key upgrades for arbitrary azimuthal quantum number m_phi in Z:
  1. Exact simultaneous (bolt b, polar s) helicity basis U14 (14x14) and U5 (5x5)
     with exact similarity inverses U14_inv, U5_inv (||U14_inv @ U14 - I|| < 1e-16),
     diagonalizing ALL three regular-singular centrifugal operators simultaneously:
       - Horizon bolt (r -> r_+):      m_B = |n_tau + b|
       - North pole   (u = cos th -> +1): p_N = |m_phi + s|
       - South pole   (u = cos th -> -1): p_S = |m_phi - s|
  2. Full polar Chebyshev-Gauss grid u in (-1, 1) (preserving independent North/South
     exponents when m_phi != 0) paired with folded radial compactification y in (0, 1).
  3. Exact zero-FD analytical composition of:
       O_phys             = O_14 + G_tilde B_dec
       O_dec(xi_g, xi_A)  = O_phys - G_tilde Xi B_dec
       O_cov(xi_g, xi_A)  = O_phys - G_lift  Xi B_cov
       K_cov              = -B_cov G_lift
  4. Non-circular algebraic & symmetry oracles (Gate P7-00):
       P7-00A: Background Einstein-Maxwell-Lambda + Bianchi residuals < 1e-13
               across real KN-AdS4, flat Kerr, and complexified CCMM saddle.
       P7-00B: Exact 2D gauge/Bianchi identities O_phys G_lift = 0, B_cov O_phys = 0,
               B_cov O_cov(xi) = K_cov Xi B_cov at both (1,1) and non-commuting (0.4, 2.5)
               for nonzero m_phi = +1, +2 (and 0), plus exact bolt/North/South Frobenius
               exponent diagonalization check.
       P7-00C: 10-digit exact SO(3) multiplet degeneracy oracle on static RN-AdS4
               across m_phi in {-1, 0, +1} (and m_phi = +2 for l = 2).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigs

SYM_PAIRS = [
    (0, 0), (1, 1), (2, 2), (3, 3),
    (1, 2), (0, 3), (0, 1),
    (0, 2), (1, 3), (2, 3),
]
PAIR_TO_SYM = {}
for _idx, (_a, _b) in enumerate(SYM_PAIRS):
    PAIR_TO_SYM[(_a, _b)] = _idx
    PAIR_TO_SYM[(_b, _a)] = _idx

SQRT2 = math.sqrt(2.0)
INV_SQRT2 = 1.0 / SQRT2


class ComplexDual:
    """First-order forward-mode dual number over C (zero-FD exact derivatives)."""
    __slots__ = ("v", "d")

    def __init__(self, v, d=0.0):
        self.v = complex(v)
        self.d = complex(d)

    def __add__(self, o):
        return ComplexDual(self.v + o.v, self.d + o.d) if isinstance(o, ComplexDual) else ComplexDual(self.v + o, self.d)

    def __radd__(self, o):
        return ComplexDual(o + self.v, self.d)

    def __sub__(self, o):
        return ComplexDual(self.v - o.v, self.d - o.d) if isinstance(o, ComplexDual) else ComplexDual(self.v - o, self.d)

    def __rsub__(self, o):
        return ComplexDual(o - self.v, -self.d)

    def __neg__(self):
        return ComplexDual(-self.v, -self.d)

    def __mul__(self, o):
        return ComplexDual(self.v * o.v, self.d * o.v + self.v * o.d) if isinstance(o, ComplexDual) else ComplexDual(self.v * o, self.d * o)

    def __rmul__(self, o):
        return ComplexDual(o * self.v, o * self.d)

    def __truediv__(self, o):
        if isinstance(o, ComplexDual):
            return ComplexDual(self.v / o.v, (self.d * o.v - self.v * o.d) / (o.v * o.v))
        return ComplexDual(self.v / o, self.d / o)

    def __rtruediv__(self, o):
        return ComplexDual(o / self.v, -o * self.d / (self.v * self.v))

    def sqrt(self):
        sv = np.sqrt(self.v)
        return ComplexDual(sv, self.d / (2.0 * sv))


def cheb_lobatto(N: int, lo: float, hi: float):
    j = np.arange(N)
    z = np.cos(np.pi * j / (N - 1))
    c = np.ones(N); c[0] = 2.0; c[-1] = 2.0
    c = c * ((-1.0) ** j)
    X = z[:, None]
    D = (c[:, None] / c[None, :]) / (X - X.T + np.eye(N))
    D = D - np.diag(np.sum(D, axis=1))
    x = 0.5 * (lo + hi) + 0.5 * (hi - lo) * z
    idx = np.argsort(x)
    x = x[idx]
    D = D[np.ix_(idx, idx)] * (2.0 / (hi - lo))
    return x, D


def cheb_folded_radial(Ny: int):
    """Folded radial Chebyshev-Lobatto grid on y in (0, 1) with exact parity at y=0 and Dirichlet at y=1."""
    M_full = 2 * Ny + 1
    k = np.arange(M_full + 1)
    x = np.cos(np.pi * k / M_full)
    c = np.ones(M_full + 1); c[0] = c[-1] = 2.0
    c *= (-1.0) ** k
    X = np.tile(x, (M_full + 1, 1)).T
    D1 = np.outer(c, 1.0 / c) / (X - X.T + np.eye(M_full + 1))
    D1 -= np.diag(np.sum(D1, axis=1))
    D2 = D1 @ D1
    pos = np.arange(Ny, 0, -1)
    neg = M_full - pos
    y = x[pos]
    D1_ev = D1[np.ix_(pos, pos)] + D1[np.ix_(pos, neg)]
    D2_ev = D2[np.ix_(pos, pos)] + D2[np.ix_(pos, neg)]
    D1_od = D1[np.ix_(pos, pos)] - D1[np.ix_(pos, neg)]
    D2_od = D2[np.ix_(pos, pos)] - D2[np.ix_(pos, neg)]
    return y, D1_ev, D2_ev, D1_od, D2_od


def clenshaw_curtis_folded(Ny: int):
    """Exact Clenshaw-Curtis quadrature weights on folded Chebyshev-Lobatto nodes y in (0, 1)."""
    N = 2 * Ny + 1
    theta = math.pi * np.arange(N + 1) / N
    w = np.zeros(N + 1)
    ii = np.arange(1, N)
    v = np.ones(N - 1)
    for k in range(1, (N - 1) // 2 + 1):
        v -= 2.0 * np.cos(2.0 * k * theta[ii]) / (4.0 * k * k - 1.0)
    w[ii] = 2.0 * v / N
    w[0] = w[N] = 1.0 / (N * N - 1.0) if N % 2 == 0 else 1.0 / (N * N)
    pos = np.arange(Ny, 0, -1)
    return w[pos]


def cheb_gauss_polar_full(Nu: int):
    """Full Chebyshev-Gauss nodes u = cos(theta) in (-1, 1) with exact D1, D2, and quadrature weights."""
    k = np.arange(Nu)
    th = (2.0 * k + 1.0) * math.pi / (2.0 * Nu)
    u = np.cos(th)
    w = ((-1.0) ** k) * np.sin(th)
    diff = u[:, None] - u[None, :]
    np.fill_diagonal(diff, 1.0)
    D1 = (w[None, :] / w[:, None]) / diff
    np.fill_diagonal(D1, 0.0)
    D1 -= np.diag(np.sum(D1, axis=1))
    D2 = D1 @ D1
    wu = (math.pi / Nu) * np.sin(th)
    return u, D1, D2, wu


def build_U14_helicity():
    """Exact simultaneous (bolt b, polar s) helicity eigenbasis U14 (14x14) and its exact inverse U14_inv.
    Columns span:
      0..1: (b=+2,0), (-2,0)           [h00 - h11 +/- 2i h01]
      2..3: (0,0), (0,0)               [h00 + h11, h22 + h33]
      4..5: (0,+2), (0,-2)             [h22 - h33 +/- 2i h23]
      6..9: (+1,+1),(+1,-1),(-1,+1),(-1,-1)  [(e0+/-ie1) x (e2+/-ie3)]
      10..11: (+1,0), (-1,0)           [a~0 +/- i a~1]
      12..13: (0,+1), (0,-1)           [a~2 +/- i a~3]
    """
    U = np.zeros((14, 14), dtype=np.complex128)
    s2 = INV_SQRT2
    U[0, 0] = 0.5; U[1, 0] = -0.5; U[6, 0] = +0.5j
    U[0, 1] = 0.5; U[1, 1] = -0.5; U[6, 1] = -0.5j
    U[0, 2] = s2;  U[1, 2] = +s2
    U[2, 3] = s2;  U[3, 3] = +s2
    U[2, 4] = 0.5; U[3, 4] = -0.5; U[9, 4] = +0.5j
    U[2, 5] = 0.5; U[3, 5] = -0.5; U[9, 5] = -0.5j
    U[7, 6] = 0.5; U[5, 6] = +0.5j; U[4, 6] = +0.5j; U[8, 6] = -0.5
    U[7, 7] = 0.5; U[5, 7] = -0.5j; U[4, 7] = +0.5j; U[8, 7] = +0.5
    U[7, 8] = 0.5; U[5, 8] = +0.5j; U[4, 8] = -0.5j; U[8, 8] = +0.5
    U[7, 9] = 0.5; U[5, 9] = -0.5j; U[4, 9] = -0.5j; U[8, 9] = -0.5
    U[10, 10] = s2; U[11, 10] = +s2 * 1j
    U[10, 11] = s2; U[11, 11] = -s2 * 1j
    U[12, 12] = s2; U[13, 12] = +s2 * 1j
    U[12, 13] = s2; U[13, 13] = -s2 * 1j
    bs = [
        (+2, 0), (-2, 0), (0, 0), (0, 0), (0, +2), (0, -2),
        (+1, +1), (+1, -1), (-1, +1), (-1, -1),
        (+1, 0), (-1, 0), (0, +1), (0, -1),
    ]
    U_inv = np.linalg.inv(U)
    assert np.max(np.abs(U_inv @ U - np.eye(14))) < 1e-14
    return U, U_inv, bs


def build_U5_helicity():
    """Exact simultaneous (bolt b, polar s) helicity eigenbasis U5 (5x5) and its exact inverse U5_inv."""
    U = np.zeros((5, 5), dtype=np.complex128)
    s2 = INV_SQRT2
    U[0, 0] = s2; U[1, 0] = +s2 * 1j
    U[0, 1] = s2; U[1, 1] = -s2 * 1j
    U[2, 2] = s2; U[3, 2] = +s2 * 1j
    U[2, 3] = s2; U[3, 3] = -s2 * 1j
    U[4, 4] = 1.0
    bs = [(+1, 0), (-1, 0), (0, +1), (0, -1), (0, 0)]
    U_inv = np.linalg.inv(U)
    assert np.max(np.abs(U_inv @ U - np.eye(5))) < 1e-14
    return U, U_inv, bs


U14_HEL, U14_INV, BS14 = build_U14_helicity()
U5_HEL, U5_INV, BS5 = build_U5_helicity()


def build_4d_dewitt_metric_14():
    """Exact 14x14 DeWitt supermetric G_DW in SYM_PAIRS + a~_c ordering."""
    G = np.zeros((14, 14), dtype=np.float64)
    G[:4, :4] = np.eye(4) - 0.5 * np.ones((4, 4))
    for k in range(4, 10):
        G[k, k] = 2.0
    for k in range(10, 14):
        G[k, k] = 1.0
    return G


def build_S_dual_14():
    """Exact (k_tau, m_phi) -> (-k_tau, -m_phi) bilinear pairing sign matrix S_dual on raw14."""
    return np.diag([
        +1.0, +1.0, +1.0, +1.0,
        +1.0, +1.0, -1.0,
        -1.0, -1.0, +1.0,
        +1.0, -1.0, -1.0, +1.0,
    ])


def q_ext_kn_ads4(rp: float, a: float, L_ads: float | None = 1.0) -> float:
    invL2 = 0.0 if (L_ads is None or np.isinf(L_ads)) else 1.0 / (L_ads * L_ads)
    q2 = rp * rp * (1.0 + 3.0 * rp * rp * invL2) - a * a * (1.0 - rp * rp * invL2)
    return math.sqrt(max(0.0, q2))


def q_for_target_TH(rp: float, a: float, L_ads: float | None, T_target: float) -> float:
    kap = 2.0 * math.pi * T_target
    invL2 = 0.0 if (L_ads is None or np.isinf(L_ads)) else 1.0 / (L_ads * L_ads)
    q2 = (
        rp * rp * (1.0 + 3.0 * rp * rp * invL2)
        - a * a * (1.0 - rp * rp * invL2)
        - 2.0 * rp * (rp * rp + a * a) * kap
    )
    assert q2 >= -1e-14, f"Unreachable T={T_target}: q2={q2}"
    return math.sqrt(max(0.0, q2))


def a_for_q_and_TH(rp: float, q: float, T_target: float, L_ads: float | None = 1.0) -> float:
    invL2 = 0.0 if (L_ads is None or np.isinf(L_ads)) else 1.0 / (L_ads * L_ads)
    kap = 2.0 * math.pi * T_target
    num = rp * rp * (1.0 + 3.0 * rp * rp * invL2) - q * q - 2.0 * (rp ** 3) * kap
    den = (1.0 - rp * rp * invL2) + 2.0 * rp * kap
    assert num >= -1e-14, f"Unreachable (q={q}, T={T_target}): num={num}"
    return math.sqrt(max(0.0, num / den))


class KNAdS4DeWittGeometry:
    """Cancellation-free Euclidean 4D Kerr-Newman-AdS4 / Flat-Kerr geometry supporting
    real (r_+, a, q), complex CCMM saddles (r_+, a, q in C), and arbitrary (n_tau, m_phi)."""

    def __init__(self, rp, a, q, L_ads: float | None = 1.0):
        self.is_complex = any(isinstance(x, (complex, np.complexfloating)) for x in (rp, a, q))
        if self.is_complex:
            self.rp = complex(rp); self.a = complex(a); self.q = complex(q)
        else:
            self.rp = float(rp); self.a = float(a); self.q = float(q)
        self.L_ads = None if (L_ads is None or np.isinf(L_ads)) else float(L_ads)
        self.invL2 = 0.0 if self.L_ads is None else 1.0 / (self.L_ads * self.L_ads)
        self.Lambda = -3.0 * self.invL2

        self.a_sq = self.a * self.a
        self.q_sq = self.q * self.q
        self.ia = 1.0j * self.a
        self.Xi = 1.0 - self.a_sq * self.invL2

        self.M = ((self.rp * self.rp + self.a_sq) * (1.0 + self.rp * self.rp * self.invL2) + self.q_sq) / (2.0 * self.rp)
        self.dDr_rp = (
            self.rp * self.rp * (1.0 + 3.0 * self.rp * self.rp * self.invL2)
            - self.a_sq * (1.0 - self.rp * self.rp * self.invL2)
            - self.q_sq
        ) / self.rp
        self.kappa = self.dDr_rp / (2.0 * (self.rp * self.rp + self.a_sq))
        self.T_H = self.kappa / (2.0 * math.pi)
        self.Omega_H_co = self.a * self.Xi / (self.rp * self.rp + self.a_sq)
        self.Omega_H = self.a * (1.0 + self.rp * self.rp * self.invL2) / (self.rp * self.rp + self.a_sq)
        self.Phi_e = self.q * self.rp / (self.rp * self.rp + self.a_sq)
        self.S_BH = math.pi * (self.rp * self.rp + self.a_sq) / self.Xi
        self.J_adm = self.M * self.a / (self.Xi * self.Xi)
        self.Q_adm = self.q / self.Xi

    def _geom_and_F_dual(self, r_d: ComplexDual, u_d: ComplexDual):
        a_sq = self.a_sq; ia = self.ia; invL2 = self.invL2; Xi = self.Xi
        rp = self.rp; OmH = self.Omega_H_co
        u_rad = r_d - rp
        Dr = u_rad * (
            self.dDr_rp
            + (1.0 + (a_sq + 6.0 * rp * rp) * invL2) * u_rad
            + (4.0 * rp * invL2) * u_rad * u_rad
            + invL2 * u_rad * u_rad * u_rad
        )
        Du = (1.0 - u_d * u_d) * (1.0 - a_sq * invL2 * u_d * u_d)
        Sig = r_d * r_d + a_sq * u_d * u_d
        r2pa2 = r_d * r_d + a_sq
        om_u2 = 1.0 - u_d * u_d

        f0 = (Dr / Sig).sqrt(); f1 = (Sig / Dr).sqrt()
        f2 = (Sig / Du).sqrt(); f3 = (Du / Sig).sqrt()

        iOm = 1.0j * OmH
        B = (ia / Xi) * om_u2
        A = 1.0 + B * iOm
        D = r2pa2 / Xi
        C = (ia / (rp * rp + a_sq)) * u_rad * (2.0 * rp + u_rad)

        e00 = f0 * A; e03 = f0 * B
        e30 = f3 * C; e33 = f3 * D

        dDr_dr = (
            self.dDr_rp
            + 2.0 * (1.0 + (a_sq + 6.0 * rp * rp) * invL2) * u_rad
            + 12.0 * rp * invL2 * u_rad * u_rad
            + 4.0 * invL2 * u_rad * u_rad * u_rad
        )
        dDu_du = -2.0 * u_d * (1.0 + a_sq * invL2 * (1.0 - 2.0 * u_d * u_d))
        dSig_dr = 2.0 * r_d; dSig_du = 2.0 * a_sq * u_d

        df0_dr = 0.5 * f0 * (dDr_dr / Dr - dSig_dr / Sig)
        df0_du = -0.5 * f0 * (dSig_du / Sig)
        df1_dr = -0.5 * f1 * (dDr_dr / Dr - dSig_dr / Sig)
        df1_du = 0.5 * f1 * (dSig_du / Sig)
        df2_dr = 0.5 * f2 * (dSig_dr / Sig)
        df2_du = 0.5 * f2 * (dSig_du / Sig - dDu_du / Du)
        df3_dr = -0.5 * f3 * (dSig_dr / Sig)
        df3_du = 0.5 * f3 * (dDu_du / Du - dSig_du / Sig)

        dB_du = -2.0 * (ia / Xi) * u_d
        dA_du = dB_du * iOm
        dD_dr = (2.0 / Xi) * r_d
        dC_dr = dD_dr * iOm

        def set_d(mv, md, i, j, val):
            mv[i, j] = val.v; md[i, j] = val.d

        e_v = np.zeros((4, 4), dtype=np.complex128); e_d = np.zeros((4, 4), dtype=np.complex128)
        set_d(e_v, e_d, 0, 0, e00); set_d(e_v, e_d, 0, 3, e03)
        set_d(e_v, e_d, 1, 1, f1);  set_d(e_v, e_d, 2, 2, f2)
        set_d(e_v, e_d, 3, 0, e30); set_d(e_v, e_d, 3, 3, e33)

        der_v = np.zeros((4, 4), dtype=np.complex128); der_d = np.zeros((4, 4), dtype=np.complex128)
        deu_v = np.zeros((4, 4), dtype=np.complex128); deu_d = np.zeros((4, 4), dtype=np.complex128)
        set_d(der_v, der_d, 0, 0, df0_dr * A);              set_d(der_v, der_d, 0, 3, df0_dr * B)
        set_d(der_v, der_d, 1, 1, df1_dr);                  set_d(der_v, der_d, 2, 2, df2_dr)
        set_d(der_v, der_d, 3, 0, df3_dr * C + f3 * dC_dr); set_d(der_v, der_d, 3, 3, df3_dr * D + f3 * dD_dr)

        set_d(deu_v, deu_d, 0, 0, df0_du * A + f0 * dA_du); set_d(deu_v, deu_d, 0, 3, df0_du * B + f0 * dB_du)
        set_d(deu_v, deu_d, 1, 1, df1_du);                  set_d(deu_v, deu_d, 2, 2, df2_du)
        set_d(deu_v, deu_d, 3, 0, df3_du * C);              set_d(deu_v, deu_d, 3, 3, df3_du * D)

        det03 = e00 * e33 - e03 * e30
        ei_v = np.zeros((4, 4), dtype=np.complex128); ei_d = np.zeros((4, 4), dtype=np.complex128)
        set_d(ei_v, ei_d, 0, 0,  e33 / det03); set_d(ei_v, ei_d, 0, 3, -e03 / det03)
        set_d(ei_v, ei_d, 1, 1,  1.0 / f1);    set_d(ei_v, ei_d, 2, 2,  1.0 / f2)
        set_d(ei_v, ei_d, 3, 0, -e30 / det03); set_d(ei_v, ei_d, 3, 3,  e00 / det03)

        de_v = np.zeros((4, 4, 4), dtype=np.complex128); de_d = np.zeros((4, 4, 4), dtype=np.complex128)
        de_v[1] = der_v; de_d[1] = der_d
        de_v[2] = deu_v; de_d[2] = deu_d

        curl_v = de_v - np.transpose(de_v, (2, 1, 0))
        curl_d = de_d - np.transpose(de_d, (2, 1, 0))

        gam_v = -np.einsum("man,mb,nc->bca", curl_v, ei_v, ei_v)
        gam_d = -(
            np.einsum("man,mb,nc->bca", curl_d, ei_v, ei_v)
            + np.einsum("man,mb,nc->bca", curl_v, ei_d, ei_v)
            + np.einsum("man,mb,nc->bca", curl_v, ei_v, ei_d)
        )

        om_v = 0.5 * (np.transpose(gam_v, (0, 2, 1)) + np.transpose(gam_v, (1, 0, 2)) - np.transpose(gam_v, (2, 1, 0)))
        om_d = 0.5 * (np.transpose(gam_d, (0, 2, 1)) + np.transpose(gam_d, (1, 0, 2)) - np.transpose(gam_d, (2, 1, 0)))

        Sig2 = Sig * Sig
        F01 = (1.0j * self.q) * (r_d * r_d - a_sq * u_d * u_d) / Sig2
        F23 = (2.0 * self.a * self.q) * r_d * u_d / Sig2
        F_v = np.zeros((4, 4), dtype=np.complex128); F_d = np.zeros((4, 4), dtype=np.complex128)
        set_d(F_v, F_d, 0, 1, F01); set_d(F_v, F_d, 1, 0, -F01)
        set_d(F_v, F_d, 2, 3, F23); set_d(F_v, F_d, 3, 2, -F23)

        return e_v, ei_v, ei_d, gam_v, om_v, om_d, F_v, F_d

    def full_geom_at_point(self, r, u):
        e, einv, deinv_dr, gam, om, dom_dr, F, dF_dr = self._geom_and_F_dual(ComplexDual(r, 1.0), ComplexDual(u, 0.0))
        _, _,    deinv_du, _,   _,  dom_du, _, dF_du = self._geom_and_F_dual(ComplexDual(r, 0.0), ComplexDual(u, 1.0))

        ec_om = np.zeros((4, 4, 4, 4), dtype=np.complex128)
        ec_om[1] = einv[1, 1] * dom_dr
        ec_om[2] = einv[2, 2] * dom_du
        R = (
            np.transpose(ec_om, (2, 3, 0, 1))
            - np.transpose(ec_om, (2, 3, 1, 0))
            + np.einsum("cae,deb->abcd", om, om)
            - np.einsum("dae,ceb->abcd", om, om)
            - np.einsum("cde,eab->abcd", gam, om)
        )
        ec_F = np.zeros((4, 4, 4), dtype=np.complex128)
        ec_F[1] = einv[1, 1] * dF_dr
        ec_F[2] = einv[2, 2] * dF_du
        nabla_F = ec_F + np.einsum("cad,db->cab", om, F) + np.einsum("cbd,ad->cab", om, F)
        F2 = np.einsum("cd,cd->", F, F)
        T_em = 2.0 * np.einsum("ac,bc->ab", F, F) - 0.5 * F2 * np.eye(4, dtype=np.complex128)
        return e, einv, gam, om, deinv_dr, deinv_du, dom_dr, dom_du, R, F, dF_dr, dF_du, nabla_F, T_em

    def background_residuals(self, r, u):
        """Return (einstein_err, maxwell_err, bianchi_err) at (r, u)."""
        _, _, _, _, _, _, _, _, R, F, _, _, nabla_F, T_em = self.full_geom_at_point(r, u)
        Ric = np.einsum("abad->bd", R)
        ein = Ric - self.Lambda * np.eye(4, dtype=np.complex128) - T_em
        divF = np.einsum("cca->a", nabla_F)
        bianchi = nabla_F + np.transpose(nabla_F, (1, 2, 0)) + np.transpose(nabla_F, (2, 0, 1))
        return float(np.max(np.abs(ein))), float(np.max(np.abs(divF))), float(np.max(np.abs(bianchi)))

    def rxi_14x14_coeffs(self, r, u, n_tau: int, m_phi: int = 0, xi_g: float = 1.0, xi_A: float = 1.0):
        """Return exact zero-FD analytically-composed 14x14 PDE coefficients (C_rr, C_ru, C_uu, C_r, C_u, C_0)
        for O_14, O_phys, O_dec, O_cov, exact 5x5 analytic ghost K_cov = -B_cov G_lift, and first-order B, G."""
        (e, einv, gam, om, deinv_dr, deinv_du, dom_dr, dom_du,
         R, F, dF_dr, dF_du, nabla_F, T_em) = self.full_geom_at_point(r, u)

        ik_tau = 1.0j * n_tau * self.kappa
        ik_phi = 1.0j * m_phi

        s = np.zeros(4, dtype=np.complex128)
        ds_dr = np.zeros(4, dtype=np.complex128)
        ds_du = np.zeros(4, dtype=np.complex128)
        s[0] = einv[0, 0] * ik_tau + einv[3, 0] * ik_phi
        s[3] = einv[0, 3] * ik_tau + einv[3, 3] * ik_phi
        ds_dr[0] = deinv_dr[0, 0] * ik_tau + deinv_dr[3, 0] * ik_phi
        ds_dr[3] = deinv_dr[0, 3] * ik_tau + deinv_dr[3, 3] * ik_phi
        ds_du[0] = deinv_du[0, 0] * ik_tau + deinv_du[3, 0] * ik_phi
        ds_du[3] = deinv_du[0, 3] * ik_tau + deinv_du[3, 3] * ik_phi

        e1r, e2u = einv[1, 1], einv[2, 2]
        de1r_dr, de1r_du = deinv_dr[1, 1], deinv_du[1, 1]
        de2u_dr, de2u_du = deinv_dr[2, 2], deinv_du[2, 2]

        div_vec = np.einsum("cce->e", om)
        Ric = np.einsum("abad->bd", R)
        F2 = np.einsum("cd,cd->", F, F)

        def build_W2(om_c):
            W = np.zeros((10, 10), dtype=np.complex128)
            for row, (aa, bb) in enumerate(SYM_PAIRS):
                for dd in range(4):
                    if om_c[aa, dd] != 0.0:
                        W[row, PAIR_TO_SYM[(dd, bb)]] += om_c[aa, dd]
                    if om_c[bb, dd] != 0.0:
                        W[row, PAIR_TO_SYM[(aa, dd)]] += om_c[bb, dd]
            return W

        W2 = [build_W2(om[c]) for c in range(4)]
        dW2_1_dr = build_W2(dom_dr[1])
        dW2_2_du = build_W2(dom_du[2])
        W1 = [om[c].copy() for c in range(4)]
        dW1_1_dr = dom_dr[1].copy()
        dW1_2_du = dom_du[2].copy()

        # 1. Exact O_14 (harmonic + Lorenz gauge at xi_g = xi_A = 1)
        Crr_14 = np.zeros((14, 14), dtype=np.complex128)
        Cuu_14 = np.zeros((14, 14), dtype=np.complex128)
        Cr_14  = np.zeros((14, 14), dtype=np.complex128)
        Cu_14  = np.zeros((14, 14), dtype=np.complex128)
        C0_14  = np.zeros((14, 14), dtype=np.complex128)

        I10 = np.eye(10, dtype=np.complex128)
        Crr_14[:10, :10] = -(e1r * e1r) * I10
        Cuu_14[:10, :10] = -(e2u * e2u) * I10
        Cr_14[:10, :10]  = -((e1r * de1r_dr + div_vec[1] * e1r) * I10 + 2.0 * e1r * W2[1])
        Cu_14[:10, :10]  = -((e2u * de2u_du + div_vec[2] * e2u) * I10 + 2.0 * e2u * W2[2])

        D2_0 = s[0] * I10 + W2[0]
        D2_3 = s[3] * I10 + W2[3]
        C0_hh = -(D2_0 @ D2_0 + D2_3 @ D2_3 + e1r * dW2_1_dr + W2[1] @ W2[1] + e2u * dW2_2_du + W2[2] @ W2[2])
        for c_i in range(4):
            C0_hh -= div_vec[c_i] * (s[c_i] * I10 + W2[c_i])

        for col, (c0, d0) in enumerate(SYM_PAIRS):
            H_basis = np.zeros((4, 4), dtype=np.complex128)
            H_basis[c0, d0] = 1.0; H_basis[d0, c0] = 1.0
            trH = H_basis[0, 0] + H_basis[1, 1] + H_basis[2, 2] + H_basis[3, 3]
            TH_tr = np.einsum("cd,cd->", T_em, H_basis)
            M_hh = (
                -2.0 * np.einsum("acbd,cd->ab", R, H_basis)
                + (T_em @ H_basis + H_basis @ T_em)
                + F2 * H_basis
                + 4.0 * np.einsum("ac,bd,cd->ab", F, F, H_basis)
                - np.eye(4, dtype=np.complex128) * (TH_tr + 0.5 * trH * F2)
            )
            for row, (aa, bb) in enumerate(SYM_PAIRS):
                C0_hh[row, col] += M_hh[aa, bb]
        C0_14[:10, :10] = C0_hh

        I4 = np.eye(4, dtype=np.complex128)
        Crr_14[10:, 10:] = -(e1r * e1r) * I4
        Cuu_14[10:, 10:] = -(e2u * e2u) * I4
        Cr_14[10:, 10:]  = -((e1r * de1r_dr + div_vec[1] * e1r) * I4 + 2.0 * e1r * W1[1])
        Cu_14[10:, 10:]  = -((e2u * de2u_du + div_vec[2] * e2u) * I4 + 2.0 * e2u * W1[2])

        D1_0 = s[0] * I4 + W1[0]
        D1_3 = s[3] * I4 + W1[3]
        C0_aa = -(D1_0 @ D1_0 + D1_3 @ D1_3 + e1r * dW1_1_dr + W1[1] @ W1[1] + e2u * dW1_2_du + W1[2] @ W1[2])
        for c_i in range(4):
            C0_aa -= div_vec[c_i] * (s[c_i] * I4 + W1[c_i])
        C0_aa += Ric
        C0_14[10:, 10:] = C0_aa

        def build_Oha_from_f(f_ab):
            F_dot_f = np.einsum("cd,cd->", F, f_ab)
            mat = INV_SQRT2 * (-2.0 * (F @ f_ab.T + f_ab @ F.T) + np.eye(4, dtype=np.complex128) * F_dot_f)
            return np.array([mat[aa, bb] for (aa, bb) in SYM_PAIRS], dtype=np.complex128)

        for k in range(4):
            fr = np.zeros((4, 4), dtype=np.complex128); fr[1, k] += e1r; fr[k, 1] -= e1r
            Cr_14[:10, 10 + k] = build_Oha_from_f(fr)
            fu = np.zeros((4, 4), dtype=np.complex128); fu[2, k] += e2u; fu[k, 2] -= e2u
            Cu_14[:10, 10 + k] = build_Oha_from_f(fu)
            f0 = np.zeros((4, 4), dtype=np.complex128)
            for aa in range(4):
                for bb in range(4):
                    f0[aa, bb] = (s[aa] if bb == k else 0.0) + om[aa, bb, k] - (s[bb] if aa == k else 0.0) - om[bb, aa, k]
            C0_14[:10, 10 + k] = build_Oha_from_f(f0)

        Hr = np.zeros((4, 4, 4, 10), dtype=np.complex128)
        Hu = np.zeros((4, 4, 4, 10), dtype=np.complex128)
        H0 = np.zeros((4, 4, 4, 10), dtype=np.complex128)
        dHr_dr = np.zeros((4, 4, 4, 10), dtype=np.complex128); dHr_du = np.zeros((4, 4, 4, 10), dtype=np.complex128)
        dHu_dr = np.zeros((4, 4, 4, 10), dtype=np.complex128); dHu_du = np.zeros((4, 4, 4, 10), dtype=np.complex128)
        dH0_dr = np.zeros((4, 4, 4, 10), dtype=np.complex128); dH0_du = np.zeros((4, 4, 4, 10), dtype=np.complex128)

        for pp in range(4):
            for qq in range(4):
                col = PAIR_TO_SYM[(pp, qq)]
                Hr[1, pp, qq, col] += e1r; dHr_dr[1, pp, qq, col] += de1r_dr; dHr_du[1, pp, qq, col] += de1r_du
                Hu[2, pp, qq, col] += e2u; dHu_dr[2, pp, qq, col] += de2u_dr; dHu_du[2, pp, qq, col] += de2u_du
                H0[0, pp, qq, col] += s[0]; dH0_dr[0, pp, qq, col] += ds_dr[0]; dH0_du[0, pp, qq, col] += ds_du[0]
                H0[3, pp, qq, col] += s[3]; dH0_dr[3, pp, qq, col] += ds_dr[3]; dH0_du[3, pp, qq, col] += ds_du[3]
                for cc in range(4):
                    for ee in range(4):
                        c_eq = PAIR_TO_SYM[(ee, qq)]; c_pe = PAIR_TO_SYM[(pp, ee)]
                        if om[cc, pp, ee] != 0.0:      H0[cc, pp, qq, c_eq] += om[cc, pp, ee]
                        if om[cc, qq, ee] != 0.0:      H0[cc, pp, qq, c_pe] += om[cc, qq, ee]
                        if dom_dr[cc, pp, ee] != 0.0:  dH0_dr[cc, pp, qq, c_eq] += dom_dr[cc, pp, ee]
                        if dom_dr[cc, qq, ee] != 0.0:  dH0_dr[cc, pp, qq, c_pe] += dom_dr[cc, qq, ee]
                        if dom_du[cc, pp, ee] != 0.0:  dH0_du[cc, pp, qq, c_eq] += dom_du[cc, pp, ee]
                        if dom_du[cc, qq, ee] != 0.0:  dH0_du[cc, pp, qq, c_pe] += dom_du[cc, qq, ee]

        def build_Oah_part(dH):
            div_hbar = np.einsum("cdck->dk", dH) - 0.5 * np.einsum("dcck->dk", dH)
            return INV_SQRT2 * (4.0 * np.einsum("dk,db->bk", div_hbar, F) - 4.0 * np.einsum("cdbk,dc->bk", dH, F))

        Cr_14[10:, :10] = build_Oah_part(Hr)
        Cu_14[10:, :10] = build_Oah_part(Hu)
        C0_ah = build_Oah_part(H0)
        for col, (p0, q0) in enumerate(SYM_PAIRS):
            H_b = np.zeros((4, 4), dtype=np.complex128); H_b[p0, q0] = 1.0; H_b[q0, p0] = 1.0
            C0_ah[:, col] += INV_SQRT2 * 4.0 * np.einsum("dc,cdb->b", H_b, nabla_F)
        C0_14[10:, :10] = C0_ah

        # 2. Exact first-order B_dec, B_cov (5 x 14) and their exact r/u derivatives
        Bdec_r = np.zeros((5, 14), dtype=np.complex128); Bdec_u = np.zeros((5, 14), dtype=np.complex128); Bdec_0 = np.zeros((5, 14), dtype=np.complex128)
        dBdec_r_dr = np.zeros((5, 14), dtype=np.complex128); dBdec_r_du = np.zeros((5, 14), dtype=np.complex128)
        dBdec_u_dr = np.zeros((5, 14), dtype=np.complex128); dBdec_u_du = np.zeros((5, 14), dtype=np.complex128)
        dBdec_0_dr = np.zeros((5, 14), dtype=np.complex128); dBdec_0_du = np.zeros((5, 14), dtype=np.complex128)

        def div_hbar_mat(dH):
            return np.einsum("abak->bk", dH) - 0.5 * np.einsum("baak->bk", dH)

        Bdec_r[:4, :10] = div_hbar_mat(Hr); dBdec_r_dr[:4, :10] = div_hbar_mat(dHr_dr); dBdec_r_du[:4, :10] = div_hbar_mat(dHr_du)
        Bdec_u[:4, :10] = div_hbar_mat(Hu); dBdec_u_dr[:4, :10] = div_hbar_mat(dHu_dr); dBdec_u_du[:4, :10] = div_hbar_mat(dHu_du)
        Bdec_0[:4, :10] = div_hbar_mat(H0); dBdec_0_dr[:4, :10] = div_hbar_mat(dH0_dr); dBdec_0_du[:4, :10] = div_hbar_mat(dH0_du)

        Bdec_r[4, 11] = e1r; dBdec_r_dr[4, 11] = de1r_dr; dBdec_r_du[4, 11] = de1r_du
        Bdec_u[4, 12] = e2u; dBdec_u_dr[4, 12] = de2u_dr; dBdec_u_du[4, 12] = de2u_du
        Bdec_0[4, 10] = s[0]; dBdec_0_dr[4, 10] = ds_dr[0]; dBdec_0_du[4, 10] = ds_du[0]
        Bdec_0[4, 13] = s[3]; dBdec_0_dr[4, 13] = ds_dr[3]; dBdec_0_du[4, 13] = ds_du[3]
        Bdec_0[4, 10:] += div_vec
        dBdec_0_dr[4, 10:] += np.einsum("cce->e", dom_dr)
        dBdec_0_du[4, 10:] += np.einsum("cce->e", dom_du)

        Bcov_r, dBcov_r_dr, dBcov_r_du = Bdec_r, dBdec_r_dr, dBdec_r_du
        Bcov_u, dBcov_u_dr, dBcov_u_du = Bdec_u, dBdec_u_dr, dBdec_u_du
        Bcov_0 = Bdec_0.copy(); Bcov_0[:4, 10:] += -SQRT2 * F
        dBcov_0_dr = dBdec_0_dr.copy(); dBcov_0_dr[:4, 10:] += -SQRT2 * dF_dr
        dBcov_0_du = dBdec_0_du.copy(); dBcov_0_du[:4, 10:] += -SQRT2 * dF_du

        # 3. Exact first-order G_tilde, G_lift (14 x 5) AND their exact r/u derivatives (for zero-FD K_cov!)
        Gtil_r = np.zeros((14, 5), dtype=np.complex128); Gtil_u = np.zeros((14, 5), dtype=np.complex128); Gtil_0 = np.zeros((14, 5), dtype=np.complex128)
        dGtil_r_dr = np.zeros((14, 5), dtype=np.complex128); dGtil_r_du = np.zeros((14, 5), dtype=np.complex128)
        dGtil_u_dr = np.zeros((14, 5), dtype=np.complex128); dGtil_u_du = np.zeros((14, 5), dtype=np.complex128)
        dGtil_0_dr = np.zeros((14, 5), dtype=np.complex128); dGtil_0_du = np.zeros((14, 5), dtype=np.complex128)

        Vr = np.zeros((4, 4, 4), dtype=np.complex128); Vu = np.zeros((4, 4, 4), dtype=np.complex128); V0 = np.zeros((4, 4, 4), dtype=np.complex128)
        dVr_dr = np.zeros((4, 4, 4), dtype=np.complex128); dVr_du = np.zeros((4, 4, 4), dtype=np.complex128)
        dVu_dr = np.zeros((4, 4, 4), dtype=np.complex128); dVu_du = np.zeros((4, 4, 4), dtype=np.complex128)
        dV0_dr = np.zeros((4, 4, 4), dtype=np.complex128); dV0_du = np.zeros((4, 4, 4), dtype=np.complex128)

        for bb in range(4):
            Vr[1, bb, bb] += e1r; dVr_dr[1, bb, bb] += de1r_dr; dVr_du[1, bb, bb] += de1r_du
            Vu[2, bb, bb] += e2u; dVu_dr[2, bb, bb] += de2u_dr; dVu_du[2, bb, bb] += de2u_du
            V0[0, bb, bb] += s[0]; dV0_dr[0, bb, bb] += ds_dr[0]; dV0_du[0, bb, bb] += ds_du[0]
            V0[3, bb, bb] += s[3]; dV0_dr[3, bb, bb] += ds_dr[3]; dV0_du[3, bb, bb] += ds_du[3]
            for aa in range(4):
                V0[aa, bb, :] += om[aa, bb, :]
                dV0_dr[aa, bb, :] += dom_dr[aa, bb, :]
                dV0_du[aa, bb, :] += dom_du[aa, bb, :]

        for row, (aa, bb) in enumerate(SYM_PAIRS):
            Gtil_r[row, :4] = Vr[aa, bb] + Vr[bb, aa]
            dGtil_r_dr[row, :4] = dVr_dr[aa, bb] + dVr_dr[bb, aa]
            dGtil_r_du[row, :4] = dVr_du[aa, bb] + dVr_du[bb, aa]
            Gtil_u[row, :4] = Vu[aa, bb] + Vu[bb, aa]
            dGtil_u_dr[row, :4] = dVu_dr[aa, bb] + dVu_dr[bb, aa]
            dGtil_u_du[row, :4] = dVu_du[aa, bb] + dVu_du[bb, aa]
            Gtil_0[row, :4] = V0[aa, bb] + V0[bb, aa]
            dGtil_0_dr[row, :4] = dV0_dr[aa, bb] + dV0_dr[bb, aa]
            dGtil_0_du[row, :4] = dV0_du[aa, bb] + dV0_du[bb, aa]

        Gtil_r[11, 4] = e1r; dGtil_r_dr[11, 4] = de1r_dr; dGtil_r_du[11, 4] = de1r_du
        Gtil_u[12, 4] = e2u; dGtil_u_dr[12, 4] = de2u_dr; dGtil_u_du[12, 4] = de2u_du
        Gtil_0[10, 4] = s[0]; dGtil_0_dr[10, 4] = ds_dr[0]; dGtil_0_du[10, 4] = ds_du[0]
        Gtil_0[13, 4] = s[3]; dGtil_0_dr[13, 4] = ds_dr[3]; dGtil_0_du[13, 4] = ds_du[3]

        Glft_r, dGlft_r_dr, dGlft_r_du = Gtil_r, dGtil_r_dr, dGtil_r_du
        Glft_u, dGlft_u_dr, dGlft_u_du = Gtil_u, dGtil_u_dr, dGtil_u_du
        Glft_0 = Gtil_0.copy(); Glft_0[10:, :4] += 2.0 * SQRT2 * F.T
        dGlft_0_dr = dGtil_0_dr.copy(); dGlft_0_dr[10:, :4] += 2.0 * SQRT2 * dF_dr.T
        dGlft_0_du = dGtil_0_du.copy(); dGlft_0_du[10:, :4] += 2.0 * SQRT2 * dF_du.T

        def compose_2d(Ar, Au, A0, Br, dBr_dr, dBr_du, Bu, dBu_dr, dBu_du, B0, dB0_dr, dB0_du):
            c_rr = Ar @ Br
            c_ru = Ar @ Bu + Au @ Br
            c_uu = Au @ Bu
            c_r  = Ar @ dBr_dr + Au @ dBr_du + Ar @ B0 + A0 @ Br
            c_u  = Ar @ dBu_dr + Au @ dBu_du + Au @ B0 + A0 @ Bu
            c_0  = Ar @ dB0_dr + Au @ dB0_du + A0 @ B0
            return c_rr, c_ru, c_uu, c_r, c_u, c_0

        Xi5 = np.diag([xi_g, xi_g, xi_g, xi_g, xi_A])
        p_rr, p_ru, p_uu, p_r, p_u, p_0 = compose_2d(
            Gtil_r, Gtil_u, Gtil_0, Bdec_r, dBdec_r_dr, dBdec_r_du, Bdec_u, dBdec_u_dr, dBdec_u_du, Bdec_0, dBdec_0_dr, dBdec_0_du
        )
        O_phys = (Crr_14 + p_rr, p_ru, Cuu_14 + p_uu, Cr_14 + p_r, Cu_14 + p_u, C0_14 + p_0)

        d_rr, d_ru, d_uu, d_r, d_u, d_0 = compose_2d(
            Gtil_r @ Xi5, Gtil_u @ Xi5, Gtil_0 @ Xi5,
            Bdec_r, dBdec_r_dr, dBdec_r_du, Bdec_u, dBdec_u_dr, dBdec_u_du, Bdec_0, dBdec_0_dr, dBdec_0_du
        )
        O_dec = (O_phys[0] - d_rr, O_phys[1] - d_ru, O_phys[2] - d_uu, O_phys[3] - d_r, O_phys[4] - d_u, O_phys[5] - d_0)

        c_rr, c_ru, c_uu, c_r, c_u, c_0 = compose_2d(
            Glft_r @ Xi5, Glft_u @ Xi5, Glft_0 @ Xi5,
            Bcov_r, dBcov_r_dr, dBcov_r_du, Bcov_u, dBcov_u_dr, dBcov_u_du, Bcov_0, dBcov_0_dr, dBcov_0_du
        )
        O_cov = (O_phys[0] - c_rr, O_phys[1] - c_ru, O_phys[2] - c_uu, O_phys[3] - c_r, O_phys[4] - c_u, O_phys[5] - c_0)

        # Exact zero-FD 5x5 covariant ghost operator K_cov = -B_cov @ G_lift
        K_cov = compose_2d(
            -Bcov_r, -Bcov_u, -Bcov_0,
            Glft_r, dGlft_r_dr, dGlft_r_du, Glft_u, dGlft_u_dr, dGlft_u_du, Glft_0, dGlft_0_dr, dGlft_0_du
        )

        return dict(
            O_14=(Crr_14, np.zeros((14, 14), dtype=np.complex128), Cuu_14, Cr_14, Cu_14, C0_14),
            O_phys=O_phys, O_dec=O_dec, O_cov=O_cov, K_cov=K_cov,
            B_dec=(Bdec_r, Bdec_u, Bdec_0), B_cov=(Bcov_r, Bcov_u, Bcov_0),
            G_tilde=(Gtil_r, Gtil_u, Gtil_0), G_lift=(Glft_r, Glft_u, Glft_0),
        )


def _make_rad_pol_ops(geom: KNAdS4DeWittGeometry, bs_list, n_tau: int, m_phi: int,
                      Ny: int, Nu: int, sigma_r: float, uv2_ads4: bool = True, flat_map=None):
    rp = geom.rp
    y, Dy1_ev, Dy2_ev, Dy1_od, Dy2_od = cheb_folded_radial(Ny)
    u, Du1, Du2, wu = cheb_gauss_polar_full(Nu)

    if flat_map is None:
        s0 = sigma_r * abs(rp)
        om_y2 = 1.0 - y * y
        u_rad = s0 * (y * y) / om_y2
        r_grid = rp + u_rad
        dr_dy = 2.0 * s0 * y / (om_y2 ** 2)
        d2r_dy2 = 2.0 * s0 * (1.0 + 3.0 * y * y) / (om_y2 ** 3)
        use_uv2 = uv2_ads4
    else:
        L0, gamma = flat_map
        eg = np.exp(gamma * y * y)
        u_rad = L0 * (eg - 1.0)
        r_grid = rp + u_rad
        dr_dy = 2.0 * L0 * gamma * y * eg
        d2r_dy2 = 2.0 * L0 * gamma * (1.0 + 2.0 * gamma * y * y) * eg
        use_uv2 = False

    dy_dr = 1.0 / dr_dy
    d2y_dr2 = -d2r_dy2 / (dr_dy ** 3)

    def rad_ops_for_m(m_val: int):
        D1y, D2y = (Dy1_od, Dy2_od) if (m_val % 2 == 1) else (Dy1_ev, Dy2_ev)
        if not use_uv2:
            if m_val >= 2:
                f = y * y; df = 2.0 * y; d2f = 2.0 * np.ones(Ny)
            else:
                f = np.ones(Ny); df = np.zeros(Ny); d2f = np.zeros(Ny)
        else:
            if m_val >= 2:
                f = y * y - y ** 4; df = 2.0 * y - 4.0 * y ** 3; d2f = 2.0 - 12.0 * y * y
            else:
                f = 1.0 - y * y; df = -2.0 * y; d2f = -2.0 * np.ones(Ny)
        M0 = np.diag(f)
        fy1 = f[:, None] * D1y + np.diag(df)
        fy2 = f[:, None] * D2y + 2.0 * df[:, None] * D1y + np.diag(d2f)
        return M0, dy_dr[:, None] * fy1, (dy_dr ** 2)[:, None] * fy2 + d2y_dr2[:, None] * fy1

    def pol_ops_for_p(pN: int, pS: int):
        g = ((1.0 - u) ** (0.5 * pN)) * ((1.0 + u) ** (0.5 * pS))
        a1 = -0.5 * pN / (1.0 - u) + 0.5 * pS / (1.0 + u)
        da1 = -0.5 * pN / ((1.0 - u) ** 2) - 0.5 * pS / ((1.0 + u) ** 2)
        dg = g * a1
        d2g = g * (da1 + a1 * a1)
        return np.diag(g), g[:, None] * Du1 + np.diag(dg), g[:, None] * Du2 + 2.0 * dg[:, None] * Du1 + np.diag(d2g)

    M0_c, Mr_c, Mu_c, Mrr_c, Mru_c, Muu_c = [], [], [], [], [], []
    for (b, s) in bs_list:
        fr, d1r, d2r = rad_ops_for_m(abs(n_tau + b))
        gp, d1u, d2u = pol_ops_for_p(abs(m_phi + s), abs(m_phi - s))
        fr, d1r, d2r = sparse.csc_matrix(fr), sparse.csc_matrix(d1r), sparse.csc_matrix(d2r)
        gp, d1u, d2u = sparse.csc_matrix(gp), sparse.csc_matrix(d1u), sparse.csc_matrix(d2u)
        M0_c.append(sparse.kron(fr, gp, format="csc"))
        Mr_c.append(sparse.kron(d1r, gp, format="csc"))
        Mu_c.append(sparse.kron(fr, d1u, format="csc"))
        Mrr_c.append(sparse.kron(d2r, gp, format="csc"))
        Mru_c.append(sparse.kron(d1r, d1u, format="csc"))
        Muu_c.append(sparse.kron(fr, d2u, format="csc"))

    return r_grid, y, u, wu, dr_dy, (M0_c, Mr_c, Mu_c, Mrr_c, Mru_c, Muu_c)


def assemble_4d_general_m(
    geom: KNAdS4DeWittGeometry,
    n_tau: int,
    m_phi: int,
    Ny: int,
    Nu: int,
    sigma_r: float = 0.08,
    xi_g: float = 1.0,
    xi_A: float = 1.0,
    gauge_mode: str = "covariant",
    uv2_ads4: bool = True,
    flat_map=None,
    include_phys: bool = False,
):
    """Assemble exact 14-component 2D (y, u) compactified cigar pencil (A, M) + B_cov for
    ARBITRARY (n_tau, m_phi) using exact similarity transform U14_INV @ O @ U14."""
    r_grid, y, u, wu, dr_dy, ops14 = _make_rad_pol_ops(
        geom, BS14, n_tau, m_phi, Ny, Nu, sigma_r, uv2_ads4=uv2_ads4, flat_map=flat_map
    )
    M0_c, Mr_c, Mu_c, Mrr_c, Mru_c, Muu_c = ops14
    Ng = Ny * Nu

    op_key = {"covariant": "O_cov", "decoupled": "O_dec", "physical": "O_phys"}[gauge_mode]
    b_key = "B_cov" if gauge_mode != "decoupled" else "B_dec"

    K = [np.zeros((Ng, 14, 14), dtype=np.complex128) for _ in range(6)]
    Kp = [np.zeros((Ng, 14, 14), dtype=np.complex128) for _ in range(6)] if include_phys else None
    B_r = np.zeros((Ng, 5, 14), dtype=np.complex128)
    B_u = np.zeros((Ng, 5, 14), dtype=np.complex128)
    B_0 = np.zeros((Ng, 5, 14), dtype=np.complex128)

    for iy in range(Ny):
        rv = r_grid[iy]
        for iu in range(Nu):
            uv = float(u[iu])
            p = iy * Nu + iu
            pc = geom.rxi_14x14_coeffs(rv, uv, n_tau=n_tau, m_phi=m_phi, xi_g=xi_g, xi_A=xi_A)
            for k in range(6):
                K[k][p] = U14_INV @ pc[op_key][k] @ U14_HEL
                if include_phys:
                    Kp[k][p] = U14_INV @ pc["O_phys"][k] @ U14_HEL
            br, bu, b0 = pc[b_key]
            B_r[p] = U5_INV @ br @ U14_HEL
            B_u[p] = U5_INV @ bu @ U14_HEL
            B_0[p] = U5_INV @ b0 @ U14_HEL

    def _bmat6(Karr):
        blks = [[None] * 14 for _ in range(14)]
        for i in range(14):
            for j in range(14):
                m = sparse.csc_matrix((Ng, Ng), dtype=np.complex128)
                if np.any(Karr[0][:, i, j] != 0): m = m + sparse.diags(Karr[0][:, i, j]) @ Mrr_c[j]
                if np.any(Karr[1][:, i, j] != 0): m = m + sparse.diags(Karr[1][:, i, j]) @ Mru_c[j]
                if np.any(Karr[2][:, i, j] != 0): m = m + sparse.diags(Karr[2][:, i, j]) @ Muu_c[j]
                if np.any(Karr[3][:, i, j] != 0): m = m + sparse.diags(Karr[3][:, i, j]) @ Mr_c[j]
                if np.any(Karr[4][:, i, j] != 0): m = m + sparse.diags(Karr[4][:, i, j]) @ Mu_c[j]
                if np.any(Karr[5][:, i, j] != 0): m = m + sparse.diags(Karr[5][:, i, j]) @ M0_c[j]
                blks[i][j] = m
        return sparse.bmat(blks, format="csc")

    A_op = _bmat6(K)
    Ap_op = _bmat6(Kp) if include_phys else None
    M_op = sparse.block_diag(M0_c, format="csc")
    B_blks = [
        [sparse.diags(B_r[:, i, j]) @ Mr_c[j] + sparse.diags(B_u[:, i, j]) @ Mu_c[j] + sparse.diags(B_0[:, i, j]) @ M0_c[j]
         for j in range(14)] for i in range(5)
    ]
    B_op = sparse.bmat(B_blks, format="csc")

    meta = dict(r_grid=r_grid, y=y, u=u, wu=wu, dr_dy=dr_dy, Ny=Ny, Nu=Nu, n_tau=n_tau, m_phi=m_phi)
    if include_phys:
        return A_op, M_op, B_op, Ap_op, meta
    return A_op, M_op, B_op, meta


def assemble_4d_ghost_kcov_general_m(
    geom: KNAdS4DeWittGeometry,
    n_tau: int,
    m_phi: int,
    Ny: int,
    Nu: int,
    sigma_r: float = 0.08,
    uv2_ads4: bool = True,
    flat_map=None,
):
    """Assemble exact zero-FD 5-component covariant ghost operator K_cov = -B_cov G_lift."""
    r_grid, y, u, wu, dr_dy, ops5 = _make_rad_pol_ops(
        geom, BS5, n_tau, m_phi, Ny, Nu, sigma_r, uv2_ads4=uv2_ads4, flat_map=flat_map
    )
    M0_5, Mr_5, Mu_5, Mrr_5, Mru_5, Muu_5 = ops5
    Ng = Ny * Nu
    K = [np.zeros((Ng, 5, 5), dtype=np.complex128) for _ in range(6)]
    for iy in range(Ny):
        rv = r_grid[iy]
        for iu in range(Nu):
            p = iy * Nu + iu
            pc = geom.rxi_14x14_coeffs(rv, float(u[iu]), n_tau=n_tau, m_phi=m_phi)
            for k in range(6):
                K[k][p] = U5_INV @ pc["K_cov"][k] @ U5_HEL
    blks = [
        [sparse.diags(K[0][:, i, j]) @ Mrr_5[j] + sparse.diags(K[1][:, i, j]) @ Mru_5[j]
         + sparse.diags(K[2][:, i, j]) @ Muu_5[j] + sparse.diags(K[3][:, i, j]) @ Mr_5[j]
         + sparse.diags(K[4][:, i, j]) @ Mu_5[j] + sparse.diags(K[5][:, i, j]) @ M0_5[j]
         for j in range(5)] for i in range(5)
    ]
    Ak = sparse.bmat(blks, format="csc")
    Mk = sparse.block_diag(M0_5, format="csc")
    return Ak, Mk, dict(r_grid=r_grid, y=y, u=u, wu=wu, Ny=Ny, Nu=Nu)


def solve_4d_general_m_modes(
    geom: KNAdS4DeWittGeometry,
    n_tau: int,
    m_phi: int,
    Ny: int = 26,
    Nu: int = 10,
    sigma_r: float = 0.08,
    xi_g: float = 1.0,
    xi_A: float = 1.0,
    gauge_mode: str = "covariant",
    sigma_shift: complex = 0.0,
    k_eigs: int = 8,
    uv2_ads4: bool = True,
    flat_map=None,
    return_vecs: bool = False,
):
    """Solve 14-component 2D eigenvalue problem for arbitrary (n_tau, m_phi) and compute
    gauge residual B_res, covariant photon fraction a_frac_cov, trace fraction tr_frac,
    DeWitt norm diagnostics, and radial peak r_peak."""
    A, M, B, meta = assemble_4d_general_m(
        geom, n_tau, m_phi, Ny, Nu, sigma_r=sigma_r, xi_g=xi_g, xi_A=xi_A,
        gauge_mode=gauge_mode, uv2_ads4=uv2_ads4, flat_map=flat_map,
    )
    vals, vecs = eigs(A, k=k_eigs, M=M, sigma=sigma_shift, which="LM", tol=1e-11, maxiter=2500)
    order = np.argsort(np.abs(vals - sigma_shift))
    vals, vecs = vals[order], vecs[:, order]

    r_grid = meta["r_grid"]; u = meta["u"]; wu = meta["wu"]; dr_dy = meta["dr_dy"]
    # Exact Clenshaw-Curtis radial weights on folded y in (0, 1) * Chebyshev-Gauss wu * |det(e)|
    det_e = (r_grid[:, None] ** 2 + geom.a_sq * (u[None, :] ** 2)) / geom.Xi
    wy = clenshaw_curtis_folded(Ny)
    w2d = (wy * np.abs(dr_dy))[:, None] * wu[None, :] * np.abs(det_e)

    G_DW = build_4d_dewitt_metric_14()
    S_dual = build_S_dual_14()

    modes = []
    for i in range(len(vals)):
        v = vecs[:, i]
        fv = M @ v
        nf = float(np.linalg.norm(fv))
        b_res = float(np.linalg.norm(B @ v) / max(nf, 1e-30))
        H_hel = fv.reshape(14, Ny, Nu).transpose(1, 2, 0)
        H_frm = np.einsum("ab,ijb->ija", U14_HEL, H_hel)

        # Covariant photon fraction (with exact factor 2 on off-diagonal h_ab)
        h_diag_sq = np.sum(np.abs(H_frm[:, :, :4]) ** 2, axis=2)
        h_off_sq = 2.0 * np.sum(np.abs(H_frm[:, :, 4:10]) ** 2, axis=2)
        a_sq = np.sum(np.abs(H_frm[:, :, 10:]) ** 2, axis=2)
        num_a = float(np.sum(w2d * a_sq))
        den_tot = float(np.sum(w2d * (h_diag_sq + h_off_sq + a_sq)))
        a_frac = num_a / max(den_tot, 1e-30)

        tr_h = H_frm[:, :, 0] + H_frm[:, :, 1] + H_frm[:, :, 2] + H_frm[:, :, 3]
        tr_frac = float(np.sum(w2d * (np.abs(tr_h) ** 2)) / max(4.0 * np.sum(w2d * (h_diag_sq + h_off_sq)), 1e-30))

        # Hermitian DeWitt quadratic form <Phi*, G_DW Phi> / <Phi*, |G_DW| Phi>
        dw_herm = float(np.sum(w2d * np.einsum("ija,ab,ijb->ij", H_frm.conj(), G_DW, H_frm)).real)
        dw_abs = float(np.sum(w2d * (h_diag_sq + h_off_sq + a_sq)))
        dw_herm_norm = dw_herm / max(dw_abs, 1e-30)

        # Radial localization profile
        prof_r = np.linalg.norm(H_frm, axis=(1, 2))
        ipk = int(np.argmax(prof_r))
        r_peak = float(np.real(r_grid[ipk]))
        tail_ratio = float(prof_r[-1] / max(prof_r[ipk], 1e-30))

        entry = dict(
            lam=complex(vals[i]),
            lam_re=float(vals[i].real),
            lam_im=float(vals[i].imag),
            B_res=b_res,
            a_frac=a_frac,
            tr_frac=tr_frac,
            dw_herm_norm=dw_herm_norm,
            r_peak=r_peak,
            tail_ratio=tail_ratio,
        )
        if return_vecs:
            entry["v"] = v
            entry["fv"] = fv
            entry["H_frm"] = H_frm
            entry["meta"] = meta
        modes.append(entry)
    return modes


# ---------------------------------------------------------------------------
# Gate P7-00: Non-Circular Algebraic, Frobenius, and Exact SO(3) Oracles
# ---------------------------------------------------------------------------
def _apply_1st_patch(Dr, Du, op_r, op_u, op_0, fld):
    fr = np.einsum("ij,jkc->ikc", Dr, fld)
    fu = np.einsum("kl,ilc->ikc", Du, fld)
    return (np.einsum("ijab,ijb->ija", op_r, fr)
            + np.einsum("ijab,ijb->ija", op_u, fu)
            + np.einsum("ijab,ijb->ija", op_0, fld))


def _apply_2nd_patch(Dr, Du, op_rr, op_ru, op_uu, op_r, op_u, op_0, fld):
    fr = np.einsum("ij,jkc->ikc", Dr, fld)
    fu = np.einsum("kl,ilc->ikc", Du, fld)
    frr = np.einsum("ij,jkc->ikc", Dr @ Dr, fld)
    fuu = np.einsum("kl,ilc->ikc", Du @ Du, fld)
    fru = np.einsum("ij,jkc->ikc", Dr, fu)
    return (np.einsum("ijab,ijb->ija", op_rr, frr)
            + np.einsum("ijab,ijb->ija", op_ru, fru)
            + np.einsum("ijab,ijb->ija", op_uu, fuu)
            + np.einsum("ijab,ijb->ija", op_r, fr)
            + np.einsum("ijab,ijb->ija", op_u, fu)
            + np.einsum("ijab,ijb->ija", op_0, fld))


def run_gate_p7_00(fast: bool = False, write: bool = True):
    t0 = time.time()
    print("=" * 78)
    print("GATE P7-00: 4D General-(n_tau, m_phi) DeWitt Core — Oracles & SO(3) Degeneracy")
    print("=" * 78)

    # --- P7-00A: Background Einstein-Maxwell-Lambda + Bianchi residuals ---
    bg_cases = [
        ("Real KN-AdS4 (a=0.25, q=0.50)", KNAdS4DeWittGeometry(0.50, 0.25, 0.50, L_ads=1.0)),
        ("Real Flat Kerr (a=0.50, q=0)", KNAdS4DeWittGeometry(1.00, 0.50, 0.00, L_ads=None)),
        ("Complex CCMM (T=1e-3, a=0.25)", KNAdS4DeWittGeometry(0.5008 + 0.0010j, 0.25, 0.626 + 0.002j, L_ads=1.0)),
    ]
    # Exact CCMM point at T=1e-3:
    rp_c = 0.5007978791843235 + 0.0009993572821922j
    q_c = rp_c * 1.25 + 1.0j * (rp_c * rp_c - 0.25)
    bg_cases[2] = ("Complex CCMM (T=1e-3, a=0.25)", KNAdS4DeWittGeometry(rp_c, 0.25 + 0.0j, q_c, L_ads=1.0))

    bg_results = []
    for name, geom in bg_cases:
        errs = [geom.background_residuals(geom.rp + dr, uv) for dr in (0.15, 0.70) for uv in (-0.45, 0.35)]
        e_max = max(x[0] for x in errs); m_max = max(x[1] for x in errs); b_max = max(x[2] for x in errs)
        print(f"  [P7-00A] {name:34s}: Ein={e_max:.2e} Max={m_max:.2e} Bia={b_max:.2e}")
        assert e_max < 1e-13 and m_max < 1e-13 and b_max < 1e-13
        bg_results.append(dict(name=name, einstein_err=e_max, maxwell_err=m_max, bianchi_err=b_max))

    # --- P7-00B: Pointwise 2D algebraic oracles at m_phi = 0, +1, +2 + Frobenius diagonalization ---
    g_alg = KNAdS4DeWittGeometry(0.50, 0.25, 0.50, L_ads=1.0)
    Nr_p, Nu_p = (28, 20) if fast else (34, 22)
    r_pts, Dr = cheb_lobatto(Nr_p, 0.90, 1.40)
    u_pts, Du = cheb_lobatto(Nu_p, -0.55, 0.55)
    R_m, U_m = np.meshgrid(r_pts, u_pts, indexing="ij")
    rng = np.random.default_rng(2026)
    xi_test = np.zeros((Nr_p, Nu_p, 5), dtype=np.complex128)
    Phi_test = np.zeros((Nr_p, Nu_p, 14), dtype=np.complex128)
    for c in range(5):
        xi_test[:, :, c] = (rng.normal() + 1j * rng.normal()) * np.sin(1.4 * R_m + 0.5 * c) * np.cos(1.1 * U_m - 0.3 * c)
    for c in range(14):
        Phi_test[:, :, c] = (rng.normal() + 1j * rng.normal()) * np.sin(1.3 * R_m + 0.4 * c) * np.cos(1.0 * U_m - 0.2 * c)

    alg_results = []
    xi_test_g, xi_test_A = 0.4, 2.5
    Xi5_diag = np.array([xi_test_g, xi_test_g, xi_test_g, xi_test_g, xi_test_A], dtype=np.complex128)
    for nt, mp in [(0, 0), (0, +1), (1, +1), (0, +2)]:
        Op = [np.zeros((Nr_p, Nu_p, 14, 14), dtype=np.complex128) for _ in range(6)]
        Oc = [np.zeros((Nr_p, Nu_p, 14, 14), dtype=np.complex128) for _ in range(6)]
        Kc = [np.zeros((Nr_p, Nu_p, 5, 5), dtype=np.complex128) for _ in range(6)]
        Gl = [np.zeros((Nr_p, Nu_p, 14, 5), dtype=np.complex128) for _ in range(3)]
        Bc = [np.zeros((Nr_p, Nu_p, 5, 14), dtype=np.complex128) for _ in range(3)]
        for i in range(Nr_p):
            for j in range(Nu_p):
                pc = g_alg.rxi_14x14_coeffs(r_pts[i], u_pts[j], n_tau=nt, m_phi=mp, xi_g=xi_test_g, xi_A=xi_test_A)
                for k in range(6):
                    Op[k][i, j] = pc["O_phys"][k]; Oc[k][i, j] = pc["O_cov"][k]; Kc[k][i, j] = pc["K_cov"][k]
                for k in range(3):
                    Gl[k][i, j] = pc["G_lift"][k]; Bc[k][i, j] = pc["B_cov"][k]
        h_pure = _apply_1st_patch(Dr, Du, *Gl, xi_test)
        err_OG = float(np.linalg.norm(_apply_2nd_patch(Dr, Du, *Op, h_pure)[3:-3, 3:-3]) / np.linalg.norm(h_pure[3:-3, 3:-3]))
        opP = _apply_2nd_patch(Dr, Du, *Op, Phi_test)
        err_BO = float(np.linalg.norm(_apply_1st_patch(Dr, Du, *Bc, opP)[3:-3, 3:-3]) / np.linalg.norm(opP[3:-3, 3:-3]))
        # Exact non-commuting intertwining at (xi_g=0.4, xi_A=2.5): B_cov O_cov(xi) == K_cov Xi B_cov
        lhs_Krxi = _apply_1st_patch(Dr, Du, *Bc, _apply_2nd_patch(Dr, Du, *Oc, Phi_test))
        bPhi = _apply_1st_patch(Dr, Du, *Bc, Phi_test)
        rhs_Krxi = _apply_2nd_patch(Dr, Du, *Kc, bPhi * Xi5_diag[None, None, :])
        err_BK_rxi = float(np.linalg.norm((lhs_Krxi - rhs_Krxi)[4:-4, 4:-4]) / np.linalg.norm(lhs_Krxi[4:-4, 4:-4]))
        # Also verify at xi_g=xi_A=1: B_cov O_cov(1,1) == K_cov B_cov
        pc_x1 = [np.zeros((Nr_p, Nu_p, 14, 14), dtype=np.complex128) for _ in range(6)]
        for i in range(Nr_p):
            for j in range(Nu_p):
                pc1 = g_alg.rxi_14x14_coeffs(r_pts[i], u_pts[j], n_tau=nt, m_phi=mp, xi_g=1.0, xi_A=1.0)
                for k in range(6): pc_x1[k][i, j] = pc1["O_cov"][k]
        lhs_K = _apply_1st_patch(Dr, Du, *Bc, _apply_2nd_patch(Dr, Du, *pc_x1, Phi_test))
        rhs_K = _apply_2nd_patch(Dr, Du, *Kc, bPhi)
        err_BK = float(np.linalg.norm((lhs_K - rhs_K)[4:-4, 4:-4]) / np.linalg.norm(lhs_K[4:-4, 4:-4]))
        print(f"  [P7-00B] (n_tau={nt}, m_phi={mp:+d}): O_phys*G={err_OG:.2e} | B_cov*O_phys={err_BO:.2e} | BK(1,1)={err_BK:.2e} | BK(0.4,2.5)={err_BK_rxi:.2e}")
        assert err_OG < 1e-8 and err_BO < 1e-8 and err_BK < 1e-7 and err_BK_rxi < 1e-7
        alg_results.append(dict(n_tau=nt, m_phi=mp, err_OG=err_OG, err_BO=err_BO, err_BK=err_BK, err_BK_rxi=err_BK_rxi))

    # Frobenius diagonalization oracle for U14 at bolt, North pole, South pole (nt=1, m_phi=+1)
    eps = 1e-7
    pc_b = g_alg.rxi_14x14_coeffs(0.50 + eps, 0.3, n_tau=1, m_phi=+1)["O_cov"]
    Mb = -4.0 * (eps ** 2) * np.linalg.solve(U14_INV @ pc_b[0] @ U14_HEL, U14_INV @ pc_b[5] @ U14_HEL)
    err_frob_b = float(max(abs(Mb[c, c].real - (1 + b) ** 2) for c, (b, _) in enumerate(BS14)))
    pc_N = g_alg.rxi_14x14_coeffs(1.0, 1.0 - eps, n_tau=1, m_phi=+1)["O_cov"]
    MN = -4.0 * (eps ** 2) * np.linalg.solve(U14_INV @ pc_N[2] @ U14_HEL, U14_INV @ pc_N[5] @ U14_HEL)
    err_frob_N = float(max(abs(MN[c, c].real - (1 + s) ** 2) for c, (_, s) in enumerate(BS14)))
    pc_S = g_alg.rxi_14x14_coeffs(1.0, -1.0 + eps, n_tau=1, m_phi=+1)["O_cov"]
    MS = -4.0 * (eps ** 2) * np.linalg.solve(U14_INV @ pc_S[2] @ U14_HEL, U14_INV @ pc_S[5] @ U14_HEL)
    err_frob_S = float(max(abs(MS[c, c].real - (1 - s) ** 2) for c, (_, s) in enumerate(BS14)))
    print(f"  [P7-00B] Frobenius U14 diagonalization errors: bolt={err_frob_b:.2e}, North={err_frob_N:.2e}, South={err_frob_S:.2e}")
    assert err_frob_b < 1e-3 and err_frob_N < 1e-3 and err_frob_S < 1e-3

    # --- P7-00C: 10-digit exact SO(3) multiplet degeneracy oracle on static RN-AdS4 ---
    q_s1 = q_for_target_TH(0.50, 0.0, 1.0, 0.05)
    g_s1 = KNAdS4DeWittGeometry(0.50, 0.0, q_s1, L_ads=1.0)
    so3_T05 = {}
    for mp in [-1, 0, +1]:
        ms = solve_4d_general_m_modes(g_s1, n_tau=1, m_phi=mp, Ny=24, Nu=8, sigma_r=0.25, sigma_shift=0.41, k_eigs=4)
        # Pick the l=1 multiplet mode near 0.4083
        m_hit = min(ms, key=lambda x: abs(x["lam_re"] - 0.4083))
        so3_T05[str(mp)] = dict(lam_re=m_hit["lam_re"], lam_im=m_hit["lam_im"], B_res=m_hit["B_res"], a_frac=m_hit["a_frac"])
    spread_T05 = max(abs(so3_T05[k]["lam_re"] - so3_T05["0"]["lam_re"]) for k in ("-1", "1"))
    print(f"  [P7-00C] SO(3) static RN-AdS4 (T=0.05, n_tau=1): m=-1:{so3_T05['-1']['lam_re']:.10f} | m=0:{so3_T05['0']['lam_re']:.10f} | m=+1:{so3_T05['1']['lam_re']:.10f} | spread={spread_T05:.2e}")
    assert spread_T05 < 1e-9

    # Also test l=1 SU(2) triplet degeneracy at near-extremal T_H = 1e-3 across m = -1, 0, +1
    q_s2 = q_for_target_TH(0.50, 0.0, 1.0, 1e-3)
    g_s2 = KNAdS4DeWittGeometry(0.50, 0.0, q_s2, L_ads=1.0)
    so3_T1e3 = {}
    for mp in [-1, 0, +1]:
        ms = solve_4d_general_m_modes(g_s2, n_tau=1, m_phi=mp, Ny=26, Nu=8, sigma_r=0.05, sigma_shift=0.089, k_eigs=4)
        m_hit = min(ms, key=lambda x: abs(x["lam_re"] - 0.089))
        so3_T1e3[str(mp)] = dict(
            lam_re=m_hit["lam_re"], lam_over_T=m_hit["lam_re"] / g_s2.T_H,
            B_res=m_hit["B_res"], a_frac=m_hit["a_frac"], dw_herm_norm=m_hit["dw_herm_norm"],
        )
    spread_T1e3 = max(abs(so3_T1e3[k]["lam_re"] - so3_T1e3["0"]["lam_re"]) for k in ("-1", "1")) / so3_T1e3["0"]["lam_re"]
    print(f"  [P7-00C] SO(3) near-extremal SU(2) triplet (T=1e-3): m=-1:{so3_T1e3['-1']['lam_over_T']:.7f} | m=0:{so3_T1e3['0']['lam_over_T']:.7f} | m=+1:{so3_T1e3['1']['lam_over_T']:.7f} | rel_spread={spread_T1e3:.2e}")
    assert spread_T1e3 < 1e-8

    # Also test l=2 quintuplet degeneracy at T_H = 0.05 across m = -2, 0, +1, +2
    so3_l2 = {}
    for mp in [-2, 0, +1, +2]:
        ms = solve_4d_general_m_modes(g_s1, n_tau=1, m_phi=mp, Ny=24, Nu=10, sigma_r=0.25, sigma_shift=2.50, k_eigs=10)
        phys = [m for m in ms if m["B_res"] < 0.08 and m["a_frac"] < 0.05]
        so3_l2[str(mp)] = sorted([m["lam_re"] for m in phys])
    lam_l2_m2 = so3_l2["2"][0]
    lam_l2_mm2 = min(so3_l2["-2"], key=lambda x: abs(x - lam_l2_m2))
    lam_l2_m1 = min(so3_l2["1"], key=lambda x: abs(x - lam_l2_m2))
    lam_l2_m0 = min(so3_l2["0"], key=lambda x: abs(x - lam_l2_m2))
    spread_l2 = max(abs(lam_l2_mm2 - lam_l2_m2), abs(lam_l2_m1 - lam_l2_m2), abs(lam_l2_m0 - lam_l2_m2))
    print(f"  [P7-00C] SO(3) l=2 graviton multiplet (T=0.05): m=-2:{lam_l2_mm2:.10f} | m=0:{lam_l2_m0:.10f} | m=+1:{lam_l2_m1:.10f} | m=+2:{lam_l2_m2:.10f} | spread={spread_l2:.2e}")
    assert spread_l2 < 1e-8

    elapsed = time.time() - t0
    out = dict(
        gate="P7-00",
        status="PASS",
        elapsed_sec=round(elapsed, 2),
        U14_inv_err=float(np.max(np.abs(U14_INV @ U14_HEL - np.eye(14)))),
        U5_inv_err=float(np.max(np.abs(U5_INV @ U5_HEL - np.eye(5)))),
        background_oracles=bg_results,
        algebraic_oracles=alg_results,
        frobenius_errors=dict(bolt=err_frob_b, north=err_frob_N, south=err_frob_S),
        so3_l1_T005=dict(modes=so3_T05, abs_spread=spread_T05),
        so3_l1_T1e3=dict(modes=so3_T1e3, rel_spread=spread_T1e3),
        so3_l2_T005=dict(mm2=lam_l2_mm2, m0=lam_l2_m0, m1=lam_l2_m1, m2=lam_l2_m2, abs_spread=spread_l2),
    )
    if write:
        p_out = pathlib.Path(__file__).resolve().parent.parent / "data" / "gate_p7_00_general_m_oracles.json"
        p_out.write_text(json.dumps(out, indent=2) + "\n")
        print(f"  Wrote {p_out}")
    print(f"GATE P7-00 PASSED in {elapsed:.1f}s")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    run_gate_p7_00(fast=args.fast, write=not args.no_write)
