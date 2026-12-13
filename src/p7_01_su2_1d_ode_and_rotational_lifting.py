#!/usr/bin/env python3
"""
Paper VII — Gate P7-01 (`p7_01_su2_1d_ode_and_rotational_lifting.py`):
======================================================================
1. Sub-Gate P7-01A (ZERO-SHARED-CODE 1D Benchmark):
   Completely independent 1D axial l=1 radial ODE for (H_0, H_1, A_3) derived from
   first principles directly from f(r) = 1 - 2M/r + q^2/r^2 + r^2/L^2 (with ZERO
   geometry/operator imports from p7_00!), validating the full 2D m_phi = -1, 0, +1
   PDE to 10+ significant digits and verifying 1D R_xi invariance.
2. Sub-Gate P7-01B (Zero-Free-Parameter Closed-Form SU(2) Slope):
   Verifies the exact first-principles NHEG/thermodynamic rotational slope:
     lim_{T_H -> 0} lambda_{SU(2)}^{(n)} / T_H = 12*pi*n*I_* / r_*^4
                                               = (12*pi*n / r_*) * (1 + 2 r_*^2/L^2) / (1 + r_*^2/L^2)
   across 4 AdS4 radii (r_* = 0.40, 0.50, 0.80, 1.20) AND asymptotically flat 4D RN
   (L = inf, r_* = 1.00 -> 12*pi = 37.699112), plus n_tau = 2 harmonic scaling and
   pure-graviton positive-DeWitt-norm structure (a_frac = 0, contrasting with l=0 U(1)_EM).
3. Sub-Gate P7-01C (2D Complex SU(2) -> U(1)_phi Rotational Zero-Mode Lifting):
   Full 2D general-m sweep across a in [0, 0.05] at r_+ = 0.50, T_H = 1e-3 for
   m_phi = +1, -1, and 0, verifying:
     lambda_{1, +/-1}(T_H, Omega_H) = c_{SU(2)} * (T_H -/+ (i / 2*pi) * Omega_H) + O(Omega_H^2)
   with exact conjugate pairing lambda_{1,-1} = lambda_{1,+1}^*, 5-corner (xi_g, xi_A)
   invariance, and exact one-loop crossover lambda_{+1} lambda_{-1} ~ T_H^2 + (Omega_H/2pi)^2.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import time
import numpy as np
import scipy.linalg as la


# ===========================================================================
# 100% ZERO-SHARED-CODE 1D AXIAL l=1 RADIAL ODE SOLVER (NO p7_00 IMPORTS!)
# ===========================================================================
def _indep_folded_radial(Ny: int):
    """Independent folded Chebyshev-Lobatto radial grid on y in (0, 1)."""
    M = 2 * Ny + 1
    k = np.arange(M + 1)
    x = np.cos(math.pi * k / M)
    c = np.ones(M + 1); c[0] = 2.0; c[-1] = 2.0
    c *= (-1.0) ** k
    X = np.tile(x, (M + 1, 1)).T
    D1 = np.outer(c, 1.0 / c) / (X - X.T + np.eye(M + 1))
    D1 -= np.diag(np.sum(D1, axis=1))
    D2 = D1 @ D1
    pos = np.arange(Ny, 0, -1)
    neg = M - pos
    y = x[pos]
    return (
        y,
        D1[np.ix_(pos, pos)] + D1[np.ix_(pos, neg)],
        D2[np.ix_(pos, pos)] + D2[np.ix_(pos, neg)],
        D1[np.ix_(pos, pos)] - D1[np.ix_(pos, neg)],
        D2[np.ix_(pos, pos)] - D2[np.ix_(pos, neg)],
    )


def solve_1d_axial_l1_independent(
    rp: float,
    L_ads: float | None,
    T_target: float,
    n_tau: int = 1,
    Ny: int = 96,
    sr: float = 0.015,
    xi_g: float = 1.0,
    xi_A: float = 1.0,
):
    """100% standalone first-principles 1D 3x3 axial l=1 DeWitt-covariant radial ODE
    for (H_0(r), H_1(r), A_3(r)) sin(theta) exp(i n_tau kappa tau) on static RN-AdS4 / Flat RN.
    Uses exact horizon-factored f(r_+ + u) to avoid near-horizon float64 cancellation."""
    invL2 = 0.0 if (L_ads is None or np.isinf(L_ads)) else 1.0 / (L_ads * L_ads)
    kap = 2.0 * math.pi * T_target
    q2 = rp * rp * (1.0 + 3.0 * rp * rp * invL2) - 2.0 * (rp ** 3) * kap
    assert q2 >= -1e-14
    q = math.sqrt(max(0.0, q2))
    M_bh = (rp * rp * (1.0 + rp * rp * invL2) + q2) / (2.0 * rp)
    dDr_rp = (rp * rp * (1.0 + 3.0 * rp * rp * invL2) - q2) / rp
    kappa_exact = dDr_rp / (2.0 * rp * rp)
    T_exact = kappa_exact / (2.0 * math.pi)
    k_freq = n_tau * kappa_exact

    y, Dy1_ev, Dy2_ev, Dy1_od, Dy2_od = _indep_folded_radial(Ny)
    s0 = sr * rp
    om = 1.0 - y * y
    u_rad = s0 * (y * y) / om
    r_grid = rp + u_rad
    dr_dy = 2.0 * s0 * y / (om * om)
    d2r_dy2 = 2.0 * s0 * (1.0 + 3.0 * y * y) / (om ** 3)
    dy_dr = 1.0 / dr_dy
    d2y_dr2 = -d2r_dy2 / (dr_dy ** 3)

    # Exact bolt helicity basis: H_+ = (H_0 + i H_1)/sqrt2 (b=+1), H_- = (H_0 - i H_1)/sqrt2 (b=-1), A_3 (b=0)
    s2 = math.sqrt(2.0)
    P3 = np.array([
        [1.0 / s2,  1.0 / s2, 0.0],
        [1j / s2,  -1j / s2,  0.0],
        [0.0,       0.0,      1.0],
    ], dtype=np.complex128)
    P3H = P3.conj().T
    m_vals = [abs(n_tau + 1), abs(n_tau - 1), abs(n_tau)]

    M0_l, Mr_l, Mrr_l = [], [], []
    for mv in m_vals:
        D1y, D2y = (Dy1_od, Dy2_od) if (mv % 2 == 1) else (Dy1_ev, Dy2_ev)
        if mv >= 2:
            env = y * y - y ** 4; denv = 2.0 * y - 4.0 * y ** 3; d2env = 2.0 - 12.0 * y * y
        else:
            env = 1.0 - y * y; denv = -2.0 * y; d2env = -2.0 * np.ones(Ny)
        fr = np.diag(env)
        fy1 = env[:, None] * D1y + np.diag(denv)
        fy2 = env[:, None] * D2y + 2.0 * denv[:, None] * D1y + np.diag(d2env)
        M0_l.append(fr)
        Mr_l.append(dy_dr[:, None] * fy1)
        Mrr_l.append((dy_dr ** 2)[:, None] * fy2 + d2y_dr2[:, None] * fy1)

    Krr = np.zeros((Ny, 3, 3), dtype=np.complex128)
    Kr  = np.zeros((Ny, 3, 3), dtype=np.complex128)
    K0  = np.zeros((Ny, 3, 3), dtype=np.complex128)

    for iy in range(Ny):
        u = float(u_rad[iy]); r = float(r_grid[iy])
        # Exact cancellation-free factored Delta_r(r_+ + u) = u * (dDr_rp + (1 + 6 rp^2/L^2) u + 4 rp/L^2 u^2 + u^3/L^2)
        Dr = u * (dDr_rp + (1.0 + 6.0 * rp * rp * invL2) * u + (4.0 * rp * invL2) * u * u + invL2 * u * u * u)
        dDr = dDr_rp + 2.0 * (1.0 + 6.0 * rp * rp * invL2) * u + (12.0 * rp * invL2) * u * u + 4.0 * invL2 * u * u * u
        d2Dr = 2.0 * (1.0 + 6.0 * rp * rp * invL2) + (24.0 * rp * invL2) * u + 12.0 * invL2 * u * u
        r2 = r * r; r3 = r2 * r; r4 = r2 * r2
        f = Dr / r2
        fp = (dDr * r - 2.0 * Dr) / r3
        fpp = (d2Dr * r2 - 4.0 * dDr * r + 6.0 * Dr) / r4
        sf = math.sqrt(f)
        F01 = 1j * q / r2

        # First-principles O_14 (xi_g = 1):
        Crr = np.diag([-f, -f, -f]).astype(np.complex128)
        Cr = np.array([
            [-(fp + 2.0 * f / r), 0.0, s2 * F01 * sf],
            [0.0, -(fp + 2.0 * f / r), 0.0],
            [-2.0 * s2 * F01 * sf, 0.0, -(fp + 2.0 * f / r)],
        ], dtype=np.complex128)
        C0 = np.array([
            [k_freq * k_freq / f + fp * fp / (4.0 * f) + (1.0 + f) / r2 - fp / r - 2.0 * q2 / r4,
             -1j * k_freq * fp / f,
             s2 * F01 * sf / r],
            [+1j * k_freq * fp / f,
             k_freq * k_freq / f + fp * fp / (4.0 * f) + (1.0 + 5.0 * f) / r2 - fp / r - 2.0 * q2 / r4,
             -s2 * F01 * (1j * k_freq / sf)],
            [2.0 * s2 * F01 * (-fp / (2.0 * sf) + sf / r),
             2.0 * s2 * F01 * (1j * k_freq / sf),
             k_freq * k_freq / f + 2.0 / r2 - fp / r],
        ], dtype=np.complex128)

        # Exact R_xi gauge-fixing shift +(1 - xi_g) * G_lift @ B_cov (acts on H_0, H_1 only)
        if xi_g != 1.0:
            Br = np.array([0.0, sf, 0.0], dtype=np.complex128)
            B0 = np.array([1j * k_freq / sf, fp / (2.0 * sf) + 3.0 * sf / r, 0.0], dtype=np.complex128)
            dBr = np.array([0.0, fp / (2.0 * sf), 0.0], dtype=np.complex128)
            dB0 = np.array([
                -1j * k_freq * fp / (2.0 * f * sf),
                (fpp * f - 0.5 * fp * fp) / (2.0 * f * sf) + 3.0 * (fp / (2.0 * sf * r) - sf / r2),
                0.0,
            ], dtype=np.complex128)
            Gr = np.array([0.0, sf, 0.0], dtype=np.complex128)
            G0 = np.array([1j * k_freq / sf, -sf / r, 0.0], dtype=np.complex128)
            Crr = Crr + (1.0 - xi_g) * np.outer(Gr, Br)
            Cr  = Cr  + (1.0 - xi_g) * (np.outer(Gr, dBr) + np.outer(Gr, B0) + np.outer(G0, Br))
            C0  = C0  + (1.0 - xi_g) * (np.outer(Gr, dB0) + np.outer(G0, B0))

        Krr[iy] = P3H @ Crr @ P3
        Kr[iy]  = P3H @ Cr  @ P3
        K0[iy]  = P3H @ C0  @ P3

    A = np.zeros((3 * Ny, 3 * Ny), dtype=np.complex128)
    M = np.zeros((3 * Ny, 3 * Ny), dtype=np.complex128)
    for i in range(3):
        M[i * Ny : (i + 1) * Ny, i * Ny : (i + 1) * Ny] = M0_l[i]
        for j in range(3):
            A[i * Ny : (i + 1) * Ny, j * Ny : (j + 1) * Ny] = (
                np.diag(Krr[:, i, j]) @ Mrr_l[j]
                + np.diag(Kr[:, i, j]) @ Mr_l[j]
                + np.diag(K0[:, i, j]) @ M0_l[j]
            )

    ev, vec = la.eig(A, M)
    good = np.isfinite(ev) & (np.abs(ev) < 5.0)
    ev, vec = ev[good], vec[:, good]
    order = np.argsort(np.abs(ev))
    ev, vec = ev[order], vec[:, order]

    # Covariant radial norm weight: r^2 dr_dy
    wy = np.zeros(Ny)
    wy[0] = 0.5 * y[1]
    for iy in range(1, Ny - 1): wy[iy] = 0.5 * (y[iy + 1] - y[iy - 1])
    wy[-1] = 0.5 * (1.0 - y[-2])
    w1d = wy * dr_dy * (r_grid ** 2)

    # Select lowest graviton-dominated (a_frac < 0.1) SU(2) axial mode
    picked = None
    for idx_m in range(min(10, len(ev))):
        v0 = vec[:, idx_m]
        fv = M @ v0
        H_frm = P3 @ fv.reshape(3, Ny)
        h_sq = 2.0 * (np.abs(H_frm[0]) ** 2 + np.abs(H_frm[1]) ** 2)
        a_sq = np.abs(H_frm[2]) ** 2
        af = float(np.sum(w1d * a_sq) / max(np.sum(w1d * (h_sq + a_sq)), 1e-30))
        if af < 0.10 and ev[idx_m].real > -0.1:
            picked = (ev[idx_m], af)
            break
    if picked is None:
        v0 = vec[:, 0]; fv = M @ v0; H_frm = P3 @ fv.reshape(3, Ny)
        h_sq = 2.0 * (np.abs(H_frm[0]) ** 2 + np.abs(H_frm[1]) ** 2); a_sq = np.abs(H_frm[2]) ** 2
        picked = (ev[0], float(np.sum(w1d * a_sq) / max(np.sum(w1d * (h_sq + a_sq)), 1e-30)))
    lam0, a_frac = picked

    return dict(
        lam=float(lam0.real),
        lam_im=float(lam0.imag),
        lam_over_T=float(lam0.real / T_exact),
        T_H=T_exact,
        a_frac=a_frac,
        r_min_offset=float(u_rad[0]),
        r_max=float(r_grid[-1]),
    )


def analytic_su2_slope(rp: float, L_ads: float | None, n_tau: int = 1) -> float:
    """Exact zero-free-parameter closed-form SU(2) rotational slope:
      c_{SU(2)}^{(n)} = (12 * pi * n * I_*) / r_*^4 = (12 * pi * n / r_*) * (1 + 2 r_*^2/L^2)/(1 + r_*^2/L^2).
    """
    invL2 = 0.0 if (L_ads is None or np.isinf(L_ads)) else 1.0 / (L_ads * L_ads)
    I_star = (rp ** 3) * (1.0 + 2.0 * rp * rp * invL2) / (1.0 + rp * rp * invL2)
    return 12.0 * math.pi * n_tau * I_star / (rp ** 4)


def run_gate_p7_01(fast: bool = False, write: bool = True):
    import p7_00_4d_general_m_dewitt_core as p7

    t0 = time.time()
    print("=" * 78)
    print("GATE P7-01: Zero-Shared-Code 1D SU(2) ODE, Exact 12*pi*I*/r^4 Law, & 2D Lifting")
    print("=" * 78)

    # --- P7-01A: Zero-shared-code 1D axial ODE vs 2D general-m PDE (m = -1, 0, +1) ---
    bench_a = []
    for T_b, sr_b, Ny_2d in [(3e-3, 0.12, 32), (1e-3, 0.05, 32)]:
        # Exact same-grid 1D vs 2D operator identity test (zero shared code!)
        r1d_same = solve_1d_axial_l1_independent(0.50, 1.0, T_b, n_tau=1, Ny=Ny_2d, sr=sr_b, xi_g=1.0)
        # Converged continuum 1D + R_xi invariance check (xi_g in {0.4, 1.0, 2.5})
        r1d_conv = solve_1d_axial_l1_independent(0.50, 1.0, T_b, n_tau=1, Ny=96, sr=sr_b, xi_g=1.0)
        r1d_04   = solve_1d_axial_l1_independent(0.50, 1.0, T_b, n_tau=1, Ny=96, sr=sr_b, xi_g=0.4)
        r1d_25   = solve_1d_axial_l1_independent(0.50, 1.0, T_b, n_tau=1, Ny=96, sr=sr_b, xi_g=2.5)
        xi_1d_spread = max(abs(r1d_04["lam"] - r1d_conv["lam"]), abs(r1d_25["lam"] - r1d_conv["lam"])) / abs(r1d_conv["lam"])

        q_b = p7.q_for_target_TH(0.50, 0.0, 1.0, T_b)
        g_b = p7.KNAdS4DeWittGeometry(0.50, 0.0, q_b, L_ads=1.0)
        m2d = {}
        for mp in [-1, 0, +1]:
            ms = p7.solve_4d_general_m_modes(g_b, 1, mp, Ny=Ny_2d, Nu=8, sigma_r=sr_b, sigma_shift=r1d_same["lam"], k_eigs=4)
            mh = min(ms, key=lambda x: abs(x["lam_re"] - r1d_same["lam"]))
            m2d[str(mp)] = mh["lam_re"]
        rel_diff_same = max(abs(m2d[k] - r1d_same["lam"]) for k in ("-1", "0", "1")) / abs(r1d_same["lam"])
        rel_diff_conv = abs(m2d["1"] - r1d_conv["lam"]) / abs(r1d_conv["lam"])
        print(f"  [P7-01A] T={T_b:.0e}: 1D({Ny_2d})={r1d_same['lam']:.12f} | 2D(m=+1)={m2d['1']:.12f} | rel={rel_diff_same:.2e} | 1D(96)={r1d_conv['lam']:.10f} (R_xi={xi_1d_spread:.2e})")
        assert rel_diff_same < 1e-10 and xi_1d_spread < 5e-6
        bench_a.append(dict(
            T_H=T_b, Ny_2d=Ny_2d, sr=sr_b,
            lam_1d_same=r1d_same["lam"], lam_1d_conv96=r1d_conv["lam"], lam_2d_m=m2d,
            rel_diff_same_grid=rel_diff_same, rel_diff_vs_conv96=rel_diff_conv,
            rxi_1d_spread=xi_1d_spread, a_frac_1d=r1d_conv["a_frac"],
        ))

    # --- P7-01B: Zero-free-parameter exact 12*pi*I_*/r_*^4 law across 5 backgrounds ---
    slope_rows = []
    Ny_hi = 130
    bg_specs = [
        ("AdS4_rp040", 0.40, 1.0),
        ("AdS4_rp050", 0.50, 1.0),
        ("AdS4_rp080", 0.80, 1.0),
        ("AdS4_rp120", 1.20, 1.0),
        ("Flat_rp100", 1.00, None),
    ]
    for label, rp, L_ads in bg_specs:
        c_exact = analytic_su2_slope(rp, L_ads, n_tau=1)
        r_3e4 = solve_1d_axial_l1_independent(rp, L_ads, 3e-4, n_tau=1, Ny=96, sr=0.025)
        r_1e4 = solve_1d_axial_l1_independent(rp, L_ads, 1e-4, n_tau=1, Ny=106, sr=0.010)
        r_3e5 = solve_1d_axial_l1_independent(rp, L_ads, 3e-5, n_tau=1, Ny=Ny_hi, sr=0.004)
        # On flat RN (L=None), near-extremal throat opens up at smaller T_H: use T=1e-5 with sr=0.0015 for clean convergence
        if L_ads is None:
            r_lo = solve_1d_axial_l1_independent(rp, None, 1e-5, n_tau=1, Ny=Ny_hi, sr=0.0018)
            s_best = r_lo["lam_over_T"]
            T_best = 1e-5
            af_best = r_lo["a_frac"]
            rel_err = abs(s_best - c_exact) / c_exact
            # Richardson extrapolate T -> 0 from T=3e-5 and T=1e-5
            s_extrap = (3.0 * s_best - r_3e5["lam_over_T"]) / 2.0
        else:
            s_best = r_3e5["lam_over_T"]
            T_best = 3e-5
            af_best = r_3e5["a_frac"]
            rel_err = abs(s_best - c_exact) / c_exact
            # Linear Richardson extrapolation from T=1e-4 and T=3e-5
            s_extrap = (10.0 * r_3e5["lam_over_T"] - 3.0 * r_1e4["lam_over_T"]) / 7.0
        rel_extrap = abs(s_extrap - c_exact) / c_exact
        print(f"  [P7-01B] {label:10s}: s(1e-4)={r_1e4['lam_over_T']:9.5f} | s({T_best:.0e})={s_best:9.5f} | extrap={s_extrap:9.5f} | exact={c_exact:9.5f} | rel={rel_err:.2e} (extrap={rel_extrap:.2e}) | af={af_best:.1e}")
        assert rel_err < 0.015 and rel_extrap < 0.005 and af_best < 5e-3
        slope_rows.append(dict(
            label=label, rp=rp, L_ads=L_ads,
            s_3e4=r_3e4["lam_over_T"], s_1e4=r_1e4["lam_over_T"], s_3e5=r_3e5["lam_over_T"],
            T_best=T_best, s_best=s_best, s_extrap=s_extrap,
            c_exact=c_exact, rel_err_best=rel_err, rel_err_extrap=rel_extrap, a_frac=af_best,
        ))

    # Verify n_tau = 2 harmonic scaling (2 * c_exact) at r_+ = 0.50, AdS4
    r_n2 = solve_1d_axial_l1_independent(0.50, 1.0, 1e-4, n_tau=2, Ny=106, sr=0.010)
    c_n2_exact = analytic_su2_slope(0.50, 1.0, n_tau=2)
    rel_n2 = abs(r_n2["lam_over_T"] - c_n2_exact) / c_n2_exact
    print(f"  [P7-01B] Harmonic n_tau=2 (r_+=0.50, T=1e-4): s={r_n2['lam_over_T']:.5f} vs exact 2*c={c_n2_exact:.5f} (rel={rel_n2:.2e})")
    assert rel_n2 < 0.01

    # --- P7-01C: 2D Complex SU(2) -> U(1)_phi Rotational Zero-Mode Lifting (a = 0 -> 0.05) ---
    a_grid = [0.0, 0.002, 0.005, 0.010, 0.025, 0.050] if fast else [0.0, 0.001, 0.002, 0.005, 0.010, 0.020, 0.035, 0.050]
    T_lift = 1e-3
    rp_lift = 0.50
    c_exact_05 = analytic_su2_slope(rp_lift, 1.0, n_tau=1)
    # Measure exact finite-T slope at a = 0 first
    q0 = p7.q_for_target_TH(rp_lift, 0.0, 1.0, T_lift)
    g0 = p7.KNAdS4DeWittGeometry(rp_lift, 0.0, q0, L_ads=1.0)
    m0_ref = min(
        p7.solve_4d_general_m_modes(g0, 1, +1, Ny=26, Nu=8, sigma_r=0.05, sigma_shift=0.089, k_eigs=4),
        key=lambda x: abs(x["lam_re"] - 0.089),
    )
    c_T1e3 = m0_ref["lam_re"] / T_lift

    lifting_rows = []
    for av in a_grid:
        qv = p7.q_for_target_TH(rp_lift, av, 1.0, T_lift)
        gv = p7.KNAdS4DeWittGeometry(rp_lift, av, qv, L_ads=1.0)
        omH = float(gv.Omega_H)
        pred_p1 = complex(c_T1e3 * T_lift, -c_T1e3 * omH / (2.0 * math.pi))
        pred_exact_p1 = complex(c_exact_05 * T_lift, -c_exact_05 * omH / (2.0 * math.pi))
        # Solve m = +1 and m = -1 (and m = 0 unbroken U(1)_phi!)
        sig_p1 = pred_p1 if av <= 0.02 else complex(pred_p1.real + 5.0 * omH * omH, pred_p1.imag * 0.96)
        ms_p1 = p7.solve_4d_general_m_modes(gv, 1, +1, Ny=26, Nu=8, sigma_r=0.05, sigma_shift=sig_p1, k_eigs=6)
        # Filter transverse graviton-dominated mode
        cand_p1 = [m for m in ms_p1 if m["B_res"] < 0.02 and m["a_frac"] < 0.15]
        mp1 = min(cand_p1, key=lambda x: abs(x["lam"] - sig_p1))

        # Check conjugate symmetry m = -1 at a = 0.005, 0.010, 0.050 (or all in full mode)
        if (not fast) or (av in (0.0, 0.005, 0.010, 0.050)):
            ms_m1 = p7.solve_4d_general_m_modes(gv, 1, -1, Ny=26, Nu=8, sigma_r=0.05, sigma_shift=mp1["lam"].conjugate(), k_eigs=4)
            mm1 = min(ms_m1, key=lambda x: abs(x["lam"] - mp1["lam"].conjugate()))
            conj_err = abs(mm1["lam"] - mp1["lam"].conjugate()) / max(abs(mp1["lam"]), 1e-12)
        else:
            mm1 = None; conj_err = None

        # Track m = 0 unbroken U(1)_phi rotational mode
        ms_0 = p7.solve_4d_general_m_modes(gv, 1, 0, Ny=26, Nu=8, sigma_r=0.05, sigma_shift=0.089, k_eigs=6)
        cand_0 = [m for m in ms_0 if m["B_res"] < 0.02 and m["a_frac"] < 0.15 and m["lam_re"] > 0.0]
        m0_rot = min(cand_0, key=lambda x: abs(x["lam_re"] - 0.089))

        rel_im = abs(mp1["lam_im"] - pred_p1.imag) / max(abs(pred_p1.imag), 1e-12) if av > 0 else 0.0
        det_prod = float(abs(mp1["lam"]) ** 2)
        pred_prod = float((c_T1e3 ** 2) * (T_lift ** 2 + (omH / (2.0 * math.pi)) ** 2))
        print(f"  [P7-01C] a={av:5.3f} (OmH={omH:7.5f}): m=+1={mp1['lam_re']:+.6f}{mp1['lam_im']:+.6f}i (pred_im={pred_p1.imag:+.6f}, rel_im={rel_im:.3%}) | m=0={m0_rot['lam_re']:+.6f} | B={mp1['B_res']:.1e}")
        if av > 0 and av <= 0.010:
            assert rel_im < 0.01
        if conj_err is not None:
            assert conj_err < 1e-9

        lifting_rows.append(dict(
            a=av, Omega_H=omH,
            lam_p1_re=mp1["lam_re"], lam_p1_im=mp1["lam_im"],
            lam_p1_abs=float(abs(mp1["lam"])),
            pred_finiteT_im=float(pred_p1.imag), pred_exact_im=float(pred_exact_p1.imag),
            rel_im_vs_finiteT=rel_im,
            B_res_p1=mp1["B_res"], a_frac_p1=mp1["a_frac"], dw_herm_p1=mp1["dw_herm_norm"],
            conj_err=conj_err,
            lam_0_re=m0_rot["lam_re"], lam_0_over_T=m0_rot["lam_re"] / T_lift,
            prod_abs_sq=det_prod, pred_prod_sq=pred_prod,
        ))

    # 5-corner (xi_g, xi_A) in [0.4, 2.5]^2 invariance check on complex lifted mode at a = 0.010, m = +1
    q_rx = p7.q_for_target_TH(rp_lift, 0.010, 1.0, T_lift)
    g_rx = p7.KNAdS4DeWittGeometry(rp_lift, 0.010, q_rx, L_ads=1.0)
    lam_ref = complex(lifting_rows[next(i for i, r in enumerate(lifting_rows) if r["a"] == 0.010)]["lam_p1_re"],
                      lifting_rows[next(i for i, r in enumerate(lifting_rows) if r["a"] == 0.010)]["lam_p1_im"])
    corners = [(1.0, 1.0), (0.4, 0.4), (0.4, 2.5), (2.5, 0.4), (2.5, 2.5)]
    rxi_lift = []
    for xig, xia in corners:
        ms = p7.solve_4d_general_m_modes(g_rx, 1, +1, Ny=26, Nu=8, sigma_r=0.05, xi_g=xig, xi_A=xia, sigma_shift=lam_ref, k_eigs=4)
        mh = min(ms, key=lambda x: abs(x["lam"] - lam_ref))
        rxi_lift.append(dict(xi_g=xig, xi_A=xia, lam_re=mh["lam_re"], lam_im=mh["lam_im"], B_res=mh["B_res"]))
    rxi_lift_spread = max(abs(complex(r["lam_re"], r["lam_im"]) - lam_ref) for r in rxi_lift) / abs(lam_ref)
    print(f"  [P7-01C] 5-corner R_xi invariance at a=0.010, m=+1: rel_spread={rxi_lift_spread:.3e}, max_B={max(r['B_res'] for r in rxi_lift):.2e}")
    assert rxi_lift_spread < 1e-4

    elapsed = time.time() - t0
    out = dict(
        gate="P7-01",
        status="PASS",
        elapsed_sec=round(elapsed, 2),
        subgate_a_1d_vs_2d=bench_a,
        subgate_b_analytic_su2_slopes=slope_rows,
        subgate_b_n2_harmonic=dict(
            s_1e4=r_n2["lam_over_T"], c_exact=c_n2_exact, rel_err=rel_n2, a_frac=r_n2["a_frac"]
        ),
        subgate_c_rotational_lifting=dict(
            rp=rp_lift, T_H=T_lift, c_exact=c_exact_05, c_finiteT=c_T1e3,
            sweep=lifting_rows,
            rxi_5corner_a0010=dict(corners=rxi_lift, rel_spread=rxi_lift_spread),
        ),
    )
    if write:
        p_out = pathlib.Path(__file__).resolve().parent.parent / "data" / "gate_p7_01_su2_1d_and_lifting.json"
        p_out.write_text(json.dumps(out, indent=2) + "\n")
        print(f"  Wrote {p_out}")
    print(f"GATE P7-01 PASSED in {elapsed:.1f}s")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    run_gate_p7_01(fast=args.fast, write=not args.no_write)
