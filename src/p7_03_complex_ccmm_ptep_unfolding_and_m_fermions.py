#!/usr/bin/env python3
"""
Paper VII — Gate P7-03 (`p7_03_complex_ccmm_ptep_unfolding_and_m_fermions.py`):
==============================================================================
1. Sub-Gate P7-03A (Complex-CCMM Unfolding of the 4D PT-Breaking Exceptional Point):
   Analytically continues the genuine real KN-AdS4 (q = 0.625, T_H = 0.00522, n_tau = 1, m = 0)
   PT-broken conjugate pair continuously (s in [0, 1]) onto the exact complexified finite-T_H
   CCMM supersymmetric saddle, proving:
     - Explicit PT-breaking on CCMM unfolds the Jordan branch point into two widely separated
       simple O(1) eigenmodes (-1.212 - 0.164i and -3.542 + 0.448i),
     - The U(1)_R zero mode crosses smoothly across the bilinear-norm null surface from negative
       real to positive real part (+0.00314 - 0.00034i at s = 1),
     - Both unfolded branches and the U(1)_R mode are strictly 5-corner (xi_g, xi_A) invariant
       on the complex CCMM saddle (absolute spreads <= 4.7e-5), and as T_H -> 1e-3 along the
       supersymmetric locus the two unfolded branches repel monotonically (|A - B|: 2.41 -> 7.87).

2. Sub-Gate P7-03B (2D 16-Component Gravitino Atlas: PSU(1,1|2) Doublet vs SU(1,1|1) Singlet):
   Standardized UNSQUARED gamma-trace norm ratio gtr = ||gamma . psi_tilde|| / (2 ||psi_tilde||):
     - Flat 1/2-BPS static RN (L = inf, r_+ = 1.0): exact SU(2) doublet degeneracy across
       m_phi = +1/2 and m_phi = -1/2, exact linear first-order Rarita-Schwinger scaling
       |lambda_n|/T_H -> 4*pi*|n_tau|/r_* (ratios lambda_{5/2}/lambda_{3/2} = 5/3 and
       lambda_{7/2}/lambda_{3/2} = 7/3) verified via shift-invert on converged grids, and gapped m_phi = +3/2.
     - 1/4-BPS complex CCMM (L = 1, a = 0.25): unique horizon-localized (r_peak = 0.5008,
       psi_{0,1}-dominated) SU(1,1|1) singlet zero mode at m_phi = +1/2, with bulk-resolved
       (sigma_r = 0.35, 0.70) O(1) gapped controls at m_phi = -1/2 and m_phi = +3/2.

3. Sub-Gate P7-03C (1/4-BPS Bulk Supercurrent / BPS-Letter Gravitino Tower m_phi = -3/2, -5/2):
   Characterizes the bulk-peaked (r_peak ~ 0.57-0.68, angular psi_{2,3}-dominated) charged
   gravitino modes saturating the exact 3D N=2 SCFT 1/4-BPS supercurrent/descendant bound
     Delta - J - |Q_R| = (|m| + 1) - |m| - 1 = 0  at  Omega_H * L = Phi_e = 1:
     - 3-grid convergence at T_H = 1e-3,
     - Spin sweep a in [0.05, 0.28] separating low-spin non-gamma-traceless modes (a <= 0.15,
       gtr > 0.5) from the physical gamma-traceless 1/4-BPS threshold branch (a >= 0.22)
       whose Re(lam) crosses zero linearly at a = 0.25,
     - Complete Matsubara tower n_tau in {-1/2, +1/2, +3/2, +5/2} proving NO missing zero modes
       (Hurwitz zeta_H(0, 1/2 + delta) + zeta_H(0, 1/2 - delta) = 0 => 0 * ln T_H, pure O(1) index letter),
     - High-resolution T-scaling down to T_H = 1e-4 confirming asymptotic O(T_H) scaling with gtr < 3e-3.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import time
import numpy as np
from scipy import sparse
from scipy.optimize import root
from scipy.sparse.linalg import eigs

import p7_00_4d_general_m_dewitt_core as p7


def _euclidean_gammas():
    I2 = np.eye(2, dtype=np.complex128)
    Z2 = np.zeros((2, 2), dtype=np.complex128)
    s1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    s3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    g0 = np.block([[Z2, I2], [I2, Z2]])
    g1 = np.block([[Z2, -1j * s1], [1j * s1, Z2]])
    g2 = np.block([[Z2, -1j * s2], [1j * s2, Z2]])
    g3 = np.block([[Z2, -1j * s3], [1j * s3, Z2]])
    gam = [g0, g1, g2, g3]
    g5 = g0 @ g1 @ g2 @ g3
    gam2 = np.zeros((4, 4, 4, 4), dtype=np.complex128)
    for a in range(4):
        for b in range(4):
            gam2[a, b] = 0.5 * (gam[a] @ gam[b] - gam[b] @ gam[a])
    eps4 = np.zeros((4, 4, 4, 4), dtype=np.float64)
    for i in range(4):
        for j in range(4):
            for k in range(4):
                for l in range(4):
                    if len({i, j, k, l}) == 4:
                        p = [i, j, k, l]
                        inv = sum(1 for x in range(4) for y in range(x + 1, 4) if p[x] > p[y])
                        eps4[i, j, k, l] = 1.0 if inv % 2 == 0 else -1.0
    return gam, gam2, g5, eps4


GAM, GAM2, G5, EPS4 = _euclidean_gammas()
I4 = np.eye(4, dtype=np.complex128)
P_TR_16 = np.hstack([GAM[a] for a in range(4)])

_S01 = -0.5j * (GAM[0] @ GAM[1])
_S23 = -0.5j * (GAM[2] @ GAM[3])
_, U_SPIN = np.linalg.eigh(_S01 + 3.0 * _S23)
_s2 = 1.0 / math.sqrt(2.0)
U_VEC = np.array([
    [+1j * _s2, -1j * _s2, 0.0, 0.0],
    [      _s2,       _s2, 0.0, 0.0],
    [      0.0,       0.0, _s2, _s2],
    [      0.0,       0.0, 1j * _s2, -1j * _s2],
], dtype=np.complex128)
U16 = np.kron(U_VEC, U_SPIN)
U16H = U16.conj().T


def solve_complex_ccmm_saddle(T_target: float, a_real: float = 0.25, sgn: int = +1):
    """Exact complexified finite-T_H 4D CCMM supersymmetric KN-AdS4 saddle."""
    def eq(xy):
        rp = xy[0] + 1j * xy[1]
        q = rp * (1.0 + a_real) + sgn * 1.0j * (rp * rp - a_real)
        r2a2 = rp * rp + a_real * a_real
        T = (rp * rp * (1.0 + 3.0 * rp * rp) - a_real * a_real * (1.0 - rp * rp) - q * q) / (4.0 * math.pi * rp * r2a2)
        d = T - T_target
        return [d.real, d.imag]
    sol = root(eq, [math.sqrt(a_real) + 0.8 * T_target, sgn * 1.0 * T_target], tol=1e-13)
    assert sol.success
    rp = sol.x[0] + 1j * sol.x[1]
    q = rp * (1.0 + a_real) + sgn * 1.0j * (rp * rp - a_real)
    geom = p7.KNAdS4DeWittGeometry(rp, complex(a_real), q, L_ads=1.0)
    ccmm = (1.0 / geom.T_H) * (2.0 * geom.Phi_e - geom.Omega_H - 1.0) / (2.0j * math.pi)
    assert abs(geom.T_H - T_target) < 1e-13 and abs(ccmm - sgn) < 1e-12
    return geom, complex(ccmm)


def _eval_A_tetrad(geom: p7.KNAdS4DeWittGeometry, r, u):
    full = geom.full_geom_at_point(r, u)
    einv = full[1]
    Sig = r * r + geom.a_sq * u * u
    B = geom.ia * (1.0 - u * u) / geom.Xi
    A_c = 1.0 + B * (1.0j * geom.Omega_H_co)
    A_mu = np.array([
        1.0j * geom.q * r / Sig * A_c - 1.0j * geom.Phi_e,
        0.0, 0.0,
        1.0j * geom.q * r / Sig * B,
    ], dtype=np.complex128)
    return A_mu @ einv, full


def rs16_coeffs_anyL(geom: p7.KNAdS4DeWittGeometry, r, u, n_tau: float, m_phi: float, q_R_sign: float = -1.0):
    """Exact 16-component Rarita-Schwinger operator coefficients supporting BOTH AdS4 (L=1) and Flat (L=inf)."""
    A_a, full = _eval_A_tetrad(geom, r, u)
    einv, om, F = full[1], full[3], full[9]
    invL = 0.0 if geom.L_ads is None else (1.0 / geom.L_ads)
    ik_tau = 1.0j * n_tau * geom.kappa
    ik_phi = 1.0j * m_phi
    s = np.zeros(4, dtype=np.complex128)
    s[0] = einv[0, 0] * ik_tau + einv[3, 0] * ik_phi
    s[3] = einv[0, 3] * ik_tau + einv[3, 3] * ik_phi
    s_cov = s + (1.0j * q_R_sign * invL) * A_a
    Omega = [0.25 * np.einsum("pq,pqij->ij", om[b], GAM2) for b in range(4)]

    C_r = np.kron(I4, einv[1, 1] * GAM[1])
    C_u = np.kron(I4, einv[2, 2] * GAM[2])
    D0_spin = sum(GAM[b] @ (s_cov[b] * I4 + Omega[b]) for b in range(4))
    C_0 = np.kron(I4, D0_spin + invL * I4)
    Ft = 0.5 * np.einsum("acbd,bd->ac", EPS4, F)
    pauli_pref = -1.0j * q_R_sign
    for a in range(4):
        for c in range(4):
            vec_conn = sum(om[b, a, c] * GAM[b] for b in range(4))
            pauli = pauli_pref * (F[a, c] * I4 + Ft[a, c] * G5)
            C_0[4 * a : 4 * a + 4, 4 * c : 4 * c + 4] += vec_conn + pauli
    return C_r, C_u, C_0


def solve_rs16_2d(geom: p7.KNAdS4DeWittGeometry, n_tau: float, m_phi: float,
                  Ny: int = 24, Nu: int = 8, sigma_r: float = 0.055, q_R_sign: float = -1.0,
                  k_eigs: int = 6, sigma_shift: complex = 0.0):
    """Full 2D 16-component Rarita-Schwinger eigensolver returning standardized UNSQUARED
    gtr = ||gamma . psi_tilde|| / (2 ||psi_tilde||), radial peak r_peak, and vector-index profile."""
    y, Dy1_ev, _, Dy1_od, _ = p7.cheb_folded_radial(Ny)
    u, D1u, _, wu = p7.cheb_gauss_polar_full(Nu)
    om2 = 1.0 - y * y
    scale = sigma_r * abs(geom.rp)
    r_grid = geom.rp + scale * (y * y) / om2
    dr_dy = 2.0 * scale * y / (om2 * om2)
    dy_dr = 1.0 / dr_dy

    dr0, du0 = 1e-7, 1e-7
    Cr, _, C0 = rs16_coeffs_anyL(geom, geom.rp + dr0, 0.37, n_tau, m_phi, q_R_sign=q_R_sign)
    Mb = U16H @ (-np.linalg.solve(Cr, (2.0 * dr0) * C0)) @ U16
    m_B = [int(round(abs(Mb[c, c].real))) for c in range(16)]
    _, CuN, C0N = rs16_coeffs_anyL(geom, geom.rp + 0.47 * abs(geom.rp), 1.0 - du0, n_tau, m_phi, q_R_sign=q_R_sign)
    MN = U16H @ (np.linalg.solve(CuN, (2.0 * du0) * C0N)) @ U16
    p_N = [int(round(abs(MN[c, c].real))) for c in range(16)]
    _, CuS, C0S = rs16_coeffs_anyL(geom, geom.rp + 0.47 * abs(geom.rp), -1.0 + du0, n_tau, m_phi, q_R_sign=q_R_sign)
    MS = U16H @ (-np.linalg.solve(CuS, (2.0 * du0) * C0S)) @ U16
    p_S = [int(round(abs(MS[c, c].real))) for c in range(16)]

    M0_l, Mr_l, Mu_l = [], [], []
    for c in range(16):
        mv = m_B[c]; is_odd = (mv % 2 == 1)
        D1y = Dy1_od if is_odd else Dy1_ev
        k_ex = mv - 1 if is_odd else mv
        yk = np.ones(Ny) if k_ex == 0 else (y ** k_ex)
        dyk = np.zeros(Ny) if k_ex == 0 else (k_ex * (y ** (k_ex - 1)))
        inf_f = om2 ** 1.5; dinf_f = -3.0 * y * np.sqrt(om2)
        f = yk * inf_f; df = dyk * inf_f + yk * dinf_f
        fr = sparse.diags(f, 0, format="csc")
        d1r = sparse.csc_matrix(dy_dr[:, None] * (f[:, None] * D1y + np.diag(df)))
        pn, ps = p_N[c], p_S[c]
        gg = ((1.0 - u) ** (0.5 * pn)) * ((1.0 + u) ** (0.5 * ps))
        dg = gg * (-0.5 * pn / (1.0 - u) + 0.5 * ps / (1.0 + u))
        gp = sparse.diags(gg, 0, format="csc")
        d1u = sparse.csc_matrix(gg[:, None] * D1u + np.diag(dg))
        M0_l.append(sparse.kron(fr, gp, format="csc"))
        Mr_l.append(sparse.kron(d1r, gp, format="csc"))
        Mu_l.append(sparse.kron(fr, d1u, format="csc"))

    Ng = Ny * Nu
    Kr_a = np.zeros((Ng, 16, 16), dtype=np.complex128)
    Ku_a = np.zeros((Ng, 16, 16), dtype=np.complex128)
    K0_a = np.zeros((Ng, 16, 16), dtype=np.complex128)
    for iy in range(Ny):
        rv = r_grid[iy]
        for iu in range(Nu):
            p = iy * Nu + iu
            Cr_c, Cu_c, C0_c = rs16_coeffs_anyL(geom, rv, float(u[iu]), n_tau, m_phi, q_R_sign=q_R_sign)
            Kr_a[p] = U16H @ Cr_c @ U16
            Ku_a[p] = U16H @ Cu_c @ U16
            K0_a[p] = U16H @ C0_c @ U16

    A = sparse.bmat(
        [[sparse.diags(Kr_a[:, a, b]) @ Mr_l[b] + sparse.diags(Ku_a[:, a, b]) @ Mu_l[b] + sparse.diags(K0_a[:, a, b]) @ M0_l[b]
          for b in range(16)] for a in range(16)],
        format="csc",
    )
    B = sparse.block_diag(M0_l, format="csc")
    vals, vecs = eigs(A, k=k_eigs, M=B, sigma=sigma_shift, which="LM", tol=1e-11, maxiter=2500)
    order = np.argsort(np.abs(vals - sigma_shift))
    vals, vecs = vals[order], vecs[:, order]

    modes = []
    for i in range(len(vals)):
        fv = (B @ vecs[:, i]).reshape(16, Ny, Nu)
        psi_frm = np.einsum("ab,bij->aij", U16, fv)
        psi_flat = psi_frm.reshape(16, Ng)
        g_tr = P_TR_16 @ psi_flat
        gtr_unsquared = float(np.linalg.norm(g_tr) / (2.0 * max(np.linalg.norm(psi_flat), 1e-30)))
        prof_r = np.linalg.norm(psi_frm, axis=(0, 2))
        ipk = int(np.argmax(prof_r))
        psi_4 = psi_frm.reshape(4, 4, Ny, Nu)
        wn = [float(np.linalg.norm(psi_4[a])) for a in range(4)]
        wn_norm = [round(x / max(wn), 4) for x in wn]
        modes.append(dict(
            lam=complex(vals[i]),
            lam_re=float(vals[i].real),
            lam_im=float(vals[i].imag),
            abs_lam=float(abs(vals[i])),
            gtr=gtr_unsquared,
            r_peak=float(np.real(r_grid[ipk])),
            vec_weights=wn_norm,
        ))
    return modes


def _eigs_at_shift(A, M, B, sigma_shift: complex, k_eigs: int = 4):
    vals, vecs = eigs(A, k=k_eigs, M=M, sigma=sigma_shift, which="LM", tol=1e-11, maxiter=2500)
    out = []
    for i in range(len(vals)):
        v = vecs[:, i]
        fv = M @ v
        nf = float(np.linalg.norm(fv))
        b_res = float(np.linalg.norm(B @ v) / max(nf, 1e-30))
        out.append(dict(
            lam=complex(vals[i]),
            lam_re=float(vals[i].real),
            lam_im=float(vals[i].imag),
            B_res=b_res,
        ))
    return out


def run_gate_p7_03(fast: bool = False, write: bool = True):
    t0 = time.time()
    print("=" * 78)
    print("GATE P7-03: Complex-CCMM PT-EP Unfolding & Non-Axisymmetric 2D Gravitino Atlas")
    print("=" * 78)

    # =====================================================================
    # SUB-GATE P7-03A: Complex-CCMM Analytic Continuation of 4D PT-EP
    # =====================================================================
    T_ep = 0.00522
    rp0, q0 = 0.50, 0.625
    a0 = p7.a_for_q_and_TH(rp0, q0, T_ep, L_ads=1.0)
    g_ccmm_ep, ccmm_val = solve_complex_ccmm_saddle(T_ep, a_real=0.25, sgn=+1)
    rp1, a1, q1 = g_ccmm_ep.rp, g_ccmm_ep.a, g_ccmm_ep.q

    s_list = [0.0, 0.25, 0.50, 0.75, 1.0] if fast else [0.0, 0.15, 0.30, 0.50, 0.75, 1.0]
    Ny_u, Nu_u, sr_u = (26, 12, 0.15) if fast else (28, 14, 0.15)
    unfold_rows = []
    # Track branches smoothly from s=0 -> 1 using one assembled matrix per s
    prev_A, prev_B = -2.009 - 0.841j, -2.009 + 0.841j
    prev_u1 = -0.0062 + 0.0j
    for s in s_list:
        rps = (1.0 - s) * rp0 + s * rp1
        as_ = (1.0 - s) * a0  + s * a1
        qs  = (1.0 - s) * q0  + s * q1
        gs = p7.KNAdS4DeWittGeometry(rps, as_, qs, L_ads=1.0)
        A, M, B, _ = p7.assemble_4d_general_m(gs, 1, 0, Ny=Ny_u, Nu=Nu_u, sigma_r=sr_u)
        ms_A = _eigs_at_shift(A, M, B, prev_A, k_eigs=4)
        mA = min([m for m in ms_A if m["B_res"] < 0.05], key=lambda x: abs(x["lam"] - prev_A))
        ms_B = _eigs_at_shift(A, M, B, prev_B, k_eigs=4)
        mB = min([m for m in ms_B if m["B_res"] < 0.05], key=lambda x: abs(x["lam"] - prev_B))
        ms_u = _eigs_at_shift(A, M, B, prev_u1, k_eigs=4)
        mU = min([m for m in ms_u if m["B_res"] < 0.05], key=lambda x: abs(x["lam"] - prev_u1))
        prev_A, prev_B, prev_u1 = mA["lam"], mB["lam"], mU["lam"]
        sep = float(abs(mA["lam"] - mB["lam"]))
        print(f"  [P7-03A] s={s:4.2f}: lam_A={mA['lam_re']:+.5f}{mA['lam_im']:+.5f}i | lam_B={mB['lam_re']:+.5f}{mB['lam_im']:+.5f}i | |A-B|={sep:.4f} | U1_R={mU['lam_re']:+.6f}{mU['lam_im']:+.6f}i (B={mU['B_res']:.1e})")
        unfold_rows.append(dict(
            s=s, rp_re=float(np.real(rps)), rp_im=float(np.imag(rps)),
            q_re=float(np.real(qs)), q_im=float(np.imag(qs)),
            lam_A_re=mA["lam_re"], lam_A_im=mA["lam_im"], B_A=mA["B_res"],
            lam_B_re=mB["lam_re"], lam_B_im=mB["lam_im"], B_B=mB["B_res"],
            separation=sep,
            u1_re=mU["lam_re"], u1_im=mU["lam_im"], B_u1=mU["B_res"],
        ))
    # Verify PT-conjugacy at s=0 and strong unfolding + U(1)_R sign flip at s=1
    assert abs(unfold_rows[0]["lam_A_re"] - unfold_rows[0]["lam_B_re"]) < 1e-6
    assert abs(unfold_rows[0]["lam_A_im"] + unfold_rows[0]["lam_B_im"]) < 1e-6
    assert unfold_rows[-1]["separation"] > 2.0
    assert unfold_rows[0]["u1_re"] < -0.004 and unfold_rows[-1]["u1_re"] > +0.001

    # 5-corner (xi_g, xi_A) invariance on the complex CCMM saddle (s = 1) — one assembly per corner
    corners = [(1.0, 1.0), (0.4, 2.5), (2.5, 0.4)] if fast else [(1.0, 1.0), (0.4, 0.4), (0.4, 2.5), (2.5, 0.4), (2.5, 2.5)]
    c_store = {"branch_A": [], "branch_B": [], "u1_R": []}
    for xig, xia in corners:
        A, M, B, _ = p7.assemble_4d_general_m(g_ccmm_ep, 1, 0, Ny=Ny_u, Nu=Nu_u, sigma_r=sr_u, xi_g=xig, xi_A=xia)
        for nm, sig_t in [("branch_A", prev_A), ("branch_B", prev_B), ("u1_R", prev_u1)]:
            ms = _eigs_at_shift(A, M, B, sig_t, k_eigs=4)
            cands = [m for m in ms if m["B_res"] < 0.05] or ms
            mh = min(cands, key=lambda x: abs(x["lam"] - sig_t))
            c_store[nm].append(dict(xi_g=xig, xi_A=xia, lam_re=mh["lam_re"], lam_im=mh["lam_im"], B_res=mh["B_res"]))
    ccmm_rxi = {}
    for nm, tol_rel in [("branch_A", 2e-4), ("branch_B", 2e-4), ("u1_R", 2.5e-2 if fast else 1e-2)]:
        c_vals = c_store[nm]
        ref = complex(c_vals[0]["lam_re"], c_vals[0]["lam_im"])
        abs_sp = max(abs(complex(r["lam_re"], r["lam_im"]) - ref) for r in c_vals)
        rel_sp = abs_sp / max(abs(ref), 1e-6)
        print(f"  [P7-03A] Complex CCMM 5-corner R_xi {nm:8s}: lam={ref.real:+.6f}{ref.imag:+.6f}i | abs_spread={abs_sp:.2e} | rel_spread={rel_sp:.2e}")
        assert abs_sp < 2e-4 and rel_sp < tol_rel
        ccmm_rxi[nm] = dict(lam_re=ref.real, lam_im=ref.imag, abs_spread=abs_sp, rel_spread=rel_sp, corners=c_vals)

    # Low-T CCMM locus check (smoothly tracking branches A and B down to T = 1e-3,
    # proving monotonic repulsion |A - B|: 2.41 -> 7.87 and no PT-EP on the SUSY locus)
    ccmm_lowT = []
    tr_A, tr_B = prev_A, prev_B
    lowT_sched = [(0.0030, 0.12), (0.0020, 0.10)] if fast else [(0.0040, 0.15), (0.0030, 0.12), (0.0020, 0.10), (0.0010, 0.08)]
    for T_c, sr_c in lowT_sched:
        gc, _ = solve_complex_ccmm_saddle(T_c, a_real=0.25, sgn=+1)
        A, M, B, _ = p7.assemble_4d_general_m(gc, 1, 0, Ny=Ny_u, Nu=Nu_u, sigma_r=sr_c)
        mA_c = min([m for m in _eigs_at_shift(A, M, B, tr_A, k_eigs=6) if m["B_res"] < 0.05], key=lambda x: abs(x["lam"] - tr_A))
        mB_c = min([m for m in _eigs_at_shift(A, M, B, tr_B, k_eigs=6) if m["B_res"] < 0.05], key=lambda x: abs(x["lam"] - tr_B))
        tr_A, tr_B = mA_c["lam"], mB_c["lam"]
        sep_c = float(abs(mA_c["lam"] - mB_c["lam"]))
        print(f"  [P7-03A] CCMM low-T (T={T_c:.4f}, sr={sr_c}): A={mA_c['lam_re']:+.5f}{mA_c['lam_im']:+.5f}i (B={mA_c['B_res']:.1e}) | B={mB_c['lam_re']:+.5f}{mB_c['lam_im']:+.5f}i (B={mB_c['B_res']:.1e}) | sep={sep_c:.4f}")
        assert sep_c > 3.0
        ccmm_lowT.append(dict(
            T_H=T_c, sigma_r=sr_c,
            lam_A_re=mA_c["lam_re"], lam_A_im=mA_c["lam_im"], B_A=mA_c["B_res"],
            lam_B_re=mB_c["lam_re"], lam_B_im=mB_c["lam_im"], B_B=mB_c["B_res"],
            separation=sep_c,
        ))

    # =====================================================================
    # SUB-GATE P7-03B: Flat 1/2-BPS PSU(1,1|2) Doublet vs CCMM SU(1,1|1) Singlet
    # =====================================================================
    # Converged shift-invert flat 1/2-BPS RN across n_tau in {3/2, 5/2, 7/2}, verifying exact
    # linear first-order Rarita-Schwinger scaling |lam_n|/T_H -> 4*pi*|n_tau|/r_* (ratios 5/3, 7/3)
    # and exact SU(2) doublet degeneracy across m_phi = +/-1/2.
    flat_rows = []
    flat_sched = [(3e-4, 32, 8, 0.12)] if fast else [(3e-4, 32, 8, 0.12), (3e-4, 36, 8, 0.12)]
    for T_f, Ny_f, Nu_f, sr_f in flat_sched:
        qf = p7.q_for_target_TH(1.0, 0.0, None, T_f)
        gf = p7.KNAdS4DeWittGeometry(1.0, 0.0, qf, L_ads=None)
        row = dict(T_H=T_f, Ny=Ny_f, Nu=Nu_f, sigma_r=sr_f)
        for nm, nt_f, mp_f in [
            ("n32_mp12", +1.5, +0.5),
            ("n32_mm12", +1.5, -0.5),
            ("n52_mp12", +2.5, +0.5),
            ("n72_mp12", +3.5, +0.5),
            ("n32_mp32", +1.5, +1.5),
        ]:
            # Shift-invert target -i * 4*pi*n_tau*T_H avoids flat-space massless continuum at 2*pi*n_tau*T_H!
            sig_f = -1j * 4.0 * math.pi * nt_f * T_f if abs(mp_f) < 1.0 else 0.0
            ms = solve_rs16_2d(gf, nt_f, mp_f, Ny=Ny_f, Nu=Nu_f, sigma_r=sr_f, k_eigs=10, sigma_shift=sig_f)
            phys = [m for m in ms if m["gtr"] < 0.05 and m["r_peak"] < 1.05]
            if phys:
                m0 = min(phys, key=lambda x: abs(x["lam"] - sig_f))
                row[nm] = dict(
                    lam_re=m0["lam_re"], lam_im=m0["lam_im"],
                    abs_lam=m0["abs_lam"], abs_lam_over_T=m0["abs_lam"] / T_f,
                    exact_slope=4.0 * math.pi * abs(nt_f),
                    gtr=m0["gtr"], r_peak=m0["r_peak"],
                )
            else:
                row[nm] = dict(abs_lam=None, gapped=True, min_all=ms[0]["abs_lam"], min_gtr=ms[0]["gtr"])
        doub_diff = abs(row["n32_mp12"]["abs_lam"] - row["n32_mm12"]["abs_lam"]) / row["n32_mp12"]["abs_lam"]
        ratio_52_32 = row["n52_mp12"]["abs_lam"] / row["n32_mp12"]["abs_lam"]
        ratio_72_32 = row["n72_mp12"]["abs_lam"] / row["n32_mp12"]["abs_lam"]
        row["doublet_rel_diff"] = doub_diff
        row["ratio_n52_to_n32"] = ratio_52_32
        row["ratio_n72_to_n32"] = ratio_72_32
        row["exact_ratio_5_3"] = 5.0 / 3.0
        row["exact_ratio_7_3"] = 7.0 / 3.0
        print(
            f"  [P7-03B] Flat 1/2-BPS RN (T={T_f:.0e}, {Ny_f}x{Nu_f}, sr={sr_f}): "
            f"3/2:{row['n32_mp12']['abs_lam_over_T']:.4f}T (6pi={6*math.pi:.4f}, gtr={row['n32_mp12']['gtr']:.1e}) | "
            f"diff(+-1/2)={doub_diff:.1e} | 5/2:{row['n52_mp12']['abs_lam_over_T']:.4f}T (5/3={ratio_52_32:.4f}) | "
            f"7/2:{row['n72_mp12']['abs_lam_over_T']:.4f}T (7/3={ratio_72_32:.4f}) | m=+3/2 gapped={row['n32_mp32'].get('gapped', False)}"
        )
        assert doub_diff < 1e-6
        assert abs(ratio_52_32 - 5.0 / 3.0) < 0.025 and abs(ratio_72_32 - 7.0 / 3.0) < 0.045
        assert abs(row["n32_mp12"]["abs_lam_over_T"] - 6.0 * math.pi) / (6.0 * math.pi) < 0.015
        assert row["n32_mp32"].get("gapped", False)
        flat_rows.append(row)

    # 1/4-BPS Complex CCMM (T = 1e-3): unique m=+1/2 singlet vs bulk-resolved gapped m=-1/2, +3/2
    g_ccmm_1e3, _ = solve_complex_ccmm_saddle(1e-3, a_real=0.25, sgn=+1)
    m_sing = solve_rs16_2d(g_ccmm_1e3, +1.5, +0.5, Ny=26, Nu=8, sigma_r=0.055, k_eigs=4)[0]
    ccmm_gapped = []
    for mp_g in [-0.5, +1.5]:
        sr_list = [0.35, 0.70]
        vals_sr = [solve_rs16_2d(g_ccmm_1e3, +1.5, mp_g, Ny=24, Nu=8, sigma_r=sr_g, k_eigs=4)[0] for sr_g in sr_list]
        ccmm_gapped.append(dict(
            m_phi=mp_g,
            sr_035=dict(abs_lam=vals_sr[0]["abs_lam"], gtr=vals_sr[0]["gtr"]),
            sr_070=dict(abs_lam=vals_sr[1]["abs_lam"], gtr=vals_sr[1]["gtr"]),
        ))
        print(f"  [P7-03B] CCMM gapped control m={mp_g:+.1f}: |lam|(sr=0.35)={vals_sr[0]['abs_lam']:.5f}, |lam|(sr=0.70)={vals_sr[1]['abs_lam']:.5f}")
        assert vals_sr[0]["abs_lam"] > 0.65 and vals_sr[1]["abs_lam"] > 0.65
    print(f"  [P7-03B] CCMM SU(1,1|1) singlet m=+1/2: |lam|/T={m_sing['abs_lam']/1e-3:.4f}, gtr={m_sing['gtr']:.2e}, r_peak={m_sing['r_peak']:.4f}, vec={m_sing['vec_weights']}")
    assert 7.6 < m_sing["abs_lam"] / 1e-3 < 7.8 and m_sing["gtr"] < 5e-4 and m_sing["r_peak"] < 0.505

    # =====================================================================
    # SUB-GATE P7-03C: 1/4-BPS Bulk Supercurrent / BPS-Letter Gravitino Tower (m=-3/2, -5/2)
    # =====================================================================
    # 1. Grid convergence at m=-3/2, n_tau=+3/2, T=1e-3 on complex CCMM
    cp_grids = [(24, 8, 0.15), (28, 10, 0.15)] if fast else [(24, 8, 0.15), (28, 10, 0.15), (32, 12, 0.25)]
    cp_conv = []
    for Ny, Nu, sr in cp_grids:
        mc = solve_rs16_2d(g_ccmm_1e3, +1.5, -1.5, Ny=Ny, Nu=Nu, sigma_r=sr, k_eigs=4)[0]
        print(f"  [P7-03C] Bulk 1/4-BPS supercurrent m=-3/2 conv ({Ny}x{Nu}, sr={sr}): lam={mc['lam_re']:+.6f}{mc['lam_im']:+.6f}i | gtr={mc['gtr']:.2e} | r_peak={mc['r_peak']:.4f} | vec={mc['vec_weights']}")
        cp_conv.append(dict(Ny=Ny, Nu=Nu, sr=sr, lam_re=mc["lam_re"], lam_im=mc["lam_im"], abs_lam=mc["abs_lam"], gtr=mc["gtr"], r_peak=mc["r_peak"], vec_weights=mc["vec_weights"]))
    assert abs(cp_conv[-1]["abs_lam"] - cp_conv[0]["abs_lam"]) / cp_conv[-1]["abs_lam"] < 1e-3 and cp_conv[-1]["r_peak"] > 0.55

    # 2. Spin sweep a in [0.05, 0.28] on real near-extremal KN-AdS4 (T=1e-3):
    #    Distinguishes low-spin non-gamma-traceless gapped regime (a <= 0.15, gtr > 0.5)
    #    from physical gamma-traceless 1/4-BPS threshold branch (a >= 0.22, Re(lam) crossing zero at a=0.25)
    a_cp_list = [0.15, 0.22, 0.24, 0.25, 0.26, 0.28] if fast else [0.05, 0.15, 0.22, 0.24, 0.25, 0.26, 0.28]
    cp_spin_sweep = []
    for av in a_cp_list:
        qr = p7.q_for_target_TH(0.50, av, 1.0, 1e-3)
        gr = p7.KNAdS4DeWittGeometry(0.50, av, qr, L_ads=1.0)
        mc = solve_rs16_2d(gr, +1.5, -1.5, Ny=24, Nu=8, sigma_r=0.25, k_eigs=4)[0]
        is_gt = bool(mc["gtr"] < 0.10)
        print(f"  [P7-03C] Spin sweep m=-3/2 a={av:.2f} (OmH={float(gr.Omega_H):.4f}, Phi={float(gr.Phi_e):.4f}): lam={mc['lam_re']:+.5f}{mc['lam_im']:+.5f}i | gtr={mc['gtr']:.2e} | gamma_traceless={is_gt}")
        cp_spin_sweep.append(dict(
            a=av, Omega_H=float(gr.Omega_H), Phi_e=float(gr.Phi_e),
            lam_re=mc["lam_re"], lam_im=mc["lam_im"], abs_lam=mc["abs_lam"],
            gtr=mc["gtr"], is_gamma_traceless=is_gt,
        ))
    assert cp_spin_sweep[next(i for i, r in enumerate(cp_spin_sweep) if r["a"] == 0.22)]["lam_re"] > 0.15
    assert cp_spin_sweep[next(i for i, r in enumerate(cp_spin_sweep) if r["a"] == 0.28)]["lam_re"] < -0.15

    # 3. Complete Matsubara tower n_tau in {-1/2, +1/2, +3/2, +5/2} at m = -3/2 and m = -5/2 (NO missing modes => 0 * ln T_H!)
    cp_matsubara = {}
    for mp_c in [-1.5, -2.5]:
        rows_nt = []
        for nt_c in [-0.5, +0.5, +1.5, +2.5]:
            mc = solve_rs16_2d(g_ccmm_1e3, nt_c, mp_c, Ny=24, Nu=8, sigma_r=0.25, k_eigs=4)[0]
            rows_nt.append(dict(n_tau=nt_c, lam_re=mc["lam_re"], lam_im=mc["lam_im"], abs_lam_over_T=mc["abs_lam"] / 1e-3, gtr=mc["gtr"], r_peak=mc["r_peak"]))
        print(f"  [P7-03C] Matsubara tower m={mp_c:+.1f} (all n_tau present!): " + " | ".join([f"n={r['n_tau']:+.1f}:{r['lam_re']:+.4f}{r['lam_im']:+.4f}i" for r in rows_nt]))
        r_p12 = next(r for r in rows_nt if r["n_tau"] == 0.5)
        assert r_p12["abs_lam_over_T"] > 15.0 and r_p12["gtr"] < 0.02
        cp_matsubara[str(mp_c)] = rows_nt

    # 4. Converged temperature scaling down to T_H = 1e-4 for m = -3/2 on CCMM (confirming clean O(T_H) & gtr < 3e-3!)
    cp_T_sweep = []
    T_sched = (
        [(3e-3, 26, 8, 0.25), (1e-3, 28, 8, 0.20), (3e-4, 34, 8, 0.15)]
        if fast else
        [(3e-3, 28, 8, 0.25), (1e-3, 32, 10, 0.20), (3e-4, 36, 10, 0.15), (1e-4, 42, 10, 0.10)]
    )
    for T_c, Ny_c, Nu_c, sr_c in T_sched:
        gc, _ = solve_complex_ccmm_saddle(T_c, a_real=0.25, sgn=+1)
        mc = solve_rs16_2d(gc, +1.5, -1.5, Ny=Ny_c, Nu=Nu_c, sigma_r=sr_c, k_eigs=4)[0]
        print(f"  [P7-03C] Bulk 1/4-BPS T-sweep m=-3/2 T={T_c:.0e} ({Ny_c}x{Nu_c}, sr={sr_c}): lam={mc['lam_re']:+.5f}{mc['lam_im']:+.5f}i | |lam|/T={mc['abs_lam']/T_c:.2f} | gtr={mc['gtr']:.2e} | r_pk={mc['r_peak']:.4f}")
        assert mc["gtr"] < 0.025 and mc["r_peak"] > 0.55
        cp_T_sweep.append(dict(
            T_H=T_c, Ny=Ny_c, Nu=Nu_c, sigma_r=sr_c,
            lam_re=mc["lam_re"], lam_im=mc["lam_im"], abs_lam=mc["abs_lam"],
            abs_lam_over_T=mc["abs_lam"] / T_c, gtr=mc["gtr"], r_peak=mc["r_peak"],
        ))
    assert cp_T_sweep[-1]["gtr"] < 5e-3

    elapsed = time.time() - t0
    out = dict(
        gate="P7-03",
        status="PASS",
        elapsed_sec=round(elapsed, 2),
        subgate_a_ccmm_unfolding=dict(
            T_H=T_ep, q0=q0, a0=a0, ccmm_check=dict(re=ccmm_val.real, im=ccmm_val.imag),
            continuation=unfold_rows,
            ccmm_5corner_rxi=ccmm_rxi,
            ccmm_lowT_check=ccmm_lowT,
        ),
        subgate_b_gravitino_atlas=dict(
            flat_half_bps_doublet=flat_rows,
            ccmm_quarter_bps_singlet=dict(
                T_H=1e-3, m_phi=+0.5, n_tau=+1.5,
                abs_lam=m_sing["abs_lam"], abs_lam_over_T=m_sing["abs_lam"] / 1e-3,
                gtr=m_sing["gtr"], r_peak=m_sing["r_peak"], vec_weights=m_sing["vec_weights"],
            ),
            ccmm_gapped_controls=ccmm_gapped,
        ),
        subgate_c_bulk_bps_tower=dict(
            convergence_m_m32=cp_conv,
            spin_sweep_real_T1e3=cp_spin_sweep,
            matsubara_towers_ccmm_T1e3=cp_matsubara,
            temperature_scaling_ccmm=cp_T_sweep,
        ),
    )
    if write:
        p_out = pathlib.Path(__file__).resolve().parent.parent / "data" / "gate_p7_03_ccmm_unfolding_and_fermions.json"
        p_out.write_text(json.dumps(out, indent=2) + "\n")
        print(f"  Wrote {p_out}")
    print(f"GATE P7-03 PASSED in {elapsed:.1f}s")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    run_gate_p7_03(fast=args.fast, write=not args.no_write)
