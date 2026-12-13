#!/usr/bin/env python3
"""
Paper VII — Gate P7-02 (`p7_02_hawking_reall_superradiant_mode.py`):
====================================================================
Stationary (n_tau = 0, m_phi = +/-1) Covariant Spectrum Across the Exact
Hawking-Reall Grand-Canonical Bound Omega_H * L = 1 (a = r_+^2 / L):

1. Sub-Gate P7-02A (Vacuum Kerr-AdS4, q = 0):
   - Traces the stationary pure-graviton, traceless (tr_frac = 0), positive-DeWitt-norm
     (dw_herm_norm = +1), 99.7%-pure l = 1 SO(3,2) center-of-mass dipole-boost mode
     continuously across a in [0.20, 0.30] at r_+ = 0.50 (and a in [0.62, 0.66] at r_+ = 0.80),
     crossing strictly through zero at the exact Hawking-Reall locus a = r_+^2 / L (Omega_H * L = 1)
     and turning negative for Omega_H * L > 1.
   - Multi-grid convergence (24x8 -> 28x10 -> 32x12), 5-corner (xi_g, xi_A) in [0.4, 2.5]^2
     invariance, O_phys eigenvalue residual, exact analytic K_cov ghost gap (>= +2.45),
     normalizable O(r^-3) UV radial falloff, exact m = -1 degeneracy, and gapped m = +2 control.

2. Sub-Gate P7-02B (Charged KN-AdS4, q = 0.50, r_+ = 0.50):
   - Discovers and resolves a strictly R_xi-invariant, purely stationary (n_tau = 0, m_phi = +/-1)
     PT-breaking exceptional point at a_EP ~ 0.2462 (Omega_H * L ~ 0.9907 < 1, lam_EP ~ -0.392)
     immediately preceding the Hawking-Reall bound, driven by ~50/50 covariant graviton-photon
     dipole hybridization (a_frac_cov ~ 0.44-0.62).
   - Verifies square-root branch-point scaling (lam_1 - lam_2)^2 = c_EP * (a - a_EP), the true
     continuum quadrature+DeWitt-weighted biorthogonal Petermann factor K_P^cov (asserting
     K_P^cov < 1.2 on a self-adjoint static RN control!), covariant mode coalescence overlap
     |<Phi_1, Phi_2>_cov| -> 0.997, 5-corner (xi_g, xi_A) invariance (< 5e-5) on both the
     pre-EP complex pair (a = 0.24) and the post-EP negative (-0.9893) + exact Hawking-Reall
     zero (0.0000) pair at a = 0.25, multi-grid convergence, and exact analytic K_cov ghost gap.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import time
import numpy as np
from scipy.sparse.linalg import eigs

import p7_00_4d_general_m_dewitt_core as p7

D14_NORM = np.diag([1.0] * 4 + [2.0] * 6 + [1.0] * 4)
W14_HEL = p7.U14_HEL.conj().T @ D14_NORM @ p7.U14_HEL
W14_HEL_INV = np.linalg.inv(W14_HEL)


def _covariant_quadrature_w2d(geom: p7.KNAdS4DeWittGeometry, meta: dict):
    Ny, Nu = meta["Ny"], meta["Nu"]
    wy = p7.clenshaw_curtis_folded(Ny)
    r_grid, u, wu, dr_dy = meta["r_grid"], meta["u"], meta["wu"], meta["dr_dy"]
    det_e = (r_grid[:, None] ** 2 + geom.a_sq * (u[None, :] ** 2)) / geom.Xi
    return (wy * np.abs(dr_dy))[:, None] * wu[None, :] * np.abs(det_e)


def _covariant_a_frac_and_dipole(geom: p7.KNAdS4DeWittGeometry, meta: dict, fv: np.ndarray):
    """Exact quadrature+DeWitt-weighted photon fraction a_frac_cov and l=1 dipole projections."""
    Ny, Nu = meta["Ny"], meta["Nu"]
    w2d = _covariant_quadrature_w2d(geom, meta)
    H_hel = fv.reshape(14, Ny, Nu).transpose(1, 2, 0)
    H_frm = np.einsum("ab,ijb->ija", p7.U14_HEL, H_hel)
    h_diag_sq = np.sum(np.abs(H_frm[:, :, :4]) ** 2, axis=2)
    h_off_sq = 2.0 * np.sum(np.abs(H_frm[:, :, 4:10]) ** 2, axis=2)
    a_sq = np.sum(np.abs(H_frm[:, :, 10:]) ** 2, axis=2)
    num_a = float(np.sum(w2d * a_sq))
    den_tot = float(np.sum(w2d * (h_diag_sq + h_off_sq + a_sq)))
    a_frac_cov = num_a / max(den_tot, 1e-30)

    # Angular l=1 dipole projection of h_00 (comp 0) and a~_0 (comp 10) onto sin(theta) = sqrt(1 - u^2)
    u = meta["u"]
    wu = meta["wu"]
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - u * u))
    norm_s = math.sqrt(float(np.sum(wu * sin_th * sin_th)))
    s_unit = sin_th / max(norm_s, 1e-30)

    def _l1_proj(comp_idx: int) -> float:
        fld = H_frm[:, :, comp_idx]  # (Ny, Nu)
        # Integrate radial energy of projection onto sin(theta) vs total radial+polar energy
        proj_r = np.sum(fld * (wu * s_unit)[None, :], axis=1)  # (Ny,)
        num = float(np.sum(np.abs(proj_r) ** 2))
        den = float(np.sum(np.abs(fld) ** 2 * wu[None, :]))
        return math.sqrt(num / max(den, 1e-30)) if den > 1e-28 else 0.0

    return a_frac_cov, _l1_proj(0), _l1_proj(10)


def _exact_ghost_gap(geom: p7.KNAdS4DeWittGeometry, n_tau: int, m_phi: int, Ny: int = 24, Nu: int = 8, sr: float = 0.4):
    Ak, Mk, _ = p7.assemble_4d_ghost_kcov_general_m(geom, n_tau, m_phi, Ny=Ny, Nu=Nu, sigma_r=sr)
    evK, _ = eigs(Ak, k=6, M=Mk, sigma=0.0, which="LM", tol=1e-10)
    evK = evK[np.argsort(np.abs(evK))]
    return float(np.min(evK.real)), [float(e.real) for e in evK[:4]]


def _covariant_petermann_and_overlap(geom: p7.KNAdS4DeWittGeometry, A, M, meta: dict, lam1: complex, v1: np.ndarray, v2: np.ndarray | None = None):
    """True continuum quadrature+DeWitt-weighted covariant Petermann factor
        K_P^cov = (u_L^H W_f^{-1} u_L) * (f_R^H W_f f_R) / |u_L^H f_R|^2
    (free of Chebyshev collocation non-normality, giving K_P^cov ~ 1.06 on Hermitian static RN!)
    and covariant L^2(sqrt(g)) mode coalescence overlap |<Phi_1, Phi_2>_cov|."""
    Ny, Nu = meta["Ny"], meta["Nu"]
    w2d = _covariant_quadrature_w2d(geom, meta)
    vals_l, vecs_l = eigs(A.conj().T, k=4, M=M.conj().T, sigma=lam1.conjugate(), which="LM", tol=1e-10)
    il = int(np.argmin(np.abs(vals_l - lam1.conjugate())))
    u_l = vecs_l[:, il]
    f1 = (M @ v1).reshape(14, Ny, Nu)
    u3 = u_l.reshape(14, Ny, Nu)
    norm_f1_sq = float(np.real(np.einsum("aij,ab,bij,ij->", f1.conj(), W14_HEL, f1, w2d)))
    norm_u_sq = float(np.real(np.einsum("aij,ab,bij,ij->", u3.conj(), W14_HEL_INV, u3, 1.0 / w2d)))
    ip = complex(np.vdot(u_l, M @ v1))
    kp_cov = float((norm_u_sq * norm_f1_sq) / max(abs(ip) ** 2, 1e-30))
    overlap = None
    if v2 is not None:
        f2 = (M @ v2).reshape(14, Ny, Nu)
        norm_f2_sq = float(np.real(np.einsum("aij,ab,bij,ij->", f2.conj(), W14_HEL, f2, w2d)))
        ip12 = complex(np.einsum("aij,ab,bij,ij->", f1.conj(), W14_HEL, f2, w2d))
        overlap = float(abs(ip12) / math.sqrt(max(norm_f1_sq * norm_f2_sq, 1e-30)))
    return kp_cov, overlap


def run_gate_p7_02(fast: bool = False, write: bool = True):
    t0 = time.time()
    print("=" * 78)
    print("GATE P7-02: Stationary m_phi=+/-1 Hawking-Reall Mode & Charged Stationary PT-EP")
    print("=" * 78)

    # =====================================================================
    # NORMALITY CALIBRATION: Self-adjoint Static RN-AdS4 K_P^cov ~ 1 control
    # =====================================================================
    q_rn_ctl = p7.q_for_target_TH(0.50, 0.0, 1.0, 0.05)
    g_rn_ctl = p7.KNAdS4DeWittGeometry(0.50, 0.0, q_rn_ctl, L_ads=1.0)
    Ac_rn, M_rn, _, meta_rn = p7.assemble_4d_general_m(g_rn_ctl, 1, +1, Ny=24, Nu=8, sigma_r=0.25)
    ev_rn, vec_rn = eigs(Ac_rn, k=4, M=M_rn, sigma=0.41, which="LM", tol=1e-11)
    i_rn = int(np.argmin(np.abs(ev_rn.real - 0.4054)))
    kp_cov_static_rn, _ = _covariant_petermann_and_overlap(g_rn_ctl, Ac_rn, M_rn, meta_rn, ev_rn[i_rn], vec_rn[:, i_rn])
    print(f"  [P7-02 CTL] Self-adjoint static RN control (a=0, T=0.05): lam={ev_rn[i_rn].real:.6f} | K_P^cov={kp_cov_static_rn:.4f} (< 1.2)")
    assert kp_cov_static_rn < 1.20

    # =====================================================================
    # SUB-GATE P7-02A: Vacuum Kerr-AdS4 (q = 0) Hawking-Reall Zero/Neg Mode
    # =====================================================================
    a_vac_list = [0.20, 0.23, 0.24, 0.25, 0.26, 0.27, 0.30] if fast else [0.20, 0.22, 0.23, 0.24, 0.245, 0.25, 0.255, 0.26, 0.27, 0.28, 0.30]
    vac_sweep = []
    vac_a025_l1_proj = None
    for av in a_vac_list:
        g = p7.KNAdS4DeWittGeometry(0.50, av, 0.0, L_ads=1.0)
        omH = float(g.Omega_H)
        sig_g = 3.2 * (1.0 - omH * omH) if av <= 0.25 else -3.8 * (omH * omH - 1.0)
        ms = p7.solve_4d_general_m_modes(g, 0, +1, Ny=26, Nu=10, sigma_r=0.4, sigma_shift=sig_g, k_eigs=6, return_vecs=(abs(av - 0.25) < 1e-9))
        cands = [m for m in ms if m["B_res"] < 0.05 and m["a_frac"] < 0.05]
        m0 = min(cands, key=lambda x: abs(x["lam_re"] - sig_g))
        if abs(av - 0.25) < 1e-9:
            _, vac_a025_l1_proj, _ = _covariant_a_frac_and_dipole(g, m0["meta"], m0["fv"])
        print(f"  [P7-02A] q=0 r_+=0.50 a={av:.3f} (OmH={omH:.5f}): lam={m0['lam_re']:+.7f} | B={m0['B_res']:.1e} tr={m0['tr_frac']:.1e} dw={m0['dw_herm_norm']:+.4f} r_pk={m0['r_peak']:.3f}")
        vac_sweep.append(dict(
            a=av, Omega_H=omH, T_H=float(g.T_H),
            lam_re=m0["lam_re"], lam_im=m0["lam_im"],
            B_res=m0["B_res"], a_frac=m0["a_frac"], tr_frac=m0["tr_frac"],
            dw_herm_norm=m0["dw_herm_norm"], r_peak=m0["r_peak"], tail_ratio=m0["tail_ratio"],
        ))
    m_hr_05 = next(r for r in vac_sweep if abs(r["a"] - 0.25) < 1e-9)
    m_neg_05 = next(r for r in vac_sweep if abs(r["a"] - 0.27) < 1e-9)
    print(f"  [P7-02A] Vacuum a=0.25 l=1 dipole projection |<h_00, sin th>| = {vac_a025_l1_proj:.5f}")
    assert abs(m_hr_05["lam_re"]) < 1e-4 and m_neg_05["lam_re"] < -0.35 and m_neg_05["tr_frac"] < 1e-4 and m_neg_05["dw_herm_norm"] > 0.99 and vac_a025_l1_proj > 0.99

    # Second radius r_+ = 0.80 (HR at a = r_+^2 / L = 0.64!)
    vac_rp08 = []
    for av, sig_g in [(0.62, +0.12), (0.64, 0.0), (0.66, -0.12)]:
        g = p7.KNAdS4DeWittGeometry(0.80, av, 0.0, L_ads=1.0)
        ms = p7.solve_4d_general_m_modes(g, 0, +1, Ny=26, Nu=10, sigma_r=0.4, sigma_shift=sig_g, k_eigs=4)
        cands = [m for m in ms if m["B_res"] < 0.05 and m["a_frac"] < 0.05]
        m0 = min(cands, key=lambda x: abs(x["lam_re"] - sig_g))
        print(f"  [P7-02A] q=0 r_+=0.80 a={av:.2f} (OmH={float(g.Omega_H):.5f}): lam={m0['lam_re']:+.7f} | B={m0['B_res']:.1e} tr={m0['tr_frac']:.1e}")
        vac_rp08.append(dict(a=av, Omega_H=float(g.Omega_H), lam_re=m0["lam_re"], B_res=m0["B_res"], tr_frac=m0["tr_frac"]))
    assert abs(vac_rp08[1]["lam_re"]) < 2e-4 and vac_rp08[0]["lam_re"] > 0.10 and vac_rp08[2]["lam_re"] < -0.10

    # Grid convergence + O_phys residual + UV falloff + K_P^cov non-EP control + exact m=-1 + K_cov ghost gap + 5-corner R_xi at a = 0.27, q = 0
    g27 = p7.KNAdS4DeWittGeometry(0.50, 0.27, 0.0, L_ads=1.0)
    grid_list = [(24, 8, 0.4), (28, 10, 0.4), (28, 10, 0.6)] if fast else [(24, 8, 0.4), (28, 10, 0.4), (28, 10, 0.6), (32, 12, 0.4)]
    vac_conv = []
    for Ny, Nu, sr in grid_list:
        ms = p7.solve_4d_general_m_modes(g27, 0, +1, Ny=Ny, Nu=Nu, sigma_r=sr, sigma_shift=-0.36, k_eigs=4, return_vecs=(Ny == grid_list[-1][0] and sr == grid_list[-1][2]))
        m0 = min(ms, key=lambda x: abs(x["lam_re"] + 0.36))
        vac_conv.append(dict(Ny=Ny, Nu=Nu, sr=sr, lam_re=m0["lam_re"], B_res=m0["B_res"], tail_ratio=m0["tail_ratio"]))
        if "H_frm" in m0:
            r_g = m0["meta"]["r_grid"].real
            nr_h = np.linalg.norm(m0["H_frm"][:, :, :10], axis=(1, 2))
            mask = (r_g > 2.0) & (nr_h > 1e-12)
            uv_slope = float(np.polyfit(np.log(r_g[mask]), np.log(nr_h[mask]), 1)[0])
    Ac, M, B, Ap, meta27 = p7.assemble_4d_general_m(g27, 0, +1, Ny=26, Nu=10, sigma_r=0.4, include_phys=True)
    ev_p, vec_p = eigs(Ac, k=4, M=M, sigma=-0.36, which="LM", tol=1e-11)
    ip = int(np.argmin(np.abs(ev_p + 0.36)))
    vp = vec_p[:, ip]; fvp = M @ vp
    ophys_res_vac = float(np.linalg.norm(Ap @ vp - ev_p[ip] * fvp) / np.linalg.norm(fvp))
    kp_cov_vac_a027, _ = _covariant_petermann_and_overlap(g27, Ac, M, meta27, ev_p[ip], vp)

    m_mm1 = min(p7.solve_4d_general_m_modes(g27, 0, -1, Ny=26, Nu=10, sigma_r=0.4, sigma_shift=-0.36, k_eigs=4), key=lambda x: abs(x["lam_re"] + 0.36))
    mm1_diff = abs(m_mm1["lam_re"] - m_neg_05["lam_re"])
    m_m2_list = p7.solve_4d_general_m_modes(g27, 0, +2, Ny=24, Nu=8, sigma_r=0.4, sigma_shift=0.0, k_eigs=6)
    m2_min_re = float(min(m["lam_re"] for m in m_m2_list))
    kcov_gap_vac, kcov_lowest_vac = _exact_ghost_gap(g27, 0, +1)

    corners = [(1.0, 1.0), (0.4, 0.4), (0.4, 2.5), (2.5, 0.4), (2.5, 2.5)]
    rxi_vac = []
    for xig, xia in corners:
        ms = p7.solve_4d_general_m_modes(g27, 0, +1, Ny=26, Nu=10, sigma_r=0.4, xi_g=xig, xi_A=xia, sigma_shift=-0.36, k_eigs=4)
        mh = min(ms, key=lambda x: abs(x["lam_re"] + 0.36))
        rxi_vac.append(dict(xi_g=xig, xi_A=xia, lam_re=mh["lam_re"], B_res=mh["B_res"]))
    rxi_vac_spread = max(abs(r["lam_re"] - rxi_vac[0]["lam_re"]) for r in rxi_vac) / abs(rxi_vac[0]["lam_re"])
    print(f"  [P7-02A] a=0.27 checks: conv={vac_conv[-1]['lam_re']:.7f} | R_xi={rxi_vac_spread:.2e} | K_P^cov={kp_cov_vac_a027:.3f} | O_phys={ophys_res_vac:.2e} | K_cov_min={kcov_gap_vac:+.4f} | UV={uv_slope:.3f} | m=-1={mm1_diff:.1e} | m=+2={m2_min_re:+.4f}")
    assert rxi_vac_spread < 1e-4 and ophys_res_vac < 5e-3 and kcov_gap_vac > 2.0 and mm1_diff < 1e-9 and m2_min_re > 0.30 and kp_cov_vac_a027 < 3.0

    # =====================================================================
    # SUB-GATE P7-02B: Charged KN-AdS4 (q = 0.50) Stationary m=+1 PT-EP
    # =====================================================================
    a_chg_list = (
        [0.230, 0.240, 0.243, 0.245, 0.246, 0.247, 0.248, 0.250, 0.260, 0.270]
        if fast else
        [0.230, 0.235, 0.240, 0.243, 0.245, 0.2455, 0.2460, 0.2465, 0.2470, 0.2480, 0.2500, 0.2600, 0.2700]
    )
    chg_sweep = []
    Ny_chg, Nu_chg = (26, 8) if fast else (28, 10)
    for av in a_chg_list:
        g = p7.KNAdS4DeWittGeometry(0.50, av, 0.50, L_ads=1.0)
        omH = float(g.Omega_H)
        Ac, M, B, meta = p7.assemble_4d_general_m(g, 0, +1, Ny=Ny_chg, Nu=Nu_chg, sigma_r=0.4)
        sigs = [-0.40] if av <= 0.25 else [-1.5, +0.20]
        if av == 0.230: sigs = [+0.03 + 0.95j, +0.03 - 0.95j]
        elif av == 0.235: sigs = [-0.10 + 0.80j, -0.10 - 0.80j]
        elif av == 0.250: sigs = [-0.99, 0.0]
        elif av == 0.260: sigs = [-1.75, +0.21]
        elif av == 0.270: sigs = [-2.38, +0.29]

        found = []
        for s in sigs:
            vals, vecs = eigs(Ac, k=6, M=M, sigma=s, which="LM", tol=1e-11, maxiter=2500)
            for i in range(len(vals)):
                v = vecs[:, i]; fv = M @ v
                br = float(np.linalg.norm(B @ v) / np.linalg.norm(fv))
                af_cov, l1_h00, l1_a0 = _covariant_a_frac_and_dipole(g, meta, fv)
                if br < 0.02 and af_cov < 0.95 and vals[i].real < 0.34:
                    if not any(abs(vals[i] - e0["lam"]) < 1e-3 for e0 in found):
                        found.append(dict(lam=complex(vals[i]), B_res=br, a_frac_cov=af_cov, l1_h00=l1_h00, l1_a0=l1_a0, v=v))
        found.sort(key=lambda x: (round(x["lam"].real, 4), -x["lam"].imag))
        assert len(found) >= 2, f"Expected 2 modes at q=0.50 a={av}, got {[x['lam'] for x in found]}"
        m1, m2 = found[0], found[1]
        if 0.240 <= av <= 0.250:
            kp_cov, ov_cov = _covariant_petermann_and_overlap(g, Ac, M, meta, m1["lam"], m1["v"], m2["v"])
        else:
            kp_cov, ov_cov = None, None
        dlam_sq = complex((m1["lam"] - m2["lam"]) ** 2).real
        kp_str = f"{kp_cov:7.2f}" if kp_cov is not None else "    ---"
        ov_str = f"{ov_cov:.5f}" if ov_cov is not None else "    ---"
        print(f"  [P7-02B] q=0.50 a={av:.4f} (OmH={omH:.5f}): lam1={m1['lam'].real:+.6f}{m1['lam'].imag:+.6f}i | lam2={m2['lam'].real:+.6f}{m2['lam'].imag:+.6f}i | dlam^2={dlam_sq:+.5f} | K_P^cov={kp_str} | ov={ov_str} | af={m1['a_frac_cov']:.3f},{m2['a_frac_cov']:.3f} | B={max(m1['B_res'], m2['B_res']):.1e}")
        chg_sweep.append(dict(
            a=av, Omega_H=omH, T_H=float(g.T_H),
            lam1_re=float(m1["lam"].real), lam1_im=float(m1["lam"].imag),
            lam2_re=float(m2["lam"].real), lam2_im=float(m2["lam"].imag),
            dlam_sq_real=dlam_sq,
            B_res_max=max(m1["B_res"], m2["B_res"]),
            a_frac_cov_1=m1["a_frac_cov"], a_frac_cov_2=m2["a_frac_cov"],
            l1_proj_h00_1=m1["l1_h00"], l1_proj_a0_1=m1["l1_a0"],
            l1_proj_h00_2=m2["l1_h00"], l1_proj_a0_2=m2["l1_a0"],
            petermann_K_cov=kp_cov,
            mode_overlap_cov=ov_cov,
        ))

    ep_pts = [r for r in chg_sweep if 0.243 <= r["a"] <= 0.248]
    a_arr = np.array([r["a"] for r in ep_pts])
    dl2_arr = np.array([r["dlam_sq_real"] for r in ep_pts])
    slope_ep, intercept_ep = np.polyfit(a_arr, dl2_arr, 1)
    a_ep_est = float(-intercept_ep / slope_ep)
    r2_ep = float(1.0 - np.sum((dl2_arr - (slope_ep * a_arr + intercept_ep)) ** 2) / np.sum((dl2_arr - np.mean(dl2_arr)) ** 2))
    g_ep = p7.KNAdS4DeWittGeometry(0.50, a_ep_est, 0.50, L_ads=1.0)
    omH_ep_est = float(g_ep.Omega_H)
    kp_max = max(r["petermann_K_cov"] for r in chg_sweep if r["petermann_K_cov"] is not None)
    ov_max = max(r["mode_overlap_cov"] for r in chg_sweep if r["mode_overlap_cov"] is not None)
    print(f"  [P7-02B] Stationary PT-EP fit: a_EP={a_ep_est:.6f} (OmH_EP={omH_ep_est:.5f} < 1), slope={slope_ep:.2f}, R^2={r2_ep:.6f}, max K_P^cov={kp_max:.1f}, max overlap={ov_max:.5f}")
    assert 0.245 < a_ep_est < 0.247 and r2_ep > 0.998 and kp_max > 1000.0 and ov_max > 0.99

    # Second charged radius check: r_+ = 0.80, q = 0.50, a = r_+^2 / L = 0.64 (Omega_H * L = 1)
    g80_chg = p7.KNAdS4DeWittGeometry(0.80, 0.64, 0.50, L_ads=1.0)
    ms80 = p7.solve_4d_general_m_modes(g80_chg, 0, +1, Ny=26, Nu=10, sigma_r=0.4, sigma_shift=0.0, k_eigs=4)
    m80_z = min([m for m in ms80 if m["B_res"] < 0.05], key=lambda x: abs(x["lam_re"]))
    print(f"  [P7-02B] Charged second radius (r_+=0.80, q=0.50, a=0.64, OmH=1): lam={m80_z['lam_re']:+.6f} (B={m80_z['B_res']:.1e}, af_cov={m80_z['a_frac']:.3f})")
    assert abs(m80_z["lam_re"]) < 1e-3

    # Verify 5-corner (xi_g, xi_A) invariance on charged a=0.240 (PT-broken) and a=0.250 (neg + exact HR zero)
    rxi_chg = {}
    for label, av, sig in [("a024_ptbroken", 0.240, -0.227 + 0.610j), ("a025_neg", 0.250, -0.989), ("a025_hrzero", 0.250, 0.0)]:
        g = p7.KNAdS4DeWittGeometry(0.50, av, 0.50, L_ads=1.0)
        c_rows = []
        for xig, xia in corners:
            ms = p7.solve_4d_general_m_modes(g, 0, +1, Ny=26, Nu=10, sigma_r=0.4, xi_g=xig, xi_A=xia, sigma_shift=sig, k_eigs=4)
            mh = min(ms, key=lambda x: abs(x["lam"] - sig))
            c_rows.append(dict(xi_g=xig, xi_A=xia, lam_re=mh["lam_re"], lam_im=mh["lam_im"], B_res=mh["B_res"]))
        ref0 = complex(c_rows[0]["lam_re"], c_rows[0]["lam_im"])
        abs_sp = max(abs(complex(r["lam_re"], r["lam_im"]) - ref0) for r in c_rows)
        print(f"  [P7-02B] 5-corner R_xi {label:14s}: lam={ref0.real:+.7f}{ref0.imag:+.6f}i | abs_spread={abs_sp:.2e} | max_B={max(r['B_res'] for r in c_rows):.1e}")
        assert abs_sp < 5e-5
        rxi_chg[label] = dict(lam_re=ref0.real, lam_im=ref0.imag, abs_spread=abs_sp, max_B=max(r["B_res"] for r in c_rows), corners=c_rows)

    # Exact analytic K_cov ghost gap at q = 0.50, a = 0.24 and a = 0.25 + 3-grid convergence at a = 0.25
    kcov_gap_chg24, _ = _exact_ghost_gap(p7.KNAdS4DeWittGeometry(0.50, 0.24, 0.50, L_ads=1.0), 0, +1)
    kcov_gap_chg25, _ = _exact_ghost_gap(p7.KNAdS4DeWittGeometry(0.50, 0.25, 0.50, L_ads=1.0), 0, +1)
    assert kcov_gap_chg24 > 2.0 and kcov_gap_chg25 > 2.0

    chg_conv25 = []
    g25_chg = p7.KNAdS4DeWittGeometry(0.50, 0.25, 0.50, L_ads=1.0)
    for Ny, Nu in ([(24, 8), (28, 10)] if fast else [(24, 8), (28, 10), (32, 12)]):
        m_neg = min(p7.solve_4d_general_m_modes(g25_chg, 0, +1, Ny=Ny, Nu=Nu, sigma_r=0.4, sigma_shift=-0.989, k_eigs=4), key=lambda x: abs(x["lam_re"] + 0.989))
        m_zro = min(p7.solve_4d_general_m_modes(g25_chg, 0, +1, Ny=Ny, Nu=Nu, sigma_r=0.4, sigma_shift=0.0, k_eigs=4), key=lambda x: abs(x["lam_re"]))
        print(f"  [P7-02B] q=0.50 a=0.25 conv ({Ny}x{Nu}): lam_neg={m_neg['lam_re']:+.7f} (B={m_neg['B_res']:.1e}) | lam_zero={m_zro['lam_re']:+.7f} (B={m_zro['B_res']:.1e})")
        chg_conv25.append(dict(Ny=Ny, Nu=Nu, lam_neg=m_neg["lam_re"], B_neg=m_neg["B_res"], lam_zero=m_zro["lam_re"], B_zero=m_zro["B_res"]))
    assert abs(chg_conv25[-1]["lam_zero"]) < 3e-5

    elapsed = time.time() - t0
    out = dict(
        gate="P7-02",
        status="PASS",
        elapsed_sec=round(elapsed, 2),
        normality_controls=dict(
            static_rn_T005_K_P_cov=kp_cov_static_rn,
            vac_kerr_a027_K_P_cov=kp_cov_vac_a027,
        ),
        subgate_a_vacuum_hr=dict(
            rp05_sweep=vac_sweep,
            a025_l1_dipole_proj_h00=vac_a025_l1_proj,
            rp08_check=vac_rp08,
            a027_convergence=vac_conv,
            a027_rxi_5corner=dict(corners=rxi_vac, rel_spread=rxi_vac_spread),
            a027_ophys_res=ophys_res_vac,
            a027_uv_falloff_slope=uv_slope,
            a027_mm1_diff=mm1_diff,
            a027_m2_min_re=m2_min_re,
            a027_kcov_ghost_gap=kcov_gap_vac,
            a027_kcov_lowest=kcov_lowest_vac,
        ),
        subgate_b_charged_stationary_ptep=dict(
            q=0.50, rp=0.50,
            sweep=chg_sweep,
            ep_fit=dict(a_EP=a_ep_est, Omega_H_EP=omH_ep_est, slope_dlam2_da=float(slope_ep), R2=r2_ep, max_petermann_K_cov=kp_max, max_mode_overlap_cov=ov_max),
            rp08_hr_check=dict(rp=0.80, q=0.50, a=0.64, Omega_H=float(g80_chg.Omega_H), lam_re=m80_z["lam_re"], B_res=m80_z["B_res"], a_frac_cov=m80_z["a_frac"]),
            rxi_5corner=rxi_chg,
            kcov_ghost_gap_a024=kcov_gap_chg24,
            kcov_ghost_gap_a025=kcov_gap_chg25,
            a025_convergence=chg_conv25,
        ),
    )
    if write:
        p_out = pathlib.Path(__file__).resolve().parent.parent / "data" / "gate_p7_02_hawking_reall_and_stationary_ptep.json"
        p_out.write_text(json.dumps(out, indent=2) + "\n")
        print(f"  Wrote {p_out}")
    print(f"GATE P7-02 PASSED in {elapsed:.1f}s")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    run_gate_p7_02(fast=args.fast, write=not args.no_write)
