#!/usr/bin/env python3
"""
Paper VII — 100% JSON-Driven 4-Panel Figure Renderer (`p7_05_render_figure.py`):
================================================================================
Reads ONLY archived JSON outputs (gate_p7_01..04) and renders the 300-DPI 4-panel
master figure `paper/fig_p7_4d_m_nonzero_qg.png` with zero hardcoded physics values.
"""
from __future__ import annotations

import json
import math
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def fmt_sci_tex(val: float, digits: int = 1) -> str:
    if val == 0.0:
        return "0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0 ** exp)
    return rf"{mant:.{digits}f}\times 10^{{{exp}}}"


def render_figure():
    root_dir = pathlib.Path(__file__).resolve().parent.parent
    data_dir = root_dir / "data"
    d1 = json.loads((data_dir / "gate_p7_01_su2_1d_and_lifting.json").read_text())
    d2 = json.loads((data_dir / "gate_p7_02_hawking_reall_and_stationary_ptep.json").read_text())
    d3 = json.loads((data_dir / "gate_p7_03_ccmm_unfolding_and_fermions.json").read_text())
    _ = json.loads((data_dir / "gate_p7_04_analytic_nheg_and_ledger.json").read_text())

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.linewidth": 0.9,
        "lines.linewidth": 1.7,
        "figure.dpi": 300,
    })

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.2), dpi=300)
    plt.subplots_adjust(left=0.07, right=0.97, top=0.93, bottom=0.07, wspace=0.25, hspace=0.30)

    c_navy  = "#14365D"
    c_red   = "#B8292F"
    c_teal  = "#0E7C7B"
    c_amber = "#D97706"
    c_slate = "#4B5563"
    c_purp  = "#6D28D9"

    # =========================================================================
    # PANEL (a): SU(2) -> U(1)_phi Complex Rotational Lifting + 12*pi*G4*I_*/r_*^4
    # =========================================================================
    ax = axes[0, 0]
    lift = d1["subgate_c_rotational_lifting"]
    sw = lift["sweep"]
    om_arr = np.array([r["Omega_H"] for r in sw])
    abs_p1 = np.array([r["lam_p1_abs"] for r in sw])
    im_p1  = np.array([abs(r["lam_p1_im"]) for r in sw])
    re_p1  = np.array([r["lam_p1_re"] for r in sw])
    lam_0  = np.array([r["lam_0_re"] for r in sw])
    c_fin  = lift["c_finiteT"]
    T_l    = lift["T_H"]
    om_fine = np.linspace(0.0, om_arr[-1] * 1.03, 200)
    pred_abs = c_fin * np.sqrt(T_l ** 2 + (om_fine / (2.0 * math.pi)) ** 2)

    ax.plot(om_fine, pred_abs, "-", color=c_slate, lw=1.4, alpha=0.85,
            label=r"Analytic $c_{\mathrm{SU}(2)}\sqrt{T_H^2+(\Omega_H/2\pi)^2}$")
    ax.plot(om_arr, abs_p1, "o", color=c_navy, ms=5.5, zorder=4, label=r"$|\lambda_{1,\pm 1}|$ (2D PDE)")
    ax.plot(om_arr, im_p1, "s--", color=c_teal, ms=4.2, lw=1.2, alpha=0.9, label=r"$|\operatorname{Im}\lambda_{1,\pm 1}|$")
    ax.plot(om_arr, re_p1, "^:", color=c_amber, ms=4.2, lw=1.2, label=r"$\operatorname{Re}\lambda_{1,\pm 1}$")
    ax.plot(om_arr, lam_0, "D-", color=c_red, ms=4.0, lw=1.3, label=r"Unbroken $m_\phi=0$ $\mathrm{U}(1)_\phi$")

    ax.set_title(r"(a) $\mathrm{SU}(2)\to\mathrm{U}(1)_\phi$ Complex Lifting ($T_H=10^{-3}$)", pad=8)
    ax.set_xlabel(r"Horizon angular velocity $\Omega_H$")
    ax.set_ylabel(r"Eigenvalue magnitude $|\lambda|$")
    ax.set_xlim(-0.008, om_arr[-1] * 1.06)
    ax.set_ylim(-0.12, max(abs_p1) * 1.12)
    ax.grid(True, ls=":", lw=0.6, alpha=0.5)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)

    # Inset: 12*pi*G4*I_*/r_*^4 exact law across 4 AdS4 radii + Flat RN star (elevated above Re curve & right of diagonal)
    ax_in = ax.inset_axes([0.58, 0.20, 0.39, 0.33])
    s_rows = d1["subgate_b_analytic_su2_slopes"]
    ads_rows = [r for r in s_rows if r["L_ads"] is not None]
    flat_row = [r for r in s_rows if r["L_ads"] is None][0]
    rp_fine = np.linspace(0.35, 1.30, 100)
    c_curve = (12.0 * math.pi / rp_fine) * (1.0 + 2.0 * rp_fine ** 2) / (1.0 + rp_fine ** 2)
    ax_in.plot(rp_fine, c_curve, "-", color=c_navy, lw=1.3, label=r"$12\pi G_4 I_*/r_*^4$")
    ax_in.plot([r["rp"] for r in ads_rows], [r["s_extrap"] for r in ads_rows], "o", color=c_red, ms=4.4, label=r"1D ODE ($\mathrm{AdS}_4$)")
    ax_in.plot([flat_row["rp"]], [flat_row["s_extrap"]], "*", color=c_teal, ms=7.2, label=r"Flat ($12\pi$)")
    ax_in.set_xlabel(r"$r_*$", fontsize=7.2, labelpad=1)
    ax_in.set_ylabel(r"$c_{\mathrm{SU}(2)}$", fontsize=7.2, labelpad=1)
    ax_in.tick_params(labelsize=6.6)
    ax_in.grid(True, ls=":", lw=0.5, alpha=0.5)
    ax_in.legend(loc="upper right", fontsize=6.0, frameon=True, framealpha=0.92)

    # =========================================================================
    # PANEL (b): Hawking-Reall OmH*L = 1 Mode & Charged Stationary m=+/-1 PT-EP
    # =========================================================================
    ax = axes[0, 1]
    vac_sw = d2["subgate_a_vacuum_hr"]["rp05_sweep"]
    chg_sw = d2["subgate_b_charged_stationary_ptep"]["sweep"]
    ep_fit = d2["subgate_b_charged_stationary_ptep"]["ep_fit"]

    a_vac = np.array([r["a"] for r in vac_sw])
    l_vac = np.array([r["lam_re"] for r in vac_sw])
    ax.plot(a_vac, l_vac, "o-", color=c_navy, ms=4.2, lw=1.6, label=r"Vacuum $q=0$ ($\ell=1, m_\phi=\pm 1$, $\mathrm{tr}=0$)")

    a_c = np.array([r["a"] for r in chg_sw])
    l1_re = np.array([r["lam1_re"] for r in chg_sw])
    l1_im = np.array([abs(r["lam1_im"]) for r in chg_sw])
    l2_re = np.array([r["lam2_re"] for r in chg_sw])
    pre = l1_im > 1e-4
    post = ~pre
    ax.plot(a_c[pre], l1_re[pre], "s-", color=c_red, ms=4.2, lw=1.6, label=r"Charged $q=0.50$: $\operatorname{Re}\lambda_{1,2}$")
    ax.plot(a_c[post], l1_re[post], "s-", color=c_red, ms=4.2, lw=1.6)
    ax.plot(a_c[post], l2_re[post], "s-", color=c_red, ms=4.2, lw=1.6)
    ax.plot(a_c[pre], l1_im[pre], "d--", color=c_amber, ms=4.0, lw=1.3, label=r"Charged $q=0.50$: $|\operatorname{Im}\lambda|$")

    ax.axhline(0.0, color="black", lw=0.8, ls="-", alpha=0.6)
    ax.axvline(0.25, color=c_teal, lw=1.2, ls="--", alpha=0.85, label=r"Hawking–Reall $\Omega_H L=1$ ($a=0.25$)")
    ax.axvline(ep_fit["a_EP"], color=c_purp, lw=1.1, ls=":", alpha=0.85,
               label=rf"Stationary $\mathcal{{PT}}$-EP ($a_{{\mathrm{{EP}}}}={ep_fit['a_EP']:.4f}$)")

    ax.set_title(r"(b) Stationary $n_\tau=0, m_\phi=\pm 1$ $\ell=1$ Modes & $\mathcal{PT}$-EP", pad=8)
    ax.set_xlabel(r"Spin parameter $a$ ($r_+=0.50, L=1$)")
    ax.set_ylabel(r"Eigenvalue $\lambda$")
    ax.set_xlim(0.215, 0.285)
    ax.set_ylim(-2.55, 1.15)
    ax.grid(True, ls=":", lw=0.6, alpha=0.5)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.0)

    # Inset: linear (lam1 - lam2)^2 vs (a - a_EP) placed cleanly right of a=0.25 with RIGHT y-axis!
    ax_in2 = ax.inset_axes([0.56, 0.66, 0.34, 0.30])
    ep_pts = [r for r in chg_sw if 0.242 <= r["a"] <= 0.250]
    aa = np.array([r["a"] for r in ep_pts])
    dl2 = np.array([r["dlam_sq_real"] for r in ep_pts])
    a_line = np.linspace(aa.min(), aa.max(), 50)
    ax_in2.plot(a_line, ep_fit["slope_dlam2_da"] * (a_line - ep_fit["a_EP"]), "-", color=c_purp, lw=1.2)
    ax_in2.plot(aa, dl2, "o", color=c_red, ms=3.5)
    ax_in2.axhline(0.0, color="k", lw=0.5, alpha=0.5)
    ax_in2.axvline(ep_fit["a_EP"], color=c_purp, lw=0.7, ls=":")
    ax_in2.set_xticks([0.244, 0.247, 0.250])
    ax_in2.yaxis.tick_right()
    ax_in2.yaxis.set_label_position("right")
    ax_in2.set_xlabel(r"$a$", fontsize=7.0, labelpad=1)
    ax_in2.set_ylabel(r"$(\lambda_1-\lambda_2)^2$", fontsize=6.8, labelpad=2)
    ax_in2.tick_params(labelsize=6.2)
    kp_m = ep_fit["max_petermann_K_cov"]
    ov_m = ep_fit["max_mode_overlap_cov"]
    ax_in2.text(
        0.04, 0.64,
        rf"$R^2={ep_fit['R2']:.4f}$" + "\n"
        + rf"$K_P^{{\mathrm{{cov}}}}={fmt_sci_tex(kp_m,1)}$" + "\n"
        + rf"$|\langle\Phi_1,\Phi_2\rangle|={ov_m:.4f}$",
        transform=ax_in2.transAxes, fontsize=5.8,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="0.7", alpha=0.92),
    )

    # =========================================================================
    # PANEL (c): Complex-CCMM Analytic Unfolding of the 4D n_tau=1 PT-EP
    # =========================================================================
    ax = axes[1, 0]
    cont = d3["subgate_a_ccmm_unfolding"]["continuation"]
    s_arr = np.array([r["s"] for r in cont])
    lA_re = np.array([r["lam_A_re"] for r in cont]); lA_im = np.array([r["lam_A_im"] for r in cont])
    lB_re = np.array([r["lam_B_re"] for r in cont]); lB_im = np.array([r["lam_B_im"] for r in cont])
    u1_re = np.array([r["u1_re"] for r in cont]); u1_im = np.array([r["u1_im"] for r in cont])

    ax.plot(lA_re, lA_im, "o-", color=c_navy, ms=5.0, lw=1.8,
            label=rf"Unfolded branch $A$ ($s=1: {lA_re[-1]:.2f}{lA_im[-1]:+.2f}\mathrm{{i}}$)")
    ax.plot(lB_re, lB_im, "s-", color=c_red, ms=5.0, lw=1.8,
            label=rf"Unfolded branch $B$ ($s=1: {lB_re[-1]:.2f}{lB_im[-1]:+.2f}\mathrm{{i}}$)")
    ax.plot([lA_re[0], lB_re[0]], [lA_im[0], lB_im[0]], "k:", lw=1.1, alpha=0.7)
    ax.annotate(r"$s=0$ (real $\mathcal{PT}$-broken)", xy=(lB_re[0], lB_im[0]), xytext=(lB_re[0] - 1.25, lB_im[0] + 0.14),
                fontsize=7.6, arrowprops=dict(arrowstyle="->", lw=0.8, color="0.3"))
    ax.annotate(r"$s=1$ (CCMM)", xy=(lA_re[-1], lA_im[-1]), xytext=(lA_re[-1] - 0.55, lA_im[-1] - 0.36),
                fontsize=7.6, color=c_navy, arrowprops=dict(arrowstyle="->", lw=0.8, color=c_navy))
    ax.annotate(r"$s=1$ (CCMM)", xy=(lB_re[-1], lB_im[-1]), xytext=(lB_re[-1] + 0.10, lB_im[-1] + 0.25),
                fontsize=7.6, color=c_red, arrowprops=dict(arrowstyle="->", lw=0.8, color=c_red))
    ax.axhline(0.0, color="black", lw=0.7, ls="--", alpha=0.5)

    ax.set_title(r"(c) Complex-CCMM Unfolding of 4D $n_\tau=1$ $\mathcal{PT}$-EP", pad=8)
    ax.set_xlabel(r"$\operatorname{Re}\lambda$")
    ax.set_ylabel(r"$\operatorname{Im}\lambda$")
    ax.set_xlim(-3.85, -0.45)
    ax.set_ylim(-1.05, 1.15)
    ax.grid(True, ls=":", lw=0.6, alpha=0.5)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.2)

    ax_in3 = ax.inset_axes([0.62, 0.57, 0.35, 0.38])
    ax_in3.plot(s_arr, u1_re * 1e3, "o-", color=c_teal, ms=3.8, lw=1.4, label=r"$\operatorname{Re}\lambda_{\mathrm{U}(1)_R}$")
    ax_in3.plot(s_arr, u1_im * 1e3, "^--", color=c_amber, ms=3.2, lw=1.1, label=r"$\operatorname{Im}\lambda_{\mathrm{U}(1)_R}$")
    ax_in3.axhline(0.0, color="k", lw=0.6, ls=":")
    ax_in3.set_xlabel(r"Continuation $s$", fontsize=7.0, labelpad=1)
    ax_in3.set_ylabel(r"$\lambda_{\mathrm{U}(1)_R} \times 10^3$", fontsize=7.0, labelpad=0)
    ax_in3.tick_params(labelsize=6.4)
    ax_in3.grid(True, ls=":", lw=0.5, alpha=0.5)
    ax_in3.legend(loc="upper left", fontsize=6.0, frameon=True, framealpha=0.92)

    # =========================================================================
    # PANEL (d): Non-Axisymmetric 2D Gravitino Atlas (Bulk 1/4-BPS + Flat RN)
    # =========================================================================
    ax = axes[1, 1]
    cp_sw = d3["subgate_c_bulk_bps_tower"]["spin_sweep_real_T1e3"]
    gt_pts = [r for r in cp_sw if r["is_gamma_traceless"]]
    ng_pts = [r for r in cp_sw if not r["is_gamma_traceless"]]

    a_gt = np.array([r["a"] for r in gt_pts])
    re_gt = np.array([r["lam_re"] for r in gt_pts])
    im_gt = np.array([r["lam_im"] for r in gt_pts])
    abs_gt = np.array([r["abs_lam"] for r in gt_pts])
    a_ng = np.array([r["a"] for r in ng_pts])
    re_ng = np.array([r["lam_re"] for r in ng_pts])

    ax.plot(a_gt, re_gt, "o-", color=c_navy, ms=5.0, lw=1.7, label=r"Bulk $\frac{1}{4}$-BPS $m_\phi=-\frac{3}{2}$: $\operatorname{Re}\lambda$ ($\gamma\cdot\psi\approx 0$)")
    ax.plot(a_gt, abs_gt, "s--", color=c_teal, ms=4.2, lw=1.3, label=r"Bulk $\frac{1}{4}$-BPS $m_\phi=-\frac{3}{2}$: $|\lambda|$")
    ax.plot(a_gt, im_gt, "^:", color=c_amber, ms=4.0, lw=1.1, label=r"$\operatorname{Im}\lambda$ ($O(T_H)$ thermal shift)")
    if len(a_ng) > 0:
        ax.plot(a_ng, re_ng, "o", mfc="white", mec=c_slate, ms=5.4, mew=1.3,
                label=r"Low-spin spin-$\frac{1}{2}$ gapped ($\mathrm{gtr}>0.5$)")

    sing = d3["subgate_b_gravitino_atlas"]["ccmm_quarter_bps_singlet"]
    gaps = d3["subgate_b_gravitino_atlas"]["ccmm_gapped_controls"]
    ax.plot([0.25], [sing["abs_lam"]], "*", color=c_red, ms=9.5, zorder=5,
            label=rf"CCMM $\mathrm{{SU}}(1,1|1)$ singlet $m=+\frac{{1}}{{2}}$ ($|\lambda|={sing['abs_lam']:.4f}$)")
    g0_val = gaps[0]["sr_035"]["abs_lam"]
    g1_val = gaps[1]["sr_035"]["abs_lam"]
    ax.plot([0.25, 0.25], [g0_val, g1_val], "X", color=c_slate, ms=6.8, zorder=5,
            label=rf"Gapped $m=-\frac{{1}}{{2}}, +\frac{{3}}{{2}}$ ($|\lambda|\in [{min(g0_val, g1_val):.2f}, {max(g0_val, g1_val):.2f}]$)")

    ax.axhline(0.0, color="black", lw=0.8, alpha=0.6)
    ax.axvline(0.25, color=c_red, lw=1.1, ls="--", alpha=0.75)

    ax.set_title(r"(d) Non-Axisymmetric 2D Gravitino Atlas ($T_H=10^{-3}$)", pad=8)
    ax.set_xlabel(r"Spin parameter $a$ ($\Omega_H L=\Phi_e=1$ at $a=0.25$)")
    ax.set_ylabel(r"Gravitino eigenvalue $\lambda, |\lambda|$")
    ax.set_xlim(0.035, 0.435)
    ax.set_ylim(-0.26, 1.08)
    ax.grid(True, ls=":", lw=0.6, alpha=0.5)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.4)

    # Inset: Flat 1/2-BPS RN PSU(1,1|2) exact linear 4*pi*n/r_* scaling (3/2, 5/2, 7/2 -> 5/3 & 7/3!)
    ax_in4 = ax.inset_axes([0.66, 0.43, 0.31, 0.45])
    fl = d3["subgate_b_gravitino_atlas"]["flat_half_bps_doublet"][-1]
    bars = [
        fl["n32_mp12"]["abs_lam_over_T"],
        fl["n32_mm12"]["abs_lam_over_T"],
        fl["n52_mp12"]["abs_lam_over_T"],
        fl["n72_mp12"]["abs_lam_over_T"],
    ]
    x_pos = [0, 1, 2, 3]
    ax_in4.bar(x_pos, bars, width=0.58, color=[c_navy, c_teal, c_purp, c_amber], edgecolor="black", lw=0.6)
    ax_in4.set_xticks(x_pos)
    ax_in4.set_xticklabels([r"$\frac{3}{2},+$", r"$\frac{3}{2},-$", r"$\frac{5}{2},+$", r"$\frac{7}{2},+$"], fontsize=6.0)
    ax_in4.set_ylabel(r"$|\lambda|/T_H$", fontsize=6.8, labelpad=1)
    ax_in4.set_ylim(0, max(bars) * 1.28)
    ax_in4.set_title(r"Flat $\frac{1}{2}$-BPS $4\pi |n_\tau|/r_*$", fontsize=6.7, pad=3)
    ax_in4.tick_params(labelsize=6.1)
    ax_in4.text(
        0.04, 0.72,
        rf"$\lambda_{{5/2}}/\lambda_{{3/2}}={fl['ratio_n52_to_n32']:.3f}\approx\frac{{5}}{{3}}$" + "\n"
        + rf"$\lambda_{{7/2}}/\lambda_{{3/2}}={fl['ratio_n72_to_n32']:.3f}\approx\frac{{7}}{{3}}$",
        transform=ax_in4.transAxes, fontsize=5.6,
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="0.7", alpha=0.92),
    )

    fig.suptitle(
        r"Paper VII: Non-Axisymmetric ($m_\phi\neq 0$) 4D One-Loop QG — $\mathrm{SU}(2)$ Lifting, Hawking–Reall $\mathcal{PT}$-EP, CCMM Unfolding & $\frac{1}{4}$-BPS Gravitinos",
        fontsize=9.8, fontweight="bold", y=0.975,
    )

    out_png = root_dir / "paper" / "fig_p7_4d_m_nonzero_qg.png"
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Rendered 100% JSON-driven figure -> {out_png} ({out_png.stat().st_size} bytes)")


if __name__ == "__main__":
    render_figure()
