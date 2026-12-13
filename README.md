# Paper VII: Non-Axisymmetric ($m_\phi \neq 0$) Full-Spacetime 2D $(r,\theta)$ One-Loop Quantum Gravity on Four-Dimensional Kerr–Newman–$\mathrm{AdS}_4$ and Flat Reissner–Nordström Black Holes

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25169477.svg)](https://doi.org/10.5281/zenodo.25169477)

**Author:** Edwin Rosero (Independent Researcher; computational architecture, symbolic/numerical implementation, verification, and manuscript preparation assisted by Google Gemini)  
**Zenodo Archive (`v1.0.0`):** [`10.5281/zenodo.25169477`](https://doi.org/10.5281/zenodo.25169477) (Concept DOI: [`10.5281/zenodo.25169476`](https://doi.org/10.5281/zenodo.25169476))  
**GitHub Repository:** [walkthroughwonder/ads4-m-nonzero-1loop-qg](https://github.com/walkthroughwonder/ads4-m-nonzero-1loop-qg)  
**Companion Papers:**
- **Paper I (4D Vacuum Kerr & Kerr–$\mathrm{AdS}_4$):** Zenodo DOI [`10.5281/zenodo.24717016`](https://doi.org/10.5281/zenodo.24717016)
- **Paper II (4D Coupled KN–$\mathrm{AdS}_4$):** Zenodo DOI [`10.5281/zenodo.24738198`](https://doi.org/10.5281/zenodo.24738198)
- **Paper III (4D Spin-3/2 Rarita–Schwinger Gravitino):** Zenodo DOI [`10.5281/zenodo.24760109`](https://doi.org/10.5281/zenodo.24760109)
- **Paper IV (5D 1/16-BPS CCLP & DeWitt $R_\xi$ Audit, v2.0):** Zenodo DOI [`10.5281/zenodo.25087061`](https://doi.org/10.5281/zenodo.25087061)
- **Paper V (4D Cross-Dimensional DeWitt $R_\xi$ Audit):** Zenodo DOI [`10.5281/zenodo.25145410`](https://doi.org/10.5281/zenodo.25145410)
- **Paper VI (5D 3-Charge Unequal-Spin STU, $32_B + 28_F$):** Zenodo DOI [`10.5281/zenodo.25143345`](https://doi.org/10.5281/zenodo.25143345)

---

## Overview & Epistemological Framing

Extending Papers I–VI beyond the axisymmetric bosonic sector ($m_\phi = 0$) and aligned supersymmetric gravitino sector ($m_\phi = +\frac{1}{2}$) to arbitrary azimuthal quantum numbers $m_\phi \in \mathbb{Z}$ (bosons) and $m_\phi \in \mathbb{Z} + \frac{1}{2}$ (gravitinos) unlocks four foundational regimes of four-dimensional one-loop quantum gravity: the full $\mathrm{SO}(3)$ rotational multiplet and its $\mathrm{SU}(2) \to \mathrm{U}(1)_\phi$ lifting crossover under spin, the stationary $\ell = 1$ $\mathrm{SO}(3,2)$ dipole-boost Hawking–Reall threshold $\Omega_H L = 1$ (and a new charged stationary $\mathcal{PT}$-breaking exceptional point immediately below it), the complexified CCMM unfolding of the 4D $n_\tau = 1$ $\mathcal{PT}$-EP, and the non-axisymmetric $\mathrm{PSU}(1,1|2)$ vs. $\mathrm{SU}(1,1|1)$ and bulk 1/4-BPS supercurrent/descendant ($\partial_+^k S_+$) gravitino atlas.

All findings below are presented strictly as independently reproducible symbolic and numerical results open to peer critique and verification rather than settled analytical proofs.

---

## Principal Verified Results (Gates `P7-00`–`P7-04`)

1. **General-$(n_\tau, m_\phi)$ 4D DeWitt $R_\xi$ Core, Simultaneous Helicity Basis, & 12–13 Digit $\mathrm{SO}(3)$ Degeneracy (`src/p7_00_4d_general_m_dewitt_core.py`):**
   - Exact zero-FD (`ComplexDual`), horizon-factored 14-component unrotated DeWitt-covariant bosonic operator $\mathcal{O}_{\mathrm{cov}}(\xi_g, \xi_A) = \mathcal{O}_{\mathrm{phys}} - \mathcal{G}_{\mathrm{lift}}\,\Xi\,\mathcal{B}_{\mathrm{cov}}$ ($\tilde{a}_c = 2\sqrt{2}\,a_c$, $\mathcal{G}_{\mathrm{DW}} = \mathrm{block\_diag}(I_4 - \frac{1}{2}\mathbf{1}_4\mathbf{1}_4^T, 2I_6, I_4)$) and analytic 5-component ghost operator $\mathcal{K}_{\mathrm{cov}} = -\mathcal{B}_{\mathrm{cov}}\mathcal{G}_{\mathrm{lift}}$ on a folded Clenshaw–Curtis radial grid paired with a full-polar Chebyshev–Gauss grid $u \in (-1, 1)$ and exact similarity inverses ($\|U_{14}^{-1}U_{14}-I\|_\infty = \|U_5^{-1}U_5-I\|_\infty = 1.01 \times 10^{-17}$).
   - Background Einstein–Maxwell–$\Lambda$ + Bianchi residuals: $3.33 \times 10^{-16}$–$5.55 \times 10^{-15}$ across real KN–$\mathrm{AdS}_4$, flat Kerr, and the complex CCMM saddle.
   - Exact 2D algebraic/Bianchi/non-commuting BRST identities ($\mathcal{O}_{\mathrm{phys}}\mathcal{G}_{\mathrm{lift}} = 0$, $\mathcal{B}_{\mathrm{cov}}\mathcal{O}_{\mathrm{phys}} = 0$, $\mathcal{B}_{\mathrm{cov}}\mathcal{O}_{\mathrm{cov}}(\xi) = \mathcal{K}_{\mathrm{cov}}\,\Xi\,\mathcal{B}_{\mathrm{cov}}$) across $(n_\tau, m_\phi) \in \{(0,0), (0,+1), (1,+1), (0,+2)\}$ at both $(\xi_g, \xi_A) = (1, 1)$ and $(0.4, 2.5)$: $2.13 \times 10^{-11}$–$1.18 \times 10^{-10}$ (whereas the reversed order $\Xi\,\mathcal{K}_{\mathrm{cov}}\,\mathcal{B}_{\mathrm{cov}}$ fails by $21.3\%$ at $\xi_g \neq \xi_A$).
   - Exact $\mathrm{SO}(3)$ multiplet degeneracy on static RN–$\mathrm{AdS}_4$: $\ell = 1$ ($m_\phi \in \{-1, 0, +1\}$) spread $2.96 \times 10^{-12}$ at $T_H = 0.05$ ($\lambda = 0.4054036242$) and relative spread $1.87 \times 10^{-12}$ at $T_H = 10^{-3}$ ($\lambda/T_H = 88.9582766$); $\ell = 2$ ($m_\phi \in \{-2, 0, +1, +2\}$) spread $2.12 \times 10^{-13}$ at $T_H = 0.05$ ($\lambda = 2.4973532716$).

2. **Zero-Shared-Code 12-Digit 1D Validation, Universal $12\pi G_4 I_*/r_*^4$ $\mathrm{SU}(2)$ Law, & Complex $\mathrm{SU}(2)\to\mathrm{U}(1)_\phi$ Lifting (`src/p7_01_su2_1d_ode_and_rotational_lifting.py`):**
   - Completely independent 3-component axial $\ell = 1$ radial ODE (zero geometry/operator imports from `p7_00`) matches the full 2D $m_\phi \in \{-1, 0, +1\}$ PDE to **$2.22 \times 10^{-12}$** ($T_H = 3\times 10^{-3}$) and **$4.26 \times 10^{-12}$** ($T_H = 10^{-3}$), with 1D $R_\xi$ spread $2.34 \times 10^{-7}$–$4.85 \times 10^{-7}$.
   - Zero-free-parameter $\mathrm{SU}(2)$ rotational slope $\lim_{T_H\to 0}\lambda_{\mathrm{SU}(2)}^{(n)}/T_H = 12\pi |n| G_4 I_*/r_*^4 = \frac{12\pi |n|}{r_*}\frac{1+2r_*^2/L^2}{1+r_*^2/L^2}$ verified to **$0.020\%$–$0.025\%$** across four $\mathrm{AdS}_4$ radii ($r_* \in \{0.40, 0.50, 0.80, 1.20\}$) and asymptotically flat RN ($L = \infty, r_* = 1 \implies 12\pi = 37.699112$), with vanishing photon mixing ($a_{\mathrm{frac}} \le 8.1 \times 10^{-4}$) and positive DeWitt norm.
   - Full 2D spin sweep ($a \in [0, 0.05]$, $T_H = 10^{-3}$) verifies $\lambda_{1,\pm 1}(T_H,\Omega_H) = c_{\mathrm{SU}(2)}(T_H \mp \frac{\mathrm{i}}{2\pi}\Omega_H) + O(\Omega_H^2)$ ($0.100\%$ imaginary match at $a = 0.001$, exact conjugate pairing $\le 2.48 \times 10^{-13}$, 5-corner $(\xi_g,\xi_A)\in[0.4,2.5]^2$ spread **$3.62 \times 10^{-5}$** across a $6.25\times$ sweep, $+525\%$ from $0.4$ to $2.5$), smoothly realizing the $\frac{3}{2}\ln T_H \to \frac{1}{2}\ln T_H + \ln(\Omega_H/2\pi)$ crossover while $m_\phi = 0$ stays locked at $+0.08896 \to +0.08992$.

3. **Stationary $\ell = 1, m_\phi = \pm 1$ Hawking–Reall $\Omega_H L = 1$ Dipole-Boost Mode & Charged Stationary $\mathcal{PT}$-EP (`src/p7_02_hawking_reall_superradiant_mode.py`):**
   - **Vacuum Kerr–$\mathrm{AdS}_4$ ($q = 0$):** Pure-graviton ($a_{\mathrm{frac}}^{\mathrm{cov}} = 5.50 \times 10^{-26}$ at $a = 0.27$, $1.82 \times 10^{-44}$ at $a = 0.25$), traceless ($\mathrm{tr}_{\mathrm{frac}} < 10^{-19}$), positive-DeWitt-norm, normalizable ($O(r^{-3.082})$) stationary mode—identified via angular projection ($|\langle h_{00},\sin\theta\rangle| = 0.99621$) as the $\ell = 1$ $\mathrm{SO}(3,2)$ center-of-mass dipole-boost mode (distinct from $\ell \ge 2$ dynamical black-resonator instabilities)—crosses zero strictly at $\Omega_H L = 1$ ($r_+ = 0.50, a = r_+^2/L = 0.25$: $\lambda = +4.87 \times 10^{-9}$; $r_+ = 0.80, a = 0.64$: $+6.86 \times 10^{-5}$) and turns negative for $\Omega_H L > 1$ ($a = 0.27$: $\lambda = -0.3602151$ converged across 4 grids, 5-corner $R_\xi$ relative spread **$8.09 \times 10^{-6}$**, non-EP $K_P^{\mathrm{cov}} = 1.884$, $\mathcal{O}_{\mathrm{phys}}$ residual $9.43 \times 10^{-4}$, exact analytic ghost gap $\min\mathcal{K}_{\mathrm{cov}} = +2.4595$, $m = -1$ match $5.0 \times 10^{-13}$, gapped $m = +2$ control $+0.3652$).
   - **Charged KN–$\mathrm{AdS}_4$ ($q = 0.50, r_+ = 0.50$):** Hybridization of gravitational and electromagnetic $\ell = 1$ dipoles ($|\langle h_{00},\sin\theta\rangle| = 0.9920$–$0.9934$, $|\langle \tilde{a}_0,\sin\theta\rangle| = 0.9894$–$0.9918$, covariant $a_{\mathrm{frac}}^{\mathrm{cov}} = 0.505$–$0.509$ pre-EP and $0.439, 0.616$ at $a = 0.250$) generates a strictly $R_\xi$-invariant, purely stationary ($n_\tau = 0, m_\phi = \pm 1$) $\mathcal{PT}$-breaking exceptional point at **$a_{\mathrm{EP}} = 0.246182$** ($\Omega_H L = 0.990734 < 1$) immediately preceding $\Omega_H L = 1$, with linear squared splitting $(\lambda_1 - \lambda_2)^2 = 247.960(a - a_{\mathrm{EP}})$ (**$R^2 = 0.999857$**), continuum quadrature+DeWitt-weighted covariant Petermann divergence **$K_P^{\mathrm{cov}} = 71.85 \to 1966.7$** (calibrated against $K_P^{\mathrm{cov}} = 1.0632$ on self-adjoint static RN and $1.884$ on non-EP vacuum Kerr–$\mathrm{AdS}_4$), covariant eigenvector coalescence **$|\langle\Phi_1,\Phi_2\rangle_{\mathrm{cov}}| = 0.99724$**, 5-corner $R_\xi$ absolute spreads **$1.13 \times 10^{-5}$** (pre-EP complex pair at $a = 0.240$), **$2.81 \times 10^{-5}$** (post-EP negative $-0.989318$ at $a = 0.250$), and **$1.54 \times 10^{-5}$** (Hawking–Reall zero $+4.01 \times 10^{-7}$ at $a = 0.250$; second radius $r_+ = 0.80, q = 0.50, a = 0.64 \implies +3.40 \times 10^{-4}$), and analytic ghost gap $\min\mathcal{K}_{\mathrm{cov}} \ge +2.4588$.

4. **Complex-CCMM Unfolding of the 4D $n_\tau = 1$ $\mathcal{PT}$-EP & Non-Axisymmetric 2D Gravitino Atlas (`src/p7_03_complex_ccmm_ptep_unfolding_and_m_fermions.py`):**
   - Smooth continuation ($s \in [0, 1]$, $T_H = 0.00522$) unfolds the real KN–$\mathrm{AdS}_4$ $\mathcal{PT}$-broken pair ($-2.00847 \pm 0.84157\mathrm{i}$) into two widely separated simple $O(1)$ modes on the exact CCMM saddle ($\lambda_A = -1.21190 - 0.16443\mathrm{i}$, $\lambda_B = -3.54170 + 0.44785\mathrm{i}$, $|\lambda_A - \lambda_B| = 2.4089$, 5-corner relative spreads $3.81 \times 10^{-5}$ and $4.59 \times 10^{-6}$), while $\lambda_{\mathrm{U}(1)_R}$ crosses smoothly from $-0.006368$ to $+0.003142 - 0.000341\mathrm{i}$ (5-corner absolute spread $1.02 \times 10^{-5}$). Lowering $T_H \to 10^{-3}$ along CCMM drives monotonic repulsion ($|\lambda_A - \lambda_B| = 2.4089 \to 7.8745$) with $\operatorname{Im}\lambda \to 0$.
   - **Gravitino atlas** (standardized unsquared $\gamma$-trace ratio $\mathrm{gtr} = \|\gamma\cdot\tilde{\psi}\|/(2\|\tilde{\psi}\|)$): shift-invert converged flat 1/2-BPS RN ($T_H = 3\times 10^{-4}, 36\times 8$) realizes an exact $\mathrm{PSU}(1,1|2)$ doublet ($m_\phi = \pm\frac{1}{2}$: $18.7917\,T_H$ vs. $6\pi = 18.8496$, $0.31\%$, diff $3.47 \times 10^{-8}$; $1.9 \times 10^{-10}$ at $32\times 8$) obeying the exact first-order linear Rarita–Schwinger scaling $|\lambda_n|/T_H \to 4\pi |n_\tau|/r_*$: $31.5417\,T_H$ vs. $10\pi$ ($\lambda_{5/2}/\lambda_{3/2} = 1.6785 \approx 5/3$) and $44.2039\,T_H$ vs. $14\pi$ ($\lambda_{7/2}/\lambda_{3/2} = 2.3523 \approx 7/3$), with $m = +\frac{3}{2}$ strictly gapped ($\mathrm{gtr} = 0.638$). Rotating 1/4-BPS complex CCMM collapses to a unique horizon-peaked ($r_{\mathrm{peak}} = 0.5008$) $\mathrm{SU}(1,1|1)$ singlet at $m_\phi = +\frac{1}{2}$ ($7.7205\,T_H$, $\mathrm{gtr} = 3.01 \times 10^{-5}$) with bulk-resolved gapped controls $m_\phi = -\frac{1}{2}$ ($0.724$) and $+\frac{3}{2}$ ($0.954$).
   - **1/4-BPS bulk supercurrent / descendant ($\partial_+^k S_+$) resonance tower ($m_\phi = -\frac{3}{2}, -\frac{5}{2}$):** Bulk-peaked ($r_{\mathrm{peak}} = 0.570$–$0.674$, angular $\psi_{2,3}$-dominated) modes saturating $\Delta - J - |Q_R| = (|m|+1) - |m| - 1 = 0$ at $\Omega_H L = \Phi_e = 1$, crossing $\operatorname{Re}\lambda = 0$ linearly at $a = 0.25$ and converging cleanly down to $T_H = 10^{-4}$ ($42\times 10$: $|\lambda|/T_H = 52.62, \mathrm{gtr} = 1.73 \times 10^{-3}, r_{\mathrm{peak}} = 0.5699$) while retaining *all* Matsubara modes $n_\tau \in \mathbb{Z} + \frac{1}{2}$ (Hurwitz-zeta sum $\zeta_H(0,\frac{1}{2}+\delta)+\zeta_H(0,\frac{1}{2}-\delta)=0 \implies 0\cdot\ln T_H$, verified to $5.6 \times 10^{-17}$ in `p7_04`).

---

## Reproducing All Results

Requirements: Python 3.10+, `numpy`, `scipy`, `matplotlib`.

```bash
# Fast 5-gate live verification (P7-00..P7-04 in --fast --no-write mode, zero mutation) + raw-array cross-assertions + SHA-256:
bash reproduce_all.sh --verify-fast

# Full recomputation of all archived JSON datasets & 100% JSON-driven 300-DPI 4-panel figure:
bash reproduce_all.sh --full
```

---

## Repository Layout

- `src/p7_00_4d_general_m_dewitt_core.py` — Gate `P7-00`: General-$(n_\tau, m_\phi)$ 14-comp DeWitt $R_\xi$ + 5-comp analytic ghost core, non-commuting $\mathcal{B}_{\mathrm{cov}}\mathcal{O}_{\mathrm{cov}}(\xi) = \mathcal{K}_{\mathrm{cov}}\,\Xi\,\mathcal{B}_{\mathrm{cov}}$, & 12–13 digit $\mathrm{SO}(3)$ oracles
- `src/p7_01_su2_1d_ode_and_rotational_lifting.py` — Gate `P7-01`: Zero-shared-code 1D axial $\ell = 1$ ODE, $12\pi G_4 I_*/r_*^4$ slope law, & 2D $\mathrm{SU}(2)\to\mathrm{U}(1)_\phi$ lifting
- `src/p7_02_hawking_reall_superradiant_mode.py` — Gate `P7-02`: Vacuum $\ell = 1$ $\mathrm{SO}(3,2)$ Hawking–Reall $\Omega_H L = 1$ dipole mode, charged stationary $n_\tau=0, m_\phi=\pm 1$ $\mathcal{PT}$-EP, & continuum covariant $K_P^{\mathrm{cov}}$
- `src/p7_03_complex_ccmm_ptep_unfolding_and_m_fermions.py` — Gate `P7-03`: Complex-CCMM $\mathcal{PT}$-EP unfolding, flat RN linear $4\pi |n_\tau|/r_*$ vs. CCMM gravitino atlas, & bulk 1/4-BPS supercurrent tower
- `src/p7_04_analytic_nheg_and_master_ledger.py` — Gate `P7-04`: Zero-FD $I_*$ complex-step thermodynamics, Hurwitz-zeta proof, cross-gate assertions, & Papers I–VII ledger
- `src/p7_05_render_figure.py` — 100% JSON-driven 300-DPI 4-panel publication figure renderer
- `src/verify_all_paper7.py` — Master 5-gate verification, raw-array cross-gate assertion, & SHA-256 harness
- `data/gate_p7_00..04*.json` — Archived JSON datasets for all 5 gates
- `paper/paper.tex`, `paper/references.bib`, `paper/fig_p7_4d_m_nonzero_qg.png`, `paper/kerr_ads4_m_nonzero_paper7_2026.pdf` — Manuscript sources, 300-DPI figure, & compiled 16-page PDF
- `MANIFEST_SHA256.txt` — Cryptographic SHA-256 manifest of all tracked repository files
