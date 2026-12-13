#!/usr/bin/env python3
"""
Paper VII Master Verification Suite (`verify_all_paper7.py`):
=============================================================
Runs all 5 standalone verification gates (P7-00 .. P7-04), enforces strict
cross-gate JSON assertions RECOMPUTED DIRECTLY FROM RAW ARCHIVED ARRAYS,
and checks SHA-256 integrity.

Modes:
  --verify-fast : Runs live P7-00..P7-04 with --fast --no-write (zero repo mutation)
                  + raw-array archived JSON cross-assertions + MANIFEST_SHA256 verification.
  --full        : Recomputes all 5 full-resolution JSONs + re-renders the 4-panel figure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import subprocess
import sys
import time

SRC_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
DATA_DIR = ROOT_DIR / "data"


def run_cmd(args: list[str], label: str):
    t0 = time.time()
    print(f"\n>>> Running {label}: {' '.join(args)}")
    res = subprocess.run(args, cwd=str(ROOT_DIR))
    if res.returncode != 0:
        raise SystemExit(f"FAILED {label} (exit {res.returncode})")
    print(f"<<< {label} OK ({time.time() - t0:.1f}s)")


def _corner_abs_spread(corners: list[dict]) -> float:
    ref = complex(corners[0]["lam_re"], corners[0].get("lam_im", 0.0))
    return max(abs(complex(r["lam_re"], r.get("lam_im", 0.0)) - ref) for r in corners)


def verify_archived_datasets():
    print("\n" + "=" * 78)
    print("CROSS-GATE RAW-ARRAY ARCHIVED JSON ASSERTIONS (gate_p7_00 .. gate_p7_04)")
    print("=" * 78)
    d0 = json.loads((DATA_DIR / "gate_p7_00_general_m_oracles.json").read_text())
    d1 = json.loads((DATA_DIR / "gate_p7_01_su2_1d_and_lifting.json").read_text())
    d2 = json.loads((DATA_DIR / "gate_p7_02_hawking_reall_and_stationary_ptep.json").read_text())
    d3 = json.loads((DATA_DIR / "gate_p7_03_ccmm_unfolding_and_fermions.json").read_text())
    d4 = json.loads((DATA_DIR / "gate_p7_04_analytic_nheg_and_ledger.json").read_text())

    for d in (d0, d1, d2, d3, d4):
        assert d["status"] == "PASS", f"Gate {d['gate']} status != PASS"

    # P7-00: Exact U14_inv, non-commuting BK(0.4, 2.5) algebraic oracles, and recomputed SO(3) spreads
    assert d0["U14_inv_err"] < 1e-14 and d0["U5_inv_err"] < 1e-14
    assert all(r["einstein_err"] < 1e-13 and r["bianchi_err"] < 1e-13 for r in d0["background_oracles"])
    assert all(
        r["err_OG"] < 1e-9 and r["err_BO"] < 1e-9 and r["err_BK"] < 1e-8 and r["err_BK_rxi"] < 1e-8
        for r in d0["algebraic_oracles"]
    )
    m05 = d0["so3_l1_T005"]["modes"]
    sp_l1_05 = max(abs(m05[k]["lam_re"] - m05["0"]["lam_re"]) for k in ("-1", "1"))
    assert sp_l1_05 < 1e-10
    m1e3 = d0["so3_l1_T1e3"]["modes"]
    sp_l1_1e3 = max(abs(m1e3[k]["lam_re"] - m1e3["0"]["lam_re"]) for k in ("-1", "1")) / abs(m1e3["0"]["lam_re"])
    assert sp_l1_1e3 < 1e-10
    ml2 = d0["so3_l2_T005"]
    sp_l2 = max(abs(ml2[k] - ml2["m0"]) for k in ("mm2", "m1", "m2"))
    assert sp_l2 < 1e-10

    # P7-01 vs P7-04: Recompute 1D-vs-2D diff, Richardson extrapolation vs 12*pi*I_*/r_*^4, & 5-corner spread
    for r in d1["subgate_a_1d_vs_2d"]:
        l1d = r["lam_1d_same"]
        raw_rel = max(abs(l1d - r["lam_2d_m"][k]) for k in ("-1", "0", "1")) / abs(l1d)
        assert raw_rel < 1e-10
    for r1, r4 in zip(d1["subgate_b_analytic_su2_slopes"], d4["analytic_su2_thermodynamics"]):
        assert abs(r1["c_exact"] - r4["c_su2_exact"]) < 1e-12
        raw_extrap_err = abs(r1["s_extrap"] - r4["c_su2_exact"]) / r4["c_su2_exact"]
        assert raw_extrap_err < 1e-3
    c_p1 = d1["subgate_c_rotational_lifting"]["rxi_5corner_a0010"]["corners"]
    ref_p1 = complex(c_p1[0]["lam_re"], c_p1[0]["lam_im"])
    assert _corner_abs_spread(c_p1) / abs(ref_p1) < 1e-4

    # P7-02: Normality calibration, vacuum HR dipole mode, & charged stationary PT-EP (covariant K_P & a_frac)
    assert d2["normality_controls"]["static_rn_T005_K_P_cov"] < 1.20
    assert d2["normality_controls"]["vac_kerr_a027_K_P_cov"] < 3.0
    vac_a = d2["subgate_a_vacuum_hr"]
    assert vac_a["a025_l1_dipole_proj_h00"] > 0.99
    c_vac = vac_a["a027_rxi_5corner"]["corners"]
    assert _corner_abs_spread(c_vac) / abs(c_vac[0]["lam_re"]) < 5e-5
    assert vac_a["a027_kcov_ghost_gap"] > 2.0 and vac_a["a027_mm1_diff"] < 1e-10
    chg_b = d2["subgate_b_charged_stationary_ptep"]
    assert chg_b["ep_fit"]["R2"] > 0.999
    raw_max_kp = max(r["petermann_K_cov"] for r in chg_b["sweep"] if r["petermann_K_cov"] is not None)
    raw_max_ov = max(r["mode_overlap_cov"] for r in chg_b["sweep"] if r["mode_overlap_cov"] is not None)
    assert raw_max_kp > 1000.0 and raw_max_ov > 0.99
    a25_row = next(r for r in chg_b["sweep"] if abs(r["a"] - 0.25) < 1e-9)
    assert 0.40 < a25_row["a_frac_cov_1"] < 0.55 and 0.55 < a25_row["a_frac_cov_2"] < 0.70
    for k in ("a024_ptbroken", "a025_neg", "a025_hrzero"):
        assert _corner_abs_spread(chg_b["rxi_5corner"][k]["corners"]) < 5e-5
    assert abs(chg_b["a025_convergence"][-1]["lam_zero"]) < 5e-6
    assert abs(chg_b["rp08_hr_check"]["lam_re"]) < 1e-3

    # P7-03: CCMM unfolding + Flat 1/2-BPS linear 4*pi*n/r_* (5/3 & 7/3) + CCMM singlet + bulk 1/4-BPS tower
    unf = d3["subgate_a_ccmm_unfolding"]
    c0, c1 = unf["continuation"][0], unf["continuation"][-1]
    raw_sep1 = abs(complex(c1["lam_A_re"], c1["lam_A_im"]) - complex(c1["lam_B_re"], c1["lam_B_im"]))
    assert raw_sep1 > 2.0 and c0["u1_re"] < 0.0 and c1["u1_re"] > 0.0
    for nm, tol_abs in [("branch_A", 1e-4), ("branch_B", 1e-4), ("u1_R", 5e-5)]:
        assert _corner_abs_spread(unf["ccmm_5corner_rxi"][nm]["corners"]) < tol_abs
    fl = d3["subgate_b_gravitino_atlas"]["flat_half_bps_doublet"][-1]
    raw_doub = abs(fl["n32_mp12"]["abs_lam"] - fl["n32_mm12"]["abs_lam"]) / fl["n32_mp12"]["abs_lam"]
    raw_r53 = fl["n52_mp12"]["abs_lam"] / fl["n32_mp12"]["abs_lam"]
    raw_r73 = fl["n72_mp12"]["abs_lam"] / fl["n32_mp12"]["abs_lam"]
    assert raw_doub < 1e-6 and abs(raw_r53 - 5.0 / 3.0) < 0.025 and abs(raw_r73 - 7.0 / 3.0) < 0.045
    assert d3["subgate_b_gravitino_atlas"]["ccmm_quarter_bps_singlet"]["r_peak"] < 0.505
    bps_c = d3["subgate_c_bulk_bps_tower"]
    assert bps_c["convergence_m_m32"][-1]["r_peak"] > 0.55
    assert bps_c["temperature_scaling_ccmm"][-1]["gtr"] < 5e-3

    print("  ALL CROSS-GATE RAW-ARRAY ARCHIVED JSON ASSERTIONS PASSED!")


def verify_manifest():
    mpath = ROOT_DIR / "MANIFEST_SHA256.txt"
    if not mpath.exists():
        print("  [NOTE] MANIFEST_SHA256.txt not yet created; skipping hash check.")
        return
    print("\n" + "=" * 78)
    print("SHA-256 MANIFEST VERIFICATION")
    print("=" * 78)
    lines = [l.strip() for l in mpath.read_text().splitlines() if l.strip()]
    ok = 0
    for line in lines:
        expected, rel = line.split(None, 1)
        rel = rel.lstrip("*")
        fpath = ROOT_DIR / rel
        assert fpath.exists(), f"Missing manifest file: {rel}"
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert actual == expected, f"SHA-256 mismatch for {rel}: {actual} != {expected}"
        ok += 1
    print(f"  MANIFEST_SHA256.txt: {ok}/{len(lines)} OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-fast", action="store_true")
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    if not args.verify_fast and not args.full:
        args.verify_fast = True

    py = sys.executable
    t_all = time.time()
    gates = [
        ("P7-00", "src/p7_00_4d_general_m_dewitt_core.py"),
        ("P7-01", "src/p7_01_su2_1d_ode_and_rotational_lifting.py"),
        ("P7-02", "src/p7_02_hawking_reall_superradiant_mode.py"),
        ("P7-03", "src/p7_03_complex_ccmm_ptep_unfolding_and_m_fermions.py"),
        ("P7-04", "src/p7_04_analytic_nheg_and_master_ledger.py"),
    ]
    flags = ["--fast", "--no-write"] if args.verify_fast else []
    for label, script in gates:
        run_cmd([py, "-u", script] + flags, label)

    if args.full:
        run_cmd([py, "-u", "src/p7_05_render_figure.py"], "P7-05 Figure Render")

    verify_archived_datasets()
    verify_manifest()
    print(f"\nALL PAPER VII VERIFICATION GATES PASSED in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
