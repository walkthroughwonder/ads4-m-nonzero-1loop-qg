#!/usr/bin/env python3
"""
Paper VII Master Verification Suite (`verify_all_paper7.py`):
=============================================================
Runs all 5 standalone verification gates (P7-00 .. P7-04), enforces strict
cross-gate JSON assertions across archived datasets, and checks SHA-256 integrity.

Modes:
  --verify-fast : Runs live P7-00..P7-04 with --fast --no-write (zero repo mutation)
                  + archived JSON cross-assertions + MANIFEST_SHA256 verification.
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


def verify_archived_datasets():
    print("\n" + "=" * 78)
    print("CROSS-GATE ARCHIVED JSON ASSERTIONS (gate_p7_00 .. gate_p7_04)")
    print("=" * 78)
    d0 = json.loads((DATA_DIR / "gate_p7_00_general_m_oracles.json").read_text())
    d1 = json.loads((DATA_DIR / "gate_p7_01_su2_1d_and_lifting.json").read_text())
    d2 = json.loads((DATA_DIR / "gate_p7_02_hawking_reall_and_stationary_ptep.json").read_text())
    d3 = json.loads((DATA_DIR / "gate_p7_03_ccmm_unfolding_and_fermions.json").read_text())
    d4 = json.loads((DATA_DIR / "gate_p7_04_analytic_nheg_and_ledger.json").read_text())

    for d in (d0, d1, d2, d3, d4):
        assert d["status"] == "PASS", f"Gate {d['gate']} status != PASS"

    # P7-00: Exact U14_inv, algebraic oracles, and 11+ digit SO(3) multiplet degeneracy
    assert d0["U14_inv_err"] < 1e-14 and d0["U5_inv_err"] < 1e-14
    assert all(r["einstein_err"] < 1e-13 and r["bianchi_err"] < 1e-13 for r in d0["background_oracles"])
    assert all(r["err_OG"] < 1e-9 and r["err_BO"] < 1e-9 for r in d0["algebraic_oracles"])
    assert d0["so3_l1_T005"]["abs_spread"] < 1e-10
    assert d0["so3_l1_T1e3"]["rel_spread"] < 1e-10
    assert d0["so3_l2_T005"]["abs_spread"] < 1e-10

    # P7-01 vs P7-04: 12-digit zero-shared-code 1D-vs-2D + 5-background 12*pi*I_*/r_*^4 law + 2D lifting
    assert max(r["rel_diff_same_grid"] for r in d1["subgate_a_1d_vs_2d"]) < 1e-10
    for r1, r4 in zip(d1["subgate_b_analytic_su2_slopes"], d4["analytic_su2_thermodynamics"]):
        assert abs(r1["c_exact"] - r4["c_su2_exact"]) < 1e-12
        assert r1["rel_err_extrap"] < 1e-3
    assert d1["subgate_c_rotational_lifting"]["rxi_5corner_a0010"]["rel_spread"] < 1e-4

    # P7-02: Vacuum HR zero/neg mode + Charged stationary n_tau=0, m=+/-1 PT-EP
    vac_a = d2["subgate_a_vacuum_hr"]
    assert vac_a["a027_rxi_5corner"]["rel_spread"] < 5e-5
    assert vac_a["a027_kcov_ghost_gap"] > 2.0
    assert vac_a["a027_mm1_diff"] < 1e-10
    chg_b = d2["subgate_b_charged_stationary_ptep"]
    assert chg_b["ep_fit"]["R2"] > 0.999 and chg_b["ep_fit"]["max_petermann_K"] > 1e5
    for k in ("a024_ptbroken", "a025_neg", "a025_hrzero"):
        assert chg_b["rxi_5corner"][k]["spread"] < 5e-5
    assert abs(chg_b["a025_convergence"][-1]["lam_zero"]) < 5e-6

    # P7-03: CCMM unfolding + Flat 1/2-BPS doublet + CCMM 1/4-BPS singlet + bulk chiral-primary tower
    unf = d3["subgate_a_ccmm_unfolding"]
    assert unf["continuation"][-1]["separation"] > 2.0
    assert unf["continuation"][0]["u1_re"] < 0.0 and unf["continuation"][-1]["u1_re"] > 0.0
    fl = d3["subgate_b_gravitino_atlas"]["flat_half_bps_doublet"][-1]
    assert fl["doublet_rel_diff"] < 1e-9 and abs(fl["ratio_n52_to_n32"] - math.sqrt(3.0)) < 0.015
    assert d3["subgate_b_gravitino_atlas"]["ccmm_quarter_bps_singlet"]["r_peak"] < 0.505
    assert d3["subgate_c_chiral_primary_tower"]["convergence_m_m32"][-1]["r_peak"] > 0.55

    print("  ALL CROSS-GATE ARCHIVED JSON ASSERTIONS PASSED!")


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
