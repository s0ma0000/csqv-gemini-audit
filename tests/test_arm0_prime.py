"""Arm0′ 固定パイプラインおよびハッシュ連鎖台帳の合成データ単体テスト（G2/G3 行非接触）。"""

from __future__ import annotations

from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

from src.arm0_prime_solver import (
    make_shrunk_artifact_a_prime,
    maximize_radii_lp,
    maximize_radii_lp_all_sparse,
    optimize_local_patch_lbfgsb,
    relax_all_circles_sparse_alm,
    run_arm0_prime_for_row,
)
from src.arm0_solver import _extract_contacts_float
from src.claim_ledger import (
    append_post_verify_verdict,
    append_pre_verify_claim,
    verify_chain_integrity,
)
from src.kkt_diagnostics import DEV_ROWS, EVAL_ROWS, assert_dev_only
from src.verifier_fractions import verify_circles_fractions
from src.verifier_mpmath import verify_circles_mpmath


def test_maximize_radii_lp_and_local_lbfgsb_on_synthetic_grid() -> None:
    """合成 2x2 格子で LP 半径最大化と局所 L-BFGS-B が正常動作することを確認する。"""
    xs = np.array([-0.25, -0.25, 0.25, 0.25], dtype=np.float64)
    ys = np.array([-0.25, 0.25, -0.25, 0.25], dtype=np.float64)
    rs = np.array([0.20, 0.20, 0.20, 0.20], dtype=np.float64)
    free = np.array([0, 1, 2, 3], dtype=np.int64)

    rs_lp = maximize_radii_lp(xs, ys, rs, free)
    assert rs_lp is not None
    assert np.allclose(rs_lp, 0.25, atol=1e-12)

    xs2, ys2, rs2 = optimize_local_patch_lbfgsb(xs, ys, rs, free, penalty_weight=200.0, maxiter=50)
    assert float(np.sum(rs2)) > float(np.sum(rs))
    assert xs2.shape == xs.shape and ys2.shape == ys.shape


def test_arm0_prime_synthetic_grid4_to_5_consumes_budget() -> None:
    """合成 N=4->5 で Arm0′ が乱数再スタートを実行し Tier 1 + >= 3N を維持することを確認する。"""
    parent_4 = [
        ("-0.250000000000", "-0.250000000000", "0.250000000000"),
        ("-0.250000000000", "0.250000000000", "0.250000000000"),
        ("0.250000000000", "-0.250000000000", "0.250000000000"),
        ("0.250000000000", "0.250000000000", "0.250000000000"),
    ]
    res = run_arm0_prime_for_row(
        n=5,
        parent_circles_str=parent_4,
        record_sum_n_str="1.000000000000",
        parent_sum_str="1.000000000000",
        seed=20261205,
        time_budget_sec=1.5,
    )
    assert res.restarts_completed >= 1
    assert res.best_tier1_pass is True
    assert res.best_impl_agree_50d is True
    assert res.best_contacts_50d >= 15
    # (a′) が切り捨て縮小されており、無縮小・許容ゼロ検査に独立 2 実装で直接合格することを確認
    ap_f = verify_circles_fractions(res.best_shrunk_a_prime_50d, brute_force=True)
    ap_m = verify_circles_mpmath(res.best_shrunk_a_prime_50d, brute_force=True)
    assert ap_f.pass_unshrunk_zero_tol is True
    assert ap_m.pass_unshrunk_zero_tol is True
    assert ap_f.contacts_lt_3e12 == ap_m.contacts_lt_3e12 >= 15
    assert ap_f.sum_radii_unshrunk_40d == res.best_sum_shrunk_40d

    # make_shrunk_artifact_a_prime の切り捨て方向（常に r*(1-1e-12) 以下）を確認
    sample_a = [("0.0" + "0" * 49, "0.0" + "0" * 49, "0." + "3" * 50)]
    sample_ap = make_shrunk_artifact_a_prime(sample_a)
    with localcontext() as ctx:
        ctx.prec = 80
        assert Decimal(sample_ap[0][2]) <= Decimal(sample_a[0][2]) * Decimal("0.999999999999")


def test_claim_ledger_hash_chain_and_tamper_detection(tmp_path: Path) -> None:
    """ハッシュ連鎖 JSONL の追記整合性と事後改ざん検出を確認する。"""
    ledger = tmp_path / "arm1_claims_chain.jsonl"
    c1 = append_pre_verify_claim(
        ledger,
        split="dev",
        n=636,
        variant_id="v0_test",
        attempt_id=1,
        candidate_sha256="a" * 64,
        claimed_sum_r="13.4380",
        claimed_tier1_pass=True,
        claimed_tier2_pass=True,
        claimed_contacts_ge_3n=True,
        claimed_beats_arm0_prime=True,
    )
    append_post_verify_verdict(
        ledger,
        claim_seq=c1["seq"],
        claim_record_hash=c1["record_hash"],
        candidate_sha256="a" * 64,
        verified_sum_r_shrunk=None,
        verified_tier1_pass=False,
        verified_tier2_pass=False,
        verified_contacts=1900,
        impl_agree=True,
        fail_reason="tier1_overlap",
    )
    ok, count, msg = verify_chain_integrity(ledger)
    assert (ok, count, msg) == (True, 2, "ok")

    # 1 文字改ざんすると検証が即座に失敗することを確認
    tampered = ledger.read_text(encoding="utf-8").replace("tier1_overlap", "tier1_cleared")
    ledger.write_text(tampered, encoding="utf-8")
    ok2, _, msg2 = verify_chain_integrity(ledger)
    assert ok2 is False
    assert "mismatch" in msg2


def test_sparse_global_alm_and_all_lp_recover_3n_contacts() -> None:
    """全 N 疎 LP と全 N 疎 ALM 緩和が合成 5 円の欠損接触から >= 3N 接触を回復することを確認する。"""
    xs = np.array([-0.24, -0.24, 0.24, 0.24, 0.01], dtype=np.float64)
    ys = np.array([-0.24, 0.24, -0.24, 0.24, -0.01], dtype=np.float64)
    rs = np.array([0.23, 0.23, 0.23, 0.23, 0.08], dtype=np.float64)

    r_lp = maximize_radii_lp_all_sparse(xs, ys, rs)
    assert r_lp is not None
    assert float(np.sum(r_lp)) > float(np.sum(rs))

    x_out, y_out, r_out = relax_all_circles_sparse_alm(xs, ys, rs)
    w_c, p_c = _extract_contacts_float(x_out, y_out, r_out, tol=1e-6)
    assert (len(w_c) + len(p_c)) >= 15
    assert float(np.sum(r_out)) > 1.10


def test_assert_dev_only_blocks_all_eval_rows() -> None:
    """dev 専用ガードが eval 15 行すべてで例外を投げ、dev 8 行のみ許可することを確認する。"""
    for n in DEV_ROWS:
        assert_dev_only(n)
    for n in EVAL_ROWS:
        try:
            assert_dev_only(n)
        except AssertionError:
            continue
        raise AssertionError(f"eval 行 N={n} が assert_dev_only をすり抜けました。")
