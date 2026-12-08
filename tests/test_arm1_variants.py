"""Arm1 変種および dev 専用ガード・事前検証ハッシュ連鎖台帳の合成データ単体テスト。"""

from __future__ import annotations

from pathlib import Path

from src.arm1_frozen import FROZEN_ARM1_VARIANT_ID, run_frozen_arm1_for_row
from src.arm1_variants import run_arm1_variant_for_row
from src.claim_ledger import verify_chain_integrity
from src.kkt_diagnostics import EVAL_ROWS


def test_arm1_blocks_eval_rows_by_default() -> None:
    """run_arm1_variant_for_row はデフォルトで eval 15 行すべてを拒否することを確認する。"""
    dummy = [("0.0", "0.0", "0.25")]
    for n in EVAL_ROWS:
        try:
            run_arm1_variant_for_row(
                variant_id="v1_kkt_patch",
                n=n,
                parent_circles_str=dummy,
                record_sum_n_str="1.0",
                parent_sum_str="1.0",
                seed=20261205,
                time_budget_sec=0.5,
            )
        except AssertionError:
            continue
        raise AssertionError(f"eval 行 N={n} が run_arm1_variant_for_row をすり抜けました。")


def test_arm1_synthetic_grid4_to_5_and_claim_ledger(tmp_path: Path) -> None:
    """合成 N=4->5 で Arm1 変種が検証前ハッシュ連鎖台帳へ記録しつつ Tier 1 + 3N を維持することを確認する。"""
    parent_4 = [
        ("-0.250000000000", "-0.250000000000", "0.250000000000"),
        ("-0.250000000000", "0.250000000000", "0.250000000000"),
        ("0.250000000000", "-0.250000000000", "0.250000000000"),
        ("0.250000000000", "0.250000000000", "0.250000000000"),
    ]
    ledger = tmp_path / "test_claims.jsonl"
    for vid in (
        "v1_kkt_patch",
        "v2_mech_track",
        "v3_large_circle_split",
        "v5_screened_mitosis_hybrid",
        "v6_mech_slp_rescue",
        "v7_local_apop_mito_slp",
        "v8_adaptive_bandit_slp",
    ):
        res = run_arm1_variant_for_row(
            variant_id=vid,
            n=5,
            parent_circles_str=parent_4,
            record_sum_n_str="1.000000000000",
            parent_sum_str="1.000000000000",
            seed=20261205,
            time_budget_sec=1.0,
            ledger_path=ledger,
            split_name="synthetic_test",
            dev_only_guard=False,
        )
        assert res.best_tier1_a_prime_pass is True
        assert res.best_impl_agree_a_prime is True
        assert res.best_contacts_a_prime >= 15

    if ledger.exists():
        ok, count, msg = verify_chain_integrity(ledger)
        assert ok is True, msg
        assert count >= 2


def test_frozen_arm1_entrypoint_blocks_eval_and_runs_synthetic(tmp_path: Path) -> None:
    """凍結版 Arm1 エントリポイントが eval を拒否し、合成 N=5 で合格することを確認する。"""
    assert FROZEN_ARM1_VARIANT_ID == "v6_mech_slp_rescue"
    dummy = [("0.0", "0.0", "0.25")]
    for n in EVAL_ROWS:
        try:
            run_frozen_arm1_for_row(
                n=n,
                parent_circles_str=dummy,
                record_sum_n_str="1.0",
                parent_sum_str="1.0",
                seed=20261205,
                time_budget_sec=0.5,
            )
        except AssertionError:
            continue
        raise AssertionError(f"eval 行 N={n} が run_frozen_arm1_for_row をすり抜けました。")

    parent_4 = [
        ("-0.250000000000", "-0.250000000000", "0.250000000000"),
        ("-0.250000000000", "0.250000000000", "0.250000000000"),
        ("0.250000000000", "-0.250000000000", "0.250000000000"),
        ("0.250000000000", "0.250000000000", "0.250000000000"),
    ]
    ledger = tmp_path / "frozen_test.jsonl"
    res = run_frozen_arm1_for_row(
        n=5,
        parent_circles_str=parent_4,
        record_sum_n_str="1.000000000000",
        parent_sum_str="1.000000000000",
        seed=20261205,
        time_budget_sec=1.0,
        ledger_path=ledger,
        split_name="synthetic_test",
        dev_only_guard=False,
    )
    assert res.variant_id == "v6_mech_slp_rescue"
    assert res.best_tier1_a_prime_pass is True
    assert res.best_impl_agree_a_prime is True
    assert res.best_contacts_a_prime >= 15
