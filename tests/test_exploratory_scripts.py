"""事後探索スクリプト群（Arm0′+SLP アブレーション、固定 N 記録探索）の合成単体テスト。"""

from __future__ import annotations

from pathlib import Path

from src.exploratory_eval_ablation import (
    run_arm0_prime_plus_slp_for_row,
    verify_frozen_code_hashes,
)
from src.exploratory_record_search import (
    polish_official_record_50d,
    run_arm0_prime_from_record_n,
    run_arm1_v6_from_record_n,
)


def test_frozen_code_hashes_unchanged() -> None:
    """凍結コード 7 ファイルの SHA-256 が不変であることを確認する。"""
    verify_frozen_code_hashes()


def test_arm0_prime_plus_slp_synthetic_grid4_to_5() -> None:
    """Arm0′+SLP が合成 N=4->5 で Tier 1 + 3N かつ 2 実装一致を返すことを確認する。"""
    parent_4 = [
        ("-0.250000000000", "-0.250000000000", "0.250000000000"),
        ("-0.250000000000", "0.250000000000", "0.250000000000"),
        ("0.250000000000", "-0.250000000000", "0.250000000000"),
        ("0.250000000000", "0.250000000000", "0.250000000000"),
    ]
    res = run_arm0_prime_plus_slp_for_row(
        n=5,
        parent_circles_str=parent_4,
        record_sum_n_str="1.000000000000",
        parent_sum_str="1.000000000000",
        seed=20261205,
        time_budget_sec=1.0,
    )
    assert res.best_tier1_pass is True
    assert res.best_impl_agree_50d is True
    assert res.best_contacts_50d >= 15


def test_fixed_n_record_search_synthetic_grid4(tmp_path: Path) -> None:
    """固定 N 記録探索（Arm0′ / Arm1 v6）が合成 N=4 配置で安全に完走することを確認する。"""
    grid_4 = [
        ("-0.250000000000", "-0.250000000000", "0.250000000000"),
        ("-0.250000000000", "0.250000000000", "0.250000000000"),
        ("0.250000000000", "-0.250000000000", "0.250000000000"),
        ("0.250000000000", "0.250000000000", "0.250000000000"),
    ]
    init_50d, init_ap, init_sum = polish_official_record_50d(grid_4)
    r0 = run_arm0_prime_from_record_n(4, init_50d, init_ap, init_sum, seed=20261206, time_budget_sec=0.8)
    r1 = run_arm1_v6_from_record_n(
        4,
        init_50d,
        init_ap,
        init_sum,
        "1.000000000000",
        seed=20261206,
        time_budget_sec=0.8,
        ledger_path=tmp_path / "exp_ledger.jsonl",
    )
    assert r0.best_tier1_a_prime_pass is True and r0.best_impl_agree is True
    assert r1.best_tier1_a_prime_pass is True and r1.best_impl_agree is True
