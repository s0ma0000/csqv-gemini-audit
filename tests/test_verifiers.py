"""独立 2 実装検証器 (`verifier_fractions` / `verifier_mpmath`) の必須負例・境界・一致テスト。"""

from __future__ import annotations

from decimal import Decimal

import pytest

from src.verifier_fractions import verify_circles_fractions
from src.verifier_mpmath import verify_circles_mpmath


def _same_report(a: object, b: object) -> None:
    """2 つの検証レポートの合否・接触数・壁超過・近傍ペア超過・半径和が一致することを検証する。"""
    assert a.n == b.n  # type: ignore[attr-defined]
    assert a.all_radii_positive == b.all_radii_positive  # type: ignore[attr-defined]
    assert a.pass_tier1_shrink_1e12 == b.pass_tier1_shrink_1e12  # type: ignore[attr-defined]
    assert a.pass_tier1_wall == b.pass_tier1_wall  # type: ignore[attr-defined]
    assert a.pass_tier1_pair == b.pass_tier1_pair  # type: ignore[attr-defined]
    assert a.pass_unshrunk_zero_tol == b.pass_unshrunk_zero_tol  # type: ignore[attr-defined]
    assert a.pass_tier2_empirical == b.pass_tier2_empirical  # type: ignore[attr-defined]
    assert a.pass_tier2_geometry == b.pass_tier2_geometry  # type: ignore[attr-defined]
    assert a.contacts_lt_3e12 == b.contacts_lt_3e12  # type: ignore[attr-defined]
    assert a.wall_contacts_lt_3e12 == b.wall_contacts_lt_3e12  # type: ignore[attr-defined]
    assert a.pair_contacts_lt_3e12 == b.pair_contacts_lt_3e12  # type: ignore[attr-defined]
    assert a.wall_fail_count_tier1 == b.wall_fail_count_tier1  # type: ignore[attr-defined]
    assert a.pair_fail_count_tier1 == b.pair_fail_count_tier1  # type: ignore[attr-defined]
    assert abs(a.max_wall_violation_unshrunk - b.max_wall_violation_unshrunk) < 1e-15  # type: ignore[attr-defined]
    # SWEEP_PAD (1e-8) 以内にペアがある場合は最大ペア超過量も一致（遠方のみなら両方 <= -1e-8）
    if max(a.max_pair_violation_unshrunk, b.max_pair_violation_unshrunk) > -1e-8:  # type: ignore[attr-defined]
        assert abs(a.max_pair_violation_unshrunk - b.max_pair_violation_unshrunk) < 1e-15  # type: ignore[attr-defined]
    else:
        assert a.max_pair_violation_unshrunk <= -1e-8  # type: ignore[attr-defined]
        assert b.max_pair_violation_unshrunk <= -1e-8  # type: ignore[attr-defined]
    diff_un = abs(Decimal(a.sum_radii_unshrunk_40d) - Decimal(b.sum_radii_unshrunk_40d))  # type: ignore[attr-defined]
    diff_sh = abs(Decimal(a.sum_radii_shrunk_40d) - Decimal(b.sum_radii_shrunk_40d))  # type: ignore[attr-defined]
    assert diff_un < Decimal("1e-30")
    assert diff_sh < Decimal("1e-30")


def _assert_both_agree(circles: list[tuple[str, str, str]]) -> tuple[object, object]:
    """2 実装（枝刈り・総当たり両方）の合否・接触数・半径和が完全一致することを検証する。"""
    rep_f = verify_circles_fractions(circles, brute_force=False)
    rep_f_bf = verify_circles_fractions(circles, brute_force=True)
    rep_m = verify_circles_mpmath(circles, brute_force=False)
    rep_m_bf = verify_circles_mpmath(circles, brute_force=True)

    # 枝刈り版と総当たり版の厳密一致（各実装内）および 2 実装間の完全一致
    _same_report(rep_f, rep_f_bf)
    _same_report(rep_m, rep_m_bf)
    _same_report(rep_f, rep_m)
    return rep_f, rep_m


def test_valid_exact_packings_pass_tier1_and_tier2() -> None:
    """厳密に有効な小 N 配置（N=1, N=4）が Tier 1・Tier 2 ともに合格することを確認する。"""
    # N=1: 原点・半径 0.5（4壁接触）
    rep_f1, _ = _assert_both_agree([("0", "0", "0.5")])
    assert rep_f1.pass_tier1_shrink_1e12 is True
    assert rep_f1.pass_unshrunk_zero_tol is True
    assert rep_f1.pass_tier2_empirical is True
    assert rep_f1.contacts_lt_3e12 == 4

    # N=4: 半径 0.25 の 2x2 格子配置（壁8 + ペア4 = 12 接触 = 3N）
    grid4 = [
        ("-0.25", "-0.25", "0.25"),
        ("-0.25", "0.25", "0.25"),
        ("0.25", "-0.25", "0.25"),
        ("0.25", "0.25", "0.25"),
    ]
    rep_f4, _ = _assert_both_agree(grid4)
    assert rep_f4.pass_tier1_shrink_1e12 is True
    assert rep_f4.pass_unshrunk_zero_tol is True
    assert rep_f4.pass_tier2_empirical is True
    assert rep_f4.contacts_lt_3e12 == 12


def test_mandatory_negative_wall_exceed_1e13() -> None:
    """必須負例: 壁を 1e-13 超えた入力を両実装が確実に不合格判定することを確認する。"""
    # N=500 規模の典型的半径 r = 0.02:
    # 相対 1e-12 縮小は 2e-14 < 1e-13 のため、無縮小 1e-13 超過が Tier 1・Tier 2 ともに失格になる。
    circles_small_r = [("0.4800000000001", "0.0", "0.02")]
    rep_f, _ = _assert_both_agree(circles_small_r)
    assert rep_f.pass_unshrunk_zero_tol is False
    assert rep_f.pass_tier1_wall is False
    assert rep_f.pass_tier1_shrink_1e12 is False
    assert rep_f.pass_tier2_geometry is False
    assert rep_f.pass_tier2_empirical is False
    assert rep_f.wall_fail_count_tier1 == 1

    # 大半径 r = 0.25 に対して「縮小後半径 r' が壁を 1e-13 超える」場合も Tier 1 失格を確認。
    # r' = 0.25 * (1 - 1e-12) = 0.24999999999975 -> x = 0.25000000000035 で x + r' = 0.5 + 1e-13
    circles_large_r_shrunk_exceed = [("0.25000000000035", "0.0", "0.25")]
    rep_f_lg, _ = _assert_both_agree(circles_large_r_shrunk_exceed)
    assert rep_f_lg.pass_tier1_wall is False
    assert rep_f_lg.pass_tier1_shrink_1e12 is False
    assert rep_f_lg.pass_unshrunk_zero_tol is False
    assert rep_f_lg.pass_tier2_geometry is False

    # 大半径 r = 0.25 で無縮小が壁を 1e-13 超える場合:
    # 無縮小ゼロ許容と Tier 2（壁超過 <= 0）は確実に失格、縮小後 (r' = 0.25 - 2.5e-13) は壁内に収まる。
    circles_large_r_unshrunk_exceed = [("0.2500000000001", "0.0", "0.25")]
    rep_f_u, _ = _assert_both_agree(circles_large_r_unshrunk_exceed)
    assert rep_f_u.pass_unshrunk_zero_tol is False
    assert rep_f_u.pass_tier2_geometry is False
    assert rep_f_u.pass_tier1_shrink_1e12 is True


def test_mandatory_negative_pair_overlap_1e13() -> None:
    """必須負例: 円同士が 1e-13 重なった入力を両実装が確実に不合格判定することを確認する。"""
    # N=500 規模の典型的半径 r1 = r2 = 0.02 (r1 + r2 = 0.04):
    # 相対 1e-12 縮小は 4e-14 < 1e-13 のため、無縮小 1e-13 重複が Tier 1・無縮小ゼロ許容ともに失格。
    circles_small_r = [
        ("-0.02", "0.0", "0.02"),
        ("0.0199999999999", "0.0", "0.02"),
    ]
    rep_f, _ = _assert_both_agree(circles_small_r)
    assert rep_f.pass_unshrunk_zero_tol is False
    assert rep_f.pass_tier1_pair is False
    assert rep_f.pass_tier1_shrink_1e12 is False
    assert rep_f.pair_fail_count_tier1 == 1

    # 大半径 r1 = r2 = 0.25 で縮小後半径和 r1'+r2' = 0.5 - 5e-13 を 1e-13 超過（距離 0.5 - 6e-13）
    circles_large_r_shrunk_ov = [
        ("-0.25", "0.0", "0.25"),
        ("0.2499999999994", "0.0", "0.25"),
    ]
    rep_f_lg, _ = _assert_both_agree(circles_large_r_shrunk_ov)
    assert rep_f_lg.pass_unshrunk_zero_tol is False
    assert rep_f_lg.pass_tier1_pair is False
    assert rep_f_lg.pass_tier1_shrink_1e12 is False
    assert rep_f_lg.pair_fail_count_tier1 == 1

    # 斜め方向（無理数距離 sqrt(2) を伴うペア）で 1e-13 重複の検出も確認
    # 中心 (-0.01, -0.01) と (0.01, 0.01) の距離は 0.02 * sqrt(2) = 0.028284271247461900976...
    # r1 = r2 = 0.01414213562378095 -> r1 + r2 = d + 1e-13（相対縮小 2.83e-14 < 1e-13）
    diag_overlap = [
        ("-0.01", "-0.01", "0.01414213562378095"),
        ("0.01", "0.01", "0.01414213562378095"),
    ]
    rep_f_diag, _ = _assert_both_agree(diag_overlap)
    assert rep_f_diag.pass_unshrunk_zero_tol is False
    assert rep_f_diag.pass_tier1_pair is False
    assert rep_f_diag.pass_tier1_shrink_1e12 is False


def test_tier2_empirical_boundaries_and_contacts() -> None:
    """Tier 2 のペア許容境界 (3e-12) と接触数 3N 境界が正確に機能することを確認する。"""
    # 2x2 格子 (N=4, 12 接触 = 3N) で1ペアだけ 3.0001e-12 重複 -> Tier 2 失格
    grid_fail_tol = [
        ("-0.25", "-0.25", "0.25"),
        ("-0.25", "0.2499999999969999", "0.25"),
        ("0.25", "-0.25", "0.25"),
        ("0.25", "0.25", "0.25"),
    ]
    rep_fail, _ = _assert_both_agree(grid_fail_tol)
    assert rep_fail.pass_tier1_shrink_1e12 is False
    assert rep_fail.pass_tier2_geometry is False
    assert rep_fail.pass_tier2_empirical is False

    # 同 2x2 格子で1ペアだけ 2.5e-12 重複（壁超過 0・接触 12 = 3N）-> Tier 1 失格、Tier 2 合格
    grid_pass_t2 = [
        ("-0.25", "-0.25", "0.25"),
        ("-0.25", "0.2499999999975", "0.25"),
        ("0.25", "-0.25", "0.25"),
        ("0.25", "0.25", "0.25"),
    ]
    rep_t2, _ = _assert_both_agree(grid_pass_t2)
    assert rep_t2.pass_tier1_shrink_1e12 is False
    assert rep_t2.pass_tier2_geometry is True
    assert rep_t2.pass_tier2_empirical is True
    assert rep_t2.contacts_lt_3e12 == 12

    # N=3 で浮いた円（接触 < 3N=9）-> Tier 1 は合格だが Tier 2（接触 >= 3N）は失格
    floating_3 = [
        ("-0.3", "0.0", "0.1"),
        ("0.0", "0.0", "0.1"),
        ("0.3", "0.0", "0.1"),
    ]
    rep_fl, _ = _assert_both_agree(floating_3)
    assert rep_fl.pass_tier1_shrink_1e12 is True
    assert rep_fl.pass_tier2_geometry is True
    assert rep_fl.meets_3n_contacts is False
    assert rep_fl.pass_tier2_empirical is False


def test_invalid_inputs_rejected() -> None:
    """半径 0・負半径・重複円・NaN/Inf・空入力が確実に拒否されることを確認する。"""
    # 半径 0
    rep_zero, _ = _assert_both_agree([("0.0", "0.0", "0.0")])
    assert rep_zero.all_radii_positive is False
    assert rep_zero.pass_tier1_shrink_1e12 is False
    assert rep_zero.pass_tier2_empirical is False

    # 負半径
    rep_neg, _ = _assert_both_agree([("0.0", "0.0", "-0.1")])
    assert rep_neg.all_radii_positive is False
    assert rep_neg.pass_tier1_shrink_1e12 is False

    # 完全一致する重複円
    rep_dup, _ = _assert_both_agree([("0.0", "0.0", "0.1"), ("0.0", "0.0", "0.1")])
    assert rep_dup.pass_tier1_shrink_1e12 is False
    assert rep_dup.pass_tier2_geometry is False

    # NaN / Inf / 空入力
    for bad in [
        [],
        [("NaN", "0.0", "0.1")],
        [("0.0", "inf", "0.1")],
    ]:
        with pytest.raises(ValueError):
            verify_circles_fractions(bad)
        with pytest.raises(ValueError):
            verify_circles_mpmath(bad)


def test_boundary_mutation_single_circle_shift_1e13_fails_tier1() -> None:
    """境界ミューテーションテスト: 有効な密着配置の 1 円を +1e-13 移動させると Tier 1 が FAIL する。"""
    # N=500 規模の典型半径 r = 0.02（相対 1e-12 縮小は 2e-14 < 1e-13）で厳密密着配置を構成
    # 円 1 は右壁 (x = 0.5 - 0.02 = 0.48) に密着、円 2 は円 1 と水平密着 (x = 0.44)
    tight_valid = [
        ("0.48000000000000000000", "0.00000000000000000000", "0.02000000000000000000"),
        ("0.44000000000000000000", "0.00000000000000000000", "0.02000000000000000000"),
    ]
    rep_base_f, _ = _assert_both_agree(tight_valid)
    assert rep_base_f.pass_tier1_shrink_1e12 is True
    assert rep_base_f.pass_unshrunk_zero_tol is True

    # ミューテーション 1: 円 1 を壁方向へ +1e-13 移動 -> Tier 1 FAIL（壁違反）
    mut_wall = [
        ("0.48000000000010000000", "0.00000000000000000000", "0.02000000000000000000"),
        ("0.44000000000000000000", "0.00000000000000000000", "0.02000000000000000000"),
    ]
    rep_mw_f, _ = _assert_both_agree(mut_wall)
    assert rep_mw_f.pass_tier1_shrink_1e12 is False
    assert rep_mw_f.pass_tier1_wall is False
    assert rep_mw_f.wall_fail_count_tier1 == 1

    # ミューテーション 2: 円 2 を円 1 方向へ +1e-13 移動 -> Tier 1 FAIL（ペア重複違反）
    mut_pair = [
        ("0.48000000000000000000", "0.00000000000000000000", "0.02000000000000000000"),
        ("0.44000000000010000000", "0.00000000000000000000", "0.02000000000000000000"),
    ]
    rep_mp_f, _ = _assert_both_agree(mut_pair)
    assert rep_mp_f.pass_tier1_shrink_1e12 is False
    assert rep_mp_f.pass_tier1_pair is False
    assert rep_mp_f.pair_fail_count_tier1 == 1

