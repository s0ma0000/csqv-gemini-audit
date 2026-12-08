"""G0 監査スクリプトの厳密変換・検査ロジックに対する単体テスト。"""

from __future__ import annotations

from src.g0_audit_csqv import (
    cross_check_with_fractions,
    parse_decimal_token_exact,
    verify_single_coord_text,
)


def test_parse_decimal_token_exact_fixed_and_scientific() -> None:
    """固定小数および指数表記の十進文字列が誤差なく分解されることを確認する。"""
    v1, d1, s1 = parse_decimal_token_exact("-0.014403690871")
    assert (v1, d1, s1) == (-14403690871, 12, 11)

    v2, d2, s2 = parse_decimal_token_exact("0.500000000000")
    assert (v2, d2, s2) == (500000000000, 12, 12)

    v3, d3, s3 = parse_decimal_token_exact("1.25e-4")
    assert (v3, d3, s3) == (125, 6, 3)


def test_verify_single_coord_text_matches_fractions_pass_and_fail() -> None:
    """合成データ（正常・壁超過・重複）で整数厳密検査と Fraction 総当たりが一致することを確認する。"""
    # 正常例: 半径 0.25 の2円が ( -0.25, 0 ) と ( 0.25, 0 ) で厳密に接する
    valid_txt = (
        "# test valid\n"
        "1 -0.250000000000 0.000000000000 0.250000000000\n"
        "2  0.250000000000 0.000000000000 0.250000000000\n"
        "# sumradii = 0.500000000000\n"
    )
    res_ok = verify_single_coord_text("csqv2.txt", valid_txt)
    f_shrink, f_zero = cross_check_with_fractions(valid_txt)
    assert res_ok.pass_strict_shrink_1e12 is True
    assert res_ok.pass_strict_zero_tol is True
    assert (res_ok.pass_strict_shrink_1e12, res_ok.pass_strict_zero_tol) == (f_shrink, f_zero)
    assert res_ok.footer_matches_sum is True

    # 重複負例: 半径を 1e-12 だけ超過させる（相対 1e-12 縮小は 0.25e-12 なので縮小後でも確実に失格）
    overlap_txt = (
        "# test overlap\n"
        "1 -0.250000000000 0.000000000000 0.250000000001\n"
        "2  0.250000000000 0.000000000000 0.250000000000\n"
        "# sumradii = 0.500000000001\n"
    )
    res_ov = verify_single_coord_text("csqv2.txt", overlap_txt)
    f_shrink_ov, f_zero_ov = cross_check_with_fractions(overlap_txt)
    assert res_ov.pass_strict_shrink_1e12 is False
    assert res_ov.pass_strict_zero_tol is False
    assert (res_ov.pass_strict_shrink_1e12, res_ov.pass_strict_zero_tol) == (
        f_shrink_ov,
        f_zero_ov,
    )
    # 絶対 1e-12 許容には収まることも確認
    assert res_ov.pass_tol_1e12 is True
