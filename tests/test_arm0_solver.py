"""Arm0 ソルバの合成小規模データによる単体テスト（G2 対象行には一切触れない）。"""

from __future__ import annotations

import math

import numpy as np

from src.arm0_solver import (
    WALL_TOP,
    enumerate_apollonian_voids,
    run_arm0_for_row,
    solve_apollonian_1wall_2circles,
    solve_apollonian_2walls_1circle,
    solve_apollonian_3circles,
)


def test_closed_form_apollonian_solvers() -> None:
    """2壁+1円・1壁+2円・3円の閉形式アポロニウス解の精度を確認する。"""
    # 1) 2壁 (右・上) + 原点半径 0.5 の円 -> 隅の接円半径は (3 - 2*sqrt(2))/2
    sols_corner = solve_apollonian_2walls_1circle(1, 1, 0.0, 0.0, 0.5)
    expected_r = (3.0 - 2.0 * math.sqrt(2.0)) / 2.0
    assert any(abs(r - expected_r) < 1e-14 for _, _, r in sols_corner)

    # 2) 上壁 y=0.5 と 2 円 (-0.25, 0.25, 0.25), (0.25, 0.25, 0.25) -> 隙間円 (0, 0.5-r, r) with r = 1/16
    sols_edge = solve_apollonian_1wall_2circles(WALL_TOP, -0.25, 0.25, 0.25, 0.25, 0.25, 0.25)
    assert any(abs(x) < 1e-14 and abs(r - 0.0625) < 1e-14 for x, _, r in sols_edge)

    # 3) 正三角形配置の等半径 3 円 (r=0.1) の内接ソディ円 -> r_soddy = 0.1 * (2/sqrt(3) - 1)
    r0 = 0.1
    c1 = (0.0, 0.0)
    c2 = (2.0 * r0, 0.0)
    c3 = (r0, r0 * math.sqrt(3.0))
    sols_3c = solve_apollonian_3circles(c1[0], c1[1], r0, c2[0], c2[1], r0, c3[0], c3[1], r0)
    expected_soddy = r0 * (2.0 / math.sqrt(3.0) - 1.0)
    assert any(abs(r - expected_soddy) < 1e-14 for _, _, r in sols_3c)


def test_arm0_end_to_end_synthetic_grid4_to_5() -> None:
    """合成 2x2 格子 (N=4) から Arm0 で N=5 を生成し、50桁 Tier 1 かつ 3N 接触達成を確認する。"""
    # わずかな 12 桁丸めノイズ (1e-12 規模) を模した 2x2 格子（壁接触8 + ペア接触4 = 12 = 3*4）
    parent_4 = [
        ("-0.250000000000", "-0.250000000000", "0.250000000000"),
        ("-0.250000000000", "0.250000000000", "0.250000000000"),
        ("0.250000000000", "-0.250000000000", "0.250000000000"),
        ("0.250000000000", "0.250000000000", "0.250000000000"),
    ]
    xs = np.array([-0.25, -0.25, 0.25, 0.25])
    ys = np.array([-0.25, 0.25, -0.25, 0.25])
    rs = np.array([0.25, 0.25, 0.25, 0.25])
    voids = enumerate_apollonian_voids(xs, ys, rs)
    assert len(voids) >= 5
    # 最大空隙は中央の (0, 0, (sqrt(2)-1)/4 ≈ 0.10355339)
    assert abs(voids[0].r - (math.sqrt(2.0) - 1.0) / 4.0) < 1e-12

    res = run_arm0_for_row(
        n=5,
        parent_circles_str=parent_4,
        record_sum_n_str="1.000000000000",
        parent_sum_str="1.000000000000",
        time_budget_sec=30.0,
    )
    assert res.achieved_tier1_and_3n is True
    assert res.achieved_tier2_12d is True
    assert res.impl_agree_50d is True
    assert res.impl_agree_12d is True
    assert res.report_50d_fractions is not None
    assert res.report_50d_fractions.contacts_lt_3e12 >= 15
    assert res.polish_max_residual_mp is not None
    assert res.polish_max_residual_mp < 1e-45
