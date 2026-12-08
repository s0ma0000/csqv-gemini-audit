"""図・GIF 描画前の実行可能性ゲート（重なり ≤ 1e-9・壁はみ出し ≤ 1e-9）の単体テスト。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.plot_feasibility import (
    PLOT_FEASIBILITY_TOL,
    assert_feasible_for_plot,
)


def test_assert_feasible_for_plot_passes_and_rejects_overlap_or_wall_violation() -> None:
    """許容範囲内の配置は通し、重なり > 1e-9 または壁はみ出し > 1e-9 は例外で止める。"""
    # 1) 4×4 格子 + 中央の空隙円（厳密接触、違反量 <= 1e-15）
    coords = np.array([-0.375, -0.125, 0.125, 0.375], dtype=np.float64)
    gx, gy = np.meshgrid(coords, coords)
    r_gap = (math.sqrt(2.0) - 1.0) * 0.125
    xs = np.append(gx.ravel(), 0.0)
    ys = np.append(gy.ravel(), 0.0)
    rs = np.append(np.full(16, 0.125, dtype=np.float64), r_gap)

    w_v, p_v = assert_feasible_for_plot(xs, ys, rs, label="valid_grid17")
    assert w_v <= PLOT_FEASIBILITY_TOL
    assert p_v <= PLOT_FEASIBILITY_TOL

    # 2) 円どうしの重なり > 1e-9（例: 4.5e-3 および 2e-9）は例外で止まる
    rs_pair_bad = rs.copy()
    rs_pair_bad[-1] += 4.5e-3
    with pytest.raises(ValueError, match="max_pair_viol"):
        assert_feasible_for_plot(xs, ys, rs_pair_bad, label="pair_overlap_4.5e-3")

    rs_pair_border = rs.copy()
    rs_pair_border[-1] += 2.0e-9
    with pytest.raises(ValueError, match="max_pair_viol"):
        assert_feasible_for_plot(xs, ys, rs_pair_border, label="pair_overlap_2e-9")

    # 3) 壁からのはみ出し > 1e-9（例: 2e-9）は例外で止まる
    xs_wall_bad = xs.copy()
    xs_wall_bad[0] -= 2.0e-9
    with pytest.raises(ValueError, match="max_wall_viol"):
        assert_feasible_for_plot(xs_wall_bad, ys, rs, label="wall_viol_2e-9")
