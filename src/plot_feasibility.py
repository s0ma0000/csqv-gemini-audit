"""図・アニメーション GIF に描画する円配置の実行可能性ゲート（≤ 1e-9）。

図や GIF の途中フレームを含め、円どうしの最大の重なり ≤ 1e-9 かつ
壁からのはみ出し ≤ 1e-9 を満たさない配置の描画を例外で阻止する。
"""

from __future__ import annotations

import math

import numpy as np

PLOT_FEASIBILITY_TOL: float = 1e-9


def compute_wall_and_pair_violations(
    xs: np.ndarray, ys: np.ndarray, rs: np.ndarray
) -> tuple[float, float]:
    """単位正方形 [-0.5, 0.5]^2 の壁はみ出し最大値と円どうしの重なり最大値を返す。"""
    xs_a = np.asarray(xs, dtype=np.float64)
    ys_a = np.asarray(ys, dtype=np.float64)
    rs_a = np.asarray(rs, dtype=np.float64)
    if xs_a.shape != ys_a.shape or xs_a.shape != rs_a.shape or xs_a.ndim != 1 or len(rs_a) == 0:
        raise ValueError("xs, ys, rs は同じ長さの非空 1 次元配列である必要があります。")
    if np.any(rs_a <= 0.0):
        raise ValueError("すべての円の半径は正である必要があります。")

    wall_viol = float(
        max(
            np.max(xs_a + rs_a - 0.5),
            np.max(-0.5 - (xs_a - rs_a)),
            np.max(ys_a + rs_a - 0.5),
            np.max(-0.5 - (ys_a - rs_a)),
        )
    )
    n = len(rs_a)
    pair_viol = -float("inf")
    for i in range(n):
        xi, yi, ri = float(xs_a[i]), float(ys_a[i]), float(rs_a[i])
        for j in range(i + 1, n):
            d = math.hypot(xi - float(xs_a[j]), yi - float(ys_a[j]))
            viol = (ri + float(rs_a[j])) - d
            pair_viol = max(pair_viol, viol)
    return wall_viol, pair_viol


def assert_feasible_for_plot(
    xs: np.ndarray,
    ys: np.ndarray,
    rs: np.ndarray,
    *,
    tol: float = PLOT_FEASIBILITY_TOL,
    label: str = "",
) -> tuple[float, float]:
    """描画前の円配置が壁はみ出し ≤ tol かつ円どうし重なり ≤ tol を満たすことを検証する。"""
    wall_viol, pair_viol = compute_wall_and_pair_violations(xs, ys, rs)
    if wall_viol > tol or pair_viol > tol:
        ctx = f" [{label}]" if label else ""
        raise ValueError(
            f"描画対象の配置が実行可能性条件（<= {tol:.1e}）を満たしません{ctx}: "
            f"max_wall_viol={wall_viol:.3e}, max_pair_viol={pair_viol:.3e}"
        )
    return wall_viol, pair_viol
