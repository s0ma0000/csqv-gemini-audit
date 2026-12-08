"""Arm0′ 固定パイプライン＋乱数再スタート（G3 対照実験ベースライン、コード凍結対象）。

本モジュールは G3 の対照実験において、Arm1（Gemini 提案変種）と同一の計算部品・
同一の計算予算で公正比較するための固定ベースライン Arm0′ を実装する。

共通部品（Arm0′・Arm1 共通）:
    1. `enumerate_apollonian_voids`: 閉形式 3 接触空隙列挙
    2. `select_local_patch`: 対象円近傍の局所パッチ選択
    3. `optimize_local_patch_lbfgsb`: 解析勾配付きペナルティ L-BFGS-B 局所連続最適化
    4. `maximize_radii_lp`: 中心固定下の厳密線形計画（HiGHS）による半径和最大化
    5. `optimize_local_patch_slsqp`: 局所パッチの非線形計画（SLSQP）による 3M 接触局所最適解探索
    6. `maximize_radii_lp_all_sparse`: 全 N 円の中心固定下における疎 HiGHS 半径最大化 LP
    7. `relax_all_circles_sparse_alm`: 全 N 円の疎拡張ラグランジュ L-BFGS-B＋全 N 半径 LP による >= 3N 接触回復
    8. `polish_and_verify_50d`: 接触グラフ 50 桁研磨＋ `(a′)` 無縮小ゼロ許容・独立 2 実装検証 (`fractions`/`mpmath`)

Arm0′ 固有の固定戦略:
    - 反復 0 で静的 Arm0（最大空隙挿入＋50 桁研磨）により初期最良解と `r_gap(N)` を確定する。
    - 残り予算が尽きるまで、固定シードの乱数再スタート（上位空隙選択または現在最良解からの
      局所パッチ摂動・L-BFGS-B＋LP＋SLSQP・全 N 疎緩和＋全 N 半径 LP による >= 3N 接触回復・
      50 桁研磨・2 実装検証）を実行し、Tier 1 かつ >= 3N 接触を満たす最良解（最大 `S_shrunk`）を更新し続ける。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal, localcontext
from typing import Any

import numpy as np
from mpmath import mp
from scipy import sparse
from scipy.optimize import linprog, minimize
from scipy.sparse.linalg import splu, spsolve
from scipy.spatial import cKDTree

from src.arm0_solver import (
    ALL_WALLS,
    WALL_LEFT,
    WALL_RIGHT,
    WALL_TOP,
    _extract_contacts_float,
    _polish_contact_graph_to_50d,
    _reports_agree,
    enumerate_apollonian_voids,
    round_to_12d_tier2_format,
    run_arm0_for_row,
)
from src.verifier_fractions import VerificationReport, verify_circles_fractions
from src.verifier_mpmath import MpmathVerificationReport, verify_circles_mpmath


@dataclass(frozen=True)
class Arm0PrimeResult:
    """Arm0′ 単一行の実行結果。"""

    n: int
    parent_n: int
    seed: int
    time_budget_sec: float
    elapsed_sec: float
    restarts_completed: int
    verified_tier1_hits: int
    static_arm0_r_gap: str
    static_arm0_sum_shrunk: str
    best_sum_shrunk_40d: str
    best_sum_unshrunk_40d: str
    best_gain_over_static_arm0: str
    best_contacts_50d: int
    best_tier1_pass: bool
    best_tier2_12d_pass: bool
    best_sum_12d: str
    best_impl_agree_50d: bool
    best_impl_agree_12d: bool
    best_source: str
    best_high_prec_50d: list[tuple[str, str, str]]
    best_shrunk_a_prime_50d: list[tuple[str, str, str]]
    best_rounded_12d: list[tuple[str, str, str]]
    best_report_a_prime_f: VerificationReport
    best_report_a_prime_m: MpmathVerificationReport
    restart_logs: list[dict[str, Any]]


def make_shrunk_artifact_a_prime(
    circles_50d: list[tuple[str, str, str]],
) -> list[tuple[str, str, str]]:
    """50 桁高精度表現 (a) から、半径を r' = floor_50d(r * (1 - 1e-12)) に切り捨てた成果物 (a′) を生成する。

    切り捨て (`ROUND_FLOOR`) により書き出された十進値 r' は常に r * (1 - 1e-12) 以下となるため、
    成果物 (a′) に対する「無縮小・許容ゼロ検査」の合格が Tier 1 の直接保証となる。

    Args:
        circles_50d: 50 桁精度の `(x, y, r)` 文字列タプル列（成果物 (a)）。

    Returns:
        半径を切り捨て縮小した 50 桁 `(x, y, r')` 文字列タプル列（成果物 (a′)）。
    """
    q50 = Decimal("1e-50")
    shrink = Decimal("0.999999999999")
    out: list[tuple[str, str, str]] = []
    with localcontext() as ctx:
        ctx.prec = 80
        for xs, ys, rs in circles_50d:
            r_shrunk = (Decimal(rs) * shrink).quantize(q50, rounding=ROUND_FLOOR)
            out.append((xs, ys, f"{r_shrunk:.50f}"))
    return out


def select_local_patch(
    xs: np.ndarray,
    ys: np.ndarray,
    center_idx: int,
    patch_size: int,
) -> np.ndarray:
    """指定円の近傍 `patch_size` 個（自身を含む）のインデックスを返す。

    Args:
        xs: 全 N 円の x 座標配列。
        ys: 全 N 円の y 座標配列。
        center_idx: 局所パッチの中心とする円のインデックス。
        patch_size: 選択する円数（N を超える場合は N）。

    Returns:
        ソート済みインデックス配列。
    """
    n = len(xs)
    k = min(max(1, patch_size), n)
    dists = np.hypot(xs - xs[center_idx], ys - ys[center_idx])
    idx = np.argsort(dists, kind="mergesort")[:k]
    return np.sort(idx)


def maximize_radii_lp(
    xs: np.ndarray,
    ys: np.ndarray,
    rs: np.ndarray,
    free_indices: np.ndarray,
    *,
    safety_margin: float = 0.0,
) -> np.ndarray | None:
    """中心を固定したまま、自由円の半径和を厳密 LP (HiGHS) で最大化する。

    固定円と自由円の近傍ペアのみ制約を張ることで高速かつ厳密に解く。

    Args:
        xs: 全 N 円の x 座標配列。
        ys: 全 N 円の y 座標配列。
        rs: 全 N 円の現在半径配列。
        free_indices: 半径を最適化する自由円のインデックス配列。
        safety_margin: ペア距離・壁距離から差し引く微小安全余裕。

    Returns:
        最適化後の全 N 円半径配列（実行不能・失敗時は None）。
    """
    n = len(rs)
    m = len(free_indices)
    is_free = np.zeros(n, dtype=bool)
    is_free[free_indices] = True
    free_pos = np.full(n, -1, dtype=np.int64)
    free_pos[free_indices] = np.arange(m, dtype=np.int64)

    # 上限: 各自由円の壁距離および固定円との距離による直接上界
    upper = np.minimum(0.5 - np.abs(xs[free_indices]), 0.5 - np.abs(ys[free_indices])) - safety_margin
    fixed_indices = np.flatnonzero(~is_free)
    if fixed_indices.size > 0:
        fx = xs[fixed_indices]
        fy = ys[fixed_indices]
        fr = rs[fixed_indices]
        for loc_a, i in enumerate(free_indices):
            d_fix = np.hypot(fx - xs[i], fy - ys[i]) - fr - safety_margin
            min_fix = float(np.min(d_fix))
            upper[loc_a] = min(upper[loc_a], min_fix)

    if np.any(upper <= 1e-10):
        return None

    # 自由円ペア制約: r_a + r_b <= d_ab - safety_margin（両上界和を超える遠方ペアは冗長なので除外）
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    rhs: list[float] = []
    row_id = 0
    for a in range(m):
        ia = int(free_indices[a])
        xa, ya, ua = float(xs[ia]), float(ys[ia]), float(upper[a])
        for b in range(a + 1, m):
            ib = int(free_indices[b])
            d_ab = math.hypot(xa - float(xs[ib]), ya - float(ys[ib])) - safety_margin
            if d_ab <= 1e-10:
                return None
            if d_ab < ua + float(upper[b]) + 1e-9:
                rows.extend((row_id, row_id))
                cols.extend((a, b))
                vals.extend((1.0, 1.0))
                rhs.append(d_ab)
                row_id += 1

    c_obj = -np.ones(m, dtype=np.float64)
    bounds = [(1e-9, float(u)) for u in upper]

    if row_id > 0:
        a_ub = sparse.csc_matrix((vals, (rows, cols)), shape=(row_id, m), dtype=np.float64)
        b_ub = np.asarray(rhs, dtype=np.float64)
        res = linprog(c_obj, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    else:
        res = linprog(c_obj, bounds=bounds, method="highs")

    if not res.success or res.x is None:
        return None

    rs_new = rs.copy()
    rs_new[free_indices] = res.x
    return rs_new


def maximize_radii_lp_all_sparse(
    xs: np.ndarray,
    ys: np.ndarray,
    rs: np.ndarray,
    *,
    safety_margin: float = 0.0,
) -> np.ndarray | None:
    """全 N 円の中心を固定したまま、疎近傍制約を用いた厳密 LP (HiGHS) で半径和を最大化する。

    各円の上界 r_ub[i] = min(壁距離, 最近傍中心距離) を O(N log N) で求め、
    d_ij < r_ub[i] + r_ub[j] を満たす非冗長ペアのみを制約行列へ入れるため厳密かつ高速。

    Args:
        xs: 全 N 円の x 座標配列。
        ys: 全 N 円の y 座標配列。
        rs: 全 N 円の現在半径配列。
        safety_margin: 壁・ペア距離から差し引く微小安全余裕。

    Returns:
        最適化後の全 N 円半径配列（実行不能・失敗時は None）。
    """
    n = len(rs)
    if n == 0:
        return rs.copy()
    pts = np.column_stack((xs, ys))
    wall_ub = np.minimum(0.5 - np.abs(xs), 0.5 - np.abs(ys)) - safety_margin
    if n >= 2:
        tree = cKDTree(pts)
        dists_nn, _ = tree.query(pts, k=2)
        r_ub = np.minimum(wall_ub, dists_nn[:, 1] - safety_margin)
    else:
        tree = None
        r_ub = wall_ub

    if np.any(r_ub <= 1e-10):
        return None

    c_obj = -np.ones(n, dtype=np.float64)
    bounds = [(1e-9, float(u)) for u in r_ub]

    if tree is not None:
        rmax_q = 2.0 * float(np.max(r_ub)) + 1e-6
        pairs = tree.query_pairs(r=rmax_q, output_type="ndarray")
        if pairs.size > 0:
            pi = pairs[:, 0]
            pj = pairs[:, 1]
            d = np.hypot(xs[pi] - xs[pj], ys[pi] - ys[pj]) - safety_margin
            if np.any(d <= 1e-10):
                return None
            keep = d < (r_ub[pi] + r_ub[pj] + 1e-9)
            pi = pi[keep]
            pj = pj[keep]
            d = d[keep]
            m_p = len(d)
            if m_p > 0:
                row_idx = np.repeat(np.arange(m_p, dtype=np.int64), 2)
                col_idx = np.empty(2 * m_p, dtype=np.int64)
                col_idx[0::2] = pi
                col_idx[1::2] = pj
                a_ub = sparse.csc_matrix(
                    (np.ones(2 * m_p, dtype=np.float64), (row_idx, col_idx)),
                    shape=(m_p, n),
                    dtype=np.float64,
                )
                res = linprog(c_obj, A_ub=a_ub, b_ub=d, bounds=bounds, method="highs")
                return res.x if (res.success and res.x is not None) else None

    res = linprog(c_obj, bounds=bounds, method="highs")
    return res.x if (res.success and res.x is not None) else None


def relax_all_circles_sparse_alm(
    xs: np.ndarray,
    ys: np.ndarray,
    rs: np.ndarray,
    *,
    deadline: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """全 N 円の疎拡張ラグランジュ L-BFGS-B と全 N 半径 LP により >= 3N 接触を回復する。

    局所パッチ最適化で外側固定円との境界接触が剥がれた状態を、全 N 円の協調移動で閉じ、
    全体 50 桁接触グラフ研磨へ渡せる精度（最大違反 < 1e-9・接触数 >= 3N）まで収束させる。

    Args:
        xs: 全 N 円の x 座標配列。
        ys: 全 N 円の y 座標配列。
        rs: 全 N 円の半径配列。
        deadline: 任意の中断時刻（`time.perf_counter()` 基準）。

    Returns:
        緩和・半径 LP 後の `(xs_new, ys_new, rs_new)` タプル。
    """
    n = len(rs)
    if n < 3:
        return xs.copy(), ys.copy(), rs.copy()

    def _build_pairs(
        cx: np.ndarray,
        cy: np.ndarray,
        cr: np.ndarray,
        prev_mu: dict[tuple[int, int], float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pts = np.column_stack((cx, cy))
        tree = cKDTree(pts)
        q_rad = min(1.5, 2.5 * float(np.max(cr)) + 0.03)
        pairs = tree.query_pairs(r=q_rad, output_type="ndarray")
        if pairs.size == 0:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float64),
            )
        pi_arr = pairs[:, 0].astype(np.int64, copy=False)
        pj_arr = pairs[:, 1].astype(np.int64, copy=False)
        mu_arr = np.fromiter(
            (prev_mu.get((int(a), int(b)), 0.0) for a, b in zip(pi_arr, pj_arr, strict=True)),
            dtype=np.float64,
            count=len(pi_arr),
        )
        return pi_arr, pj_arr, mu_arr

    z = np.empty(3 * n, dtype=np.float64)
    z[0::3] = xs
    z[1::3] = ys
    z[2::3] = rs
    bounds = [(-0.5, 0.5), (-0.5, 0.5), (1e-6, 0.49)] * n

    mu_wr = np.zeros(n, dtype=np.float64)
    mu_wl = np.zeros(n, dtype=np.float64)
    mu_wt = np.zeros(n, dtype=np.float64)
    mu_wb = np.zeros(n, dtype=np.float64)
    prev_mu_map: dict[tuple[int, int], float] = {}
    pi, pj, mu_p = _build_pairs(xs, ys, rs, prev_mu_map)
    ref_x = xs.copy()
    ref_y = ys.copy()

    # 中程度のペナルティから開始して接触網を再構成しつつ、段階的に厳密化（最大違反 < 1e-9 目標）
    schedule: tuple[tuple[float, int], ...] = (
        (1.0e4, 600),
        (5.0e4, 400),
        (2.0e5, 300),
        (1.0e6, 250),
        (5.0e6, 200),
        (2.0e7, 200),
    )

    for stage_idx, (rho, maxiter) in enumerate(schedule):
        if deadline is not None and time.perf_counter() >= deadline:
            break

        def _obj_and_grad(
            zv: np.ndarray,
            *,
            _rho: float = rho,
            _pi: np.ndarray = pi,
            _pj: np.ndarray = pj,
            _mu_wr: np.ndarray = mu_wr,
            _mu_wl: np.ndarray = mu_wl,
            _mu_wt: np.ndarray = mu_wt,
            _mu_wb: np.ndarray = mu_wb,
            _mu_p: np.ndarray = mu_p,
        ) -> tuple[float, np.ndarray]:
            cx = zv[0::3]
            cy = zv[1::3]
            cr = zv[2::3]
            gx = np.zeros(n, dtype=np.float64)
            gy = np.zeros(n, dtype=np.float64)
            gr = -np.ones(n, dtype=np.float64)
            val = -float(np.sum(cr))
            inv_2rho = 0.5 / _rho

            # 4 壁の拡張ラグランジュ項
            gwr = cx + cr - 0.5
            swr = np.maximum(0.0, _mu_wr + _rho * gwr)
            val += inv_2rho * float(np.sum(swr * swr - _mu_wr * _mu_wr))
            gx += swr
            gr += swr

            gwl = -cx + cr - 0.5
            swl = np.maximum(0.0, _mu_wl + _rho * gwl)
            val += inv_2rho * float(np.sum(swl * swl - _mu_wl * _mu_wl))
            gx -= swl
            gr += swl

            gwt = cy + cr - 0.5
            swt = np.maximum(0.0, _mu_wt + _rho * gwt)
            val += inv_2rho * float(np.sum(swt * swt - _mu_wt * _mu_wt))
            gy += swt
            gr += swt

            gwb = -cy + cr - 0.5
            swb = np.maximum(0.0, _mu_wb + _rho * gwb)
            val += inv_2rho * float(np.sum(swb * swb - _mu_wb * _mu_wb))
            gy -= swb
            gr += swb

            # 疎ペアの拡張ラグランジュ項
            if _pi.size > 0:
                dx = cx[_pi] - cx[_pj]
                dy = cy[_pi] - cy[_pj]
                d = np.hypot(dx, dy)
                gp = (cr[_pi] + cr[_pj]) - d
                sp = np.maximum(0.0, _mu_p + _rho * gp)
                val += inv_2rho * float(np.sum(sp * sp - _mu_p * _mu_p))
                act = sp > 0.0
                if np.any(act):
                    ia = _pi[act]
                    ja = _pj[act]
                    sa = sp[act]
                    da = np.maximum(d[act], 1e-12)
                    ux = dx[act] / da
                    uy = dy[act] / da
                    np.add.at(gx, ia, -sa * ux)
                    np.add.at(gy, ia, -sa * uy)
                    np.add.at(gr, ia, sa)
                    np.add.at(gx, ja, sa * ux)
                    np.add.at(gy, ja, sa * uy)
                    np.add.at(gr, ja, sa)

            grad = np.empty(3 * n, dtype=np.float64)
            grad[0::3] = gx
            grad[1::3] = gy
            grad[2::3] = gr
            return val, grad

        res = minimize(
            _obj_and_grad,
            z,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": maxiter, "maxcor": 30, "ftol": 0.0, "gtol": 1e-11},
        )
        z = res.x
        cx = z[0::3]
        cy = z[1::3]
        cr = z[2::3]

        # 双対乗数（ラグランジュ乗数推定値）の更新
        gwr = cx + cr - 0.5
        gwl = -cx + cr - 0.5
        gwt = cy + cr - 0.5
        gwb = -cy + cr - 0.5
        mu_wr = np.maximum(0.0, mu_wr + rho * gwr)
        mu_wl = np.maximum(0.0, mu_wl + rho * gwl)
        mu_wt = np.maximum(0.0, mu_wt + rho * gwt)
        mu_wb = np.maximum(0.0, mu_wb + rho * gwb)

        max_v = max(
            float(np.max(gwr)),
            float(np.max(gwl)),
            float(np.max(gwt)),
            float(np.max(gwb)),
        )
        if pi.size > 0:
            gp = (cr[pi] + cr[pj]) - np.hypot(cx[pi] - cx[pj], cy[pi] - cy[pj])
            mu_p = np.maximum(0.0, mu_p + rho * gp)
            max_v = max(max_v, float(np.max(gp)))

        # 大きく動いた後や第 1 段階完了時は近傍ペアリストを再構築して取りこぼしを防止
        max_disp = float(np.max(np.hypot(cx - ref_x, cy - ref_y)))
        if stage_idx == 0 or max_disp > 0.008:
            prev_mu_map = {
                (int(a), int(b)): float(m_val)
                for a, b, m_val in zip(pi, pj, mu_p, strict=True)
                if m_val > 0.0
            }
            pi, pj, mu_p = _build_pairs(cx, cy, cr, prev_mu_map)
            ref_x = cx.copy()
            ref_y = cy.copy()
            if pi.size > 0:
                gp_chk = (cr[pi] + cr[pj]) - np.hypot(cx[pi] - cx[pj], cy[pi] - cy[pj])
                max_v = max(max_v, float(np.max(gp_chk)))

        w_c, p_c = _extract_contacts_float(cx, cy, cr, tol=1e-6)
        if max_v < 1e-9 and (len(w_c) + len(p_c)) >= 3 * n:
            break

    x_out = z[0::3].copy()
    y_out = z[1::3].copy()
    r_out = z[2::3].copy()
    # 最終仕上げとして全 N 厳密半径 LP を解き、残存ギャップを閉じて非重複を厳密化
    r_lp = maximize_radii_lp_all_sparse(x_out, y_out, r_out, safety_margin=0.0)
    if r_lp is not None:
        r_out = r_lp
    return x_out, y_out, r_out


def optimize_local_patch_lbfgsb(
    xs: np.ndarray,
    ys: np.ndarray,
    rs: np.ndarray,
    free_indices: np.ndarray,
    *,
    penalty_weight: float = 200.0,
    maxiter: int = 120,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """局所パッチの自由円 (x, y, r) を解析勾配付きペナルティ L-BFGS-B で連続最適化する。

    Args:
        xs: 全 N 円の x 座標配列。
        ys: 全 N 円の y 座標配列。
        rs: 全 N 円の半径配列。
        free_indices: 移動・半径変更する自由円のインデックス配列。
        penalty_weight: 非重複・壁違反の2次ペナルティ係数。
        maxiter: L-BFGS-B 最大反復回数。

    Returns:
        更新後の `(xs_new, ys_new, rs_new)` タプル。
    """
    n = len(rs)
    m = len(free_indices)
    is_free = np.zeros(n, dtype=bool)
    is_free[free_indices] = True

    # パッチ境界付近の固定円のみを近傍障害物として抽出（計算量 O(M * K_near) へ圧縮）
    px_min = float(np.min(xs[free_indices] - rs[free_indices]))
    px_max = float(np.max(xs[free_indices] + rs[free_indices]))
    py_min = float(np.min(ys[free_indices] - rs[free_indices]))
    py_max = float(np.max(ys[free_indices] + rs[free_indices]))
    margin = max(4.0 * float(np.max(rs[free_indices])), 0.08)

    fixed_mask = (
        (~is_free)
        & (xs + rs >= px_min - margin)
        & (xs - rs <= px_max + margin)
        & (ys + rs >= py_min - margin)
        & (ys - rs <= py_max + margin)
    )
    near_fixed = np.flatnonzero(fixed_mask)
    fx = xs[near_fixed]
    fy = ys[near_fixed]
    fr = rs[near_fixed]

    z0 = np.empty(3 * m, dtype=np.float64)
    z0[0::3] = xs[free_indices]
    z0[1::3] = ys[free_indices]
    z0[2::3] = rs[free_indices]

    bounds: list[tuple[float, float]] = []
    for _ in range(m):
        bounds.extend(((-0.5, 0.5), (-0.5, 0.5), (1e-6, 0.49)))

    tri_i, tri_j = np.triu_indices(m, k=1)

    def _obj_and_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
        cx = z[0::3]
        cy = z[1::3]
        cr = z[2::3]

        gx = np.zeros(m, dtype=np.float64)
        gy = np.zeros(m, dtype=np.float64)
        gr = -np.ones(m, dtype=np.float64)  # 目的関数: -sum(r)
        val = -float(np.sum(cr))

        # 1. 壁ペナルティ
        vr = np.maximum(0.0, cx + cr - 0.5)
        vl = np.maximum(0.0, -cx + cr - 0.5)
        vt = np.maximum(0.0, cy + cr - 0.5)
        vb = np.maximum(0.0, -cy + cr - 0.5)
        val += penalty_weight * float(np.sum(vr * vr + vl * vl + vt * vt + vb * vb))
        tw = 2.0 * penalty_weight
        gx += tw * (vr - vl)
        gy += tw * (vt - vb)
        gr += tw * (vr + vl + vt + vb)

        # 2. 自由円同士の重複ペナルティ
        if tri_i.size > 0:
            dx = cx[tri_i] - cx[tri_j]
            dy = cy[tri_i] - cy[tri_j]
            d = np.hypot(dx, dy)
            ov = (cr[tri_i] + cr[tri_j]) - d
            active = ov > 0.0
            if np.any(active):
                ia = tri_i[active]
                ja = tri_j[active]
                ova = ov[active]
                da = np.maximum(d[active], 1e-12)
                ux = dx[active] / da
                uy = dy[active] / da
                val += penalty_weight * float(np.sum(ova * ova))
                coeff = tw * ova
                np.add.at(gx, ia, -coeff * ux)
                np.add.at(gy, ia, -coeff * uy)
                np.add.at(gr, ia, coeff)
                np.add.at(gx, ja, coeff * ux)
                np.add.at(gy, ja, coeff * uy)
                np.add.at(gr, ja, coeff)

        # 3. 自由円と近傍固定円の重複ペナルティ
        if near_fixed.size > 0:
            dx_f = cx[:, None] - fx[None, :]
            dy_f = cy[:, None] - fy[None, :]
            d_f = np.hypot(dx_f, dy_f)
            ov_f = (cr[:, None] + fr[None, :]) - d_f
            act_f = ov_f > 0.0
            if np.any(act_f):
                val += penalty_weight * float(np.sum(ov_f[act_f] ** 2))
                inv_d = np.where(act_f, 1.0 / np.maximum(d_f, 1e-12), 0.0)
                coeff_f = np.where(act_f, tw * ov_f, 0.0)
                gx -= np.sum(coeff_f * dx_f * inv_d, axis=1)
                gy -= np.sum(coeff_f * dy_f * inv_d, axis=1)
                gr += np.sum(coeff_f, axis=1)

        grad = np.empty(3 * m, dtype=np.float64)
        grad[0::3] = gx
        grad[1::3] = gy
        grad[2::3] = gr
        return val, grad

    res = minimize(
        _obj_and_grad,
        z0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": 1e-15, "gtol": 1e-12},
    )
    xs_out = xs.copy()
    ys_out = ys.copy()
    rs_out = rs.copy()
    xs_out[free_indices] = res.x[0::3]
    ys_out[free_indices] = res.x[1::3]
    rs_out[free_indices] = res.x[2::3]
    return xs_out, ys_out, rs_out


def optimize_local_patch_slsqp(
    xs: np.ndarray,
    ys: np.ndarray,
    rs: np.ndarray,
    free_indices: np.ndarray,
    *,
    maxiter: int = 80,
    ftol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """局所パッチの自由円 (x, y, r) を解析勾配付き SLSQP で最適化し 3M 接触の KKT 点へ収束させる。

    外側の固定円は動かさず、自由円 (3M 変数) のみ厳密な壁・非重複不等式制約下で Σr を最大化する。

    Args:
        xs: 全 N 円の x 座標配列。
        ys: 全 N 円の y 座標配列。
        rs: 全 N 円の半径配列。
        free_indices: 最適化する自由円のインデックス配列。
        maxiter: SLSQP 最大反復回数。
        ftol: SLSQP 収束許容誤差。

    Returns:
        `(xs_new, ys_new, rs_new, success)`。
    """
    n = len(rs)
    m = len(free_indices)
    is_free = np.zeros(n, dtype=bool)
    is_free[free_indices] = True

    px_min = float(np.min(xs[free_indices] - rs[free_indices]))
    px_max = float(np.max(xs[free_indices] + rs[free_indices]))
    py_min = float(np.min(ys[free_indices] - rs[free_indices]))
    py_max = float(np.max(ys[free_indices] + rs[free_indices]))
    margin = max(4.0 * float(np.max(rs[free_indices])), 0.08)

    fixed_mask = (
        (~is_free)
        & (xs + rs >= px_min - margin)
        & (xs - rs <= px_max + margin)
        & (ys + rs >= py_min - margin)
        & (ys - rs <= py_max + margin)
    )
    near_fixed = np.flatnonzero(fixed_mask)
    fx = xs[near_fixed]
    fy = ys[near_fixed]
    fr = rs[near_fixed]

    # 自由円-固定円ペアのうち相互作用し得る近傍ペアのみ制約リスト化
    ff_a: list[int] = []
    ff_f: list[int] = []
    r_pad = max(3.5 * float(np.max(rs[free_indices])), 0.05)
    for a in range(m):
        ia = int(free_indices[a])
        d_fix = np.hypot(fx - xs[ia], fy - ys[ia]) - (fr + rs[ia])
        hits = np.flatnonzero(d_fix < r_pad)
        for h in hits:
            ff_a.append(a)
            ff_f.append(int(h))
    ff_a_arr = np.asarray(ff_a, dtype=np.int64)
    ff_f_arr = np.asarray(ff_f, dtype=np.int64)

    tri_i, tri_j = np.triu_indices(m, k=1)
    n_wall = 4 * m
    n_pair = len(tri_i)
    n_fix = len(ff_a_arr)
    n_con = n_wall + n_pair + n_fix

    # 壁制約のヤコビアンは定数なので事前構築する
    jac_wall = np.zeros((n_wall, 3 * m), dtype=np.float64)
    for a in range(m):
        # 0.5 - x - r >= 0, 0.5 + x - r >= 0, 0.5 - y - r >= 0, 0.5 + y - r >= 0
        jac_wall[4 * a, 3 * a] = -1.0
        jac_wall[4 * a, 3 * a + 2] = -1.0
        jac_wall[4 * a + 1, 3 * a] = 1.0
        jac_wall[4 * a + 1, 3 * a + 2] = -1.0
        jac_wall[4 * a + 2, 3 * a + 1] = -1.0
        jac_wall[4 * a + 2, 3 * a + 2] = -1.0
        jac_wall[4 * a + 3, 3 * a + 1] = 1.0
        jac_wall[4 * a + 3, 3 * a + 2] = -1.0

    c_grad = np.zeros(3 * m, dtype=np.float64)
    c_grad[2::3] = -1.0

    def _obj(z: np.ndarray) -> tuple[float, np.ndarray]:
        return -float(np.sum(z[2::3])), c_grad

    def _ineq_fun(z: np.ndarray) -> np.ndarray:
        cx = z[0::3]
        cy = z[1::3]
        cr = z[2::3]
        out = np.empty(n_con, dtype=np.float64)
        out[0:n_wall:4] = 0.5 - cx - cr
        out[1:n_wall:4] = 0.5 + cx - cr
        out[2:n_wall:4] = 0.5 - cy - cr
        out[3:n_wall:4] = 0.5 + cy - cr
        if n_pair > 0:
            dx = cx[tri_i] - cx[tri_j]
            dy = cy[tri_i] - cy[tri_j]
            # 2次多項式 (dx^2 + dy^2) - (r_i + r_j)^2 >= 0（平滑かつ平方根特異点なし）
            out[n_wall : n_wall + n_pair] = dx * dx + dy * dy - (cr[tri_i] + cr[tri_j]) ** 2
        if n_fix > 0:
            dx_f = cx[ff_a_arr] - fx[ff_f_arr]
            dy_f = cy[ff_a_arr] - fy[ff_f_arr]
            out[n_wall + n_pair :] = dx_f * dx_f + dy_f * dy_f - (cr[ff_a_arr] + fr[ff_f_arr]) ** 2
        return out

    def _ineq_jac(z: np.ndarray) -> np.ndarray:
        cx = z[0::3]
        cy = z[1::3]
        cr = z[2::3]
        jac = np.zeros((n_con, 3 * m), dtype=np.float64)
        jac[:n_wall, :] = jac_wall
        if n_pair > 0:
            rows = np.arange(n_wall, n_wall + n_pair)
            dx2 = 2.0 * (cx[tri_i] - cx[tri_j])
            dy2 = 2.0 * (cy[tri_i] - cy[tri_j])
            rs2 = -2.0 * (cr[tri_i] + cr[tri_j])
            jac[rows, 3 * tri_i] = dx2
            jac[rows, 3 * tri_i + 1] = dy2
            jac[rows, 3 * tri_i + 2] = rs2
            jac[rows, 3 * tri_j] = -dx2
            jac[rows, 3 * tri_j + 1] = -dy2
            jac[rows, 3 * tri_j + 2] = rs2
        if n_fix > 0:
            rows_f = np.arange(n_wall + n_pair, n_con)
            dx2_f = 2.0 * (cx[ff_a_arr] - fx[ff_f_arr])
            dy2_f = 2.0 * (cy[ff_a_arr] - fy[ff_f_arr])
            rs2_f = -2.0 * (cr[ff_a_arr] + fr[ff_f_arr])
            jac[rows_f, 3 * ff_a_arr] = dx2_f
            jac[rows_f, 3 * ff_a_arr + 1] = dy2_f
            jac[rows_f, 3 * ff_a_arr + 2] = rs2_f
        return jac

    z0 = np.empty(3 * m, dtype=np.float64)
    z0[0::3] = xs[free_indices]
    z0[1::3] = ys[free_indices]
    z0[2::3] = rs[free_indices]

    bounds: list[tuple[float, float]] = []
    for _ in range(m):
        bounds.extend(((-0.5, 0.5), (-0.5, 0.5), (1e-6, 0.49)))

    res = minimize(
        _obj,
        z0,
        method="SLSQP",
        jac=True,
        bounds=bounds,
        constraints=[{"type": "ineq", "fun": _ineq_fun, "jac": _ineq_jac}],
        options={"maxiter": maxiter, "ftol": ftol},
    )
    xs_out = xs.copy()
    ys_out = ys.copy()
    rs_out = rs.copy()
    xs_out[free_indices] = res.x[0::3]
    ys_out[free_indices] = res.x[1::3]
    rs_out[free_indices] = res.x[2::3]
    return xs_out, ys_out, rs_out, bool(res.success)


def _polish_local_patch_to_50d(
    base_circles_50d: list[tuple[str, str, str]],
    xs_cand: np.ndarray,
    ys_cand: np.ndarray,
    rs_cand: np.ndarray,
    free_indices: np.ndarray,
    *,
    contact_tol: float = 1e-7,
) -> list[tuple[str, str, str]] | None:
    """外側固定円を 50 桁厳密値のままとし、局所パッチ M 円のみを 50 桁まで混合精度研磨する。"""
    m = len(free_indices)
    free_pos = {int(idx): pos for pos, idx in enumerate(free_indices)}
    wall_all, pair_all = _extract_contacts_float(xs_cand, ys_cand, rs_cand, tol=contact_tol)

    # 少なくとも 1 つの自由円が関与する接触方程式のみ抽出
    loc_walls = [(free_pos[i], w) for i, w in wall_all if i in free_pos]
    loc_pairs: list[tuple[int, int, bool, int]] = []
    # タプル: (free_a, other_pos_or_global_idx, other_is_free, global_j)
    for i, j in pair_all:
        in_i = i in free_pos
        in_j = j in free_pos
        if in_i and in_j:
            loc_pairs.append((free_pos[i], free_pos[j], True, j))
        elif in_i:
            loc_pairs.append((free_pos[i], j, False, j))
        elif in_j:
            loc_pairs.append((free_pos[j], i, False, i))

    n_vars = 3 * m
    m_eq = len(loc_walls) + len(loc_pairs)
    if m_eq < n_vars:
        return None

    def _build_f_jac(z_loc: np.ndarray) -> tuple[np.ndarray, sparse.csc_matrix]:
        f_v = np.empty(m_eq, dtype=np.float64)
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        eq = 0
        for a, w in loc_walls:
            xa, ya, ra = float(z_loc[3 * a]), float(z_loc[3 * a + 1]), float(z_loc[3 * a + 2])
            if w == WALL_RIGHT:
                f_v[eq] = xa + ra - 0.5
                rows.extend((eq, eq))
                cols.extend((3 * a, 3 * a + 2))
                vals.extend((1.0, 1.0))
            elif w == WALL_LEFT:
                f_v[eq] = -xa + ra - 0.5
                rows.extend((eq, eq))
                cols.extend((3 * a, 3 * a + 2))
                vals.extend((-1.0, 1.0))
            elif w == WALL_TOP:
                f_v[eq] = ya + ra - 0.5
                rows.extend((eq, eq))
                cols.extend((3 * a + 1, 3 * a + 2))
                vals.extend((1.0, 1.0))
            else:
                f_v[eq] = -ya + ra - 0.5
                rows.extend((eq, eq))
                cols.extend((3 * a + 1, 3 * a + 2))
                vals.extend((-1.0, 1.0))
            eq += 1
        for a, b, b_free, gj in loc_pairs:
            xa, ya, ra = float(z_loc[3 * a]), float(z_loc[3 * a + 1]), float(z_loc[3 * a + 2])
            if b_free:
                xb, yb, rb = float(z_loc[3 * b]), float(z_loc[3 * b + 1]), float(z_loc[3 * b + 2])
            else:
                xb, yb, rb = float(xs_cand[gj]), float(ys_cand[gj]), float(rs_cand[gj])
            dx, dy = xa - xb, ya - yb
            d = max(math.hypot(dx, dy), 1e-18)
            ux, uy = dx / d, dy / d
            f_v[eq] = (ra + rb) - d
            if b_free:
                rows.extend((eq, eq, eq, eq, eq, eq))
                cols.extend((3 * a, 3 * a + 1, 3 * a + 2, 3 * b, 3 * b + 1, 3 * b + 2))
                vals.extend((-ux, -uy, 1.0, ux, uy, 1.0))
            else:
                rows.extend((eq, eq, eq))
                cols.extend((3 * a, 3 * a + 1, 3 * a + 2))
                vals.extend((-ux, -uy, 1.0))
            eq += 1
        return f_v, sparse.csc_matrix((vals, (rows, cols)), shape=(m_eq, n_vars), dtype=np.float64)

    z = np.empty(n_vars, dtype=np.float64)
    z[0::3] = xs_cand[free_indices]
    z[1::3] = ys_cand[free_indices]
    z[2::3] = rs_cand[free_indices]

    for _ in range(12):
        f_v, jac = _build_f_jac(z)
        max_f = float(np.max(np.abs(f_v)))
        if max_f < 1e-14:
            break
        try:
            if m_eq == n_vars:
                dz = spsolve(jac, -f_v)
            else:
                jtj = (jac.T @ jac).tocsc() + sparse.eye(n_vars, format="csc") * 1e-20
                dz = spsolve(jtj, -(jac.T @ f_v))
        except Exception:  # noqa: BLE001
            return None
        if not np.all(np.isfinite(dz)):
            return None
        z_try = z + dz
        if not np.all(z_try[2::3] > 1e-10):
            return None
        z = z_try

    with mp.workdps(72):
        half = mp.mpf("0.5")
        z_mp = [mp.mpf(repr(float(v))) for v in z]
        fixed_mp = {
            gj: (
                mp.mpf(base_circles_50d[gj][0]),
                mp.mpf(base_circles_50d[gj][1]),
                mp.mpf(base_circles_50d[gj][2]),
            )
            for _, _, b_free, gj in loc_pairs
            if not b_free
        }
        _, jac_f64 = _build_f_jac(z)
        try:
            if m_eq == n_vars:
                lu = splu(jac_f64)
                jt_f64 = None
            else:
                jt_f64 = jac_f64.T.tocsc()
                lu = splu((jt_f64 @ jac_f64).tocsc() + sparse.eye(n_vars, format="csc") * 1e-26)
        except Exception:  # noqa: BLE001
            return None

        def _res_mp() -> list[mp.mpf]:
            out_r: list[mp.mpf] = []
            for a, w in loc_walls:
                xa, ya, ra = z_mp[3 * a], z_mp[3 * a + 1], z_mp[3 * a + 2]
                if w == WALL_RIGHT:
                    out_r.append(xa + ra - half)
                elif w == WALL_LEFT:
                    out_r.append(-xa + ra - half)
                elif w == WALL_TOP:
                    out_r.append(ya + ra - half)
                else:
                    out_r.append(-ya + ra - half)
            for a, b, b_free, gj in loc_pairs:
                xa, ya, ra = z_mp[3 * a], z_mp[3 * a + 1], z_mp[3 * a + 2]
                if b_free:
                    xb, yb, rb = z_mp[3 * b], z_mp[3 * b + 1], z_mp[3 * b + 2]
                else:
                    xb, yb, rb = fixed_mp[gj]
                out_r.append((ra + rb) - mp.hypot(xa - xb, ya - yb))
            return out_r

        for _ in range(12):
            f_mp = _res_mp()
            max_abs = max(abs(v) for v in f_mp)
            if float(max_abs) < 1e-52 or float(max_abs) == 0.0:
                break
            inv_s = mp.mpf(1) / max_abs
            f_sc = np.fromiter((float(v * inv_s) for v in f_mp), dtype=np.float64, count=m_eq)
            dz_sc = lu.solve(-f_sc) if jt_f64 is None else lu.solve(-(jt_f64 @ f_sc))
            if not np.all(np.isfinite(dz_sc)):
                return None
            for idx in range(n_vars):
                z_mp[idx] += max_abs * mp.mpf(repr(float(dz_sc[idx])))

        f_end = _res_mp()
        if float(max(abs(v) for v in f_end)) > 1e-25:
            return None

        out_50d = list(base_circles_50d)
        q50 = Decimal("1e-50")
        with localcontext() as ctx:
            ctx.prec = 80
            for a, gi in enumerate(free_indices):
                xd = Decimal(mp.nstr(z_mp[3 * a], 60)).quantize(q50)
                yd = Decimal(mp.nstr(z_mp[3 * a + 1], 60)).quantize(q50)
                rd = Decimal(mp.nstr(z_mp[3 * a + 2], 60)).quantize(q50)
                out_50d[int(gi)] = (f"{xd:.50f}", f"{yd:.50f}", f"{rd:.50f}")
        return out_50d


def polish_and_verify_50d(
    xs: np.ndarray,
    ys: np.ndarray,
    rs: np.ndarray,
    *,
    base_circles_50d: list[tuple[str, str, str]] | None = None,
    free_indices: np.ndarray | None = None,
    contact_tols: tuple[float, ...] = (1e-8, 1e-7, 1e-6),
) -> tuple[
    list[tuple[str, str, str]] | None,
    list[tuple[str, str, str]] | None,
    VerificationReport | None,
    MpmathVerificationReport | None,
    bool,
    str,
]:
    """連続最適化後の候補配置を 50 桁研磨し、切り捨て縮小版 (a′) の無縮小・許容ゼロ検査＋>=3N接触を確認する。

    Returns:
        `(circles_a_50d, circles_a_prime_50d, rep_a_prime_f, rep_a_prime_m, impl_agree, status)`。
    """
    n = len(rs)
    for tol in contact_tols:
        circles_50d: list[tuple[str, str, str]] | None = None
        tag = ""
        # まず全体 3N 接触グラフでの 50 桁研磨を試み、未達なら外側固定の局所 3M 研磨を試す
        wall_c, pair_c = _extract_contacts_float(xs, ys, rs, tol=tol)
        if len(wall_c) + len(pair_c) >= 3 * n:
            circles_50d, _, st = _polish_contact_graph_to_50d(xs, ys, rs, wall_c, pair_c)
            tag = f"global:{st}"
        if circles_50d is None and base_circles_50d is not None and free_indices is not None:
            circles_50d = _polish_local_patch_to_50d(
                base_circles_50d, xs, ys, rs, free_indices, contact_tol=tol
            )
            tag = "local_patch"
        if circles_50d is None:
            continue
        # 成果物 (a′): r' = floor_50d(r * (1 - 1e-12)) を書き出し、無縮小・許容ゼロで独立 2 実装検査
        circles_a_prime = make_shrunk_artifact_a_prime(circles_50d)
        rep_f = verify_circles_fractions(circles_a_prime, brute_force=False)
        rep_m = verify_circles_mpmath(circles_a_prime, brute_force=False)
        agree = _reports_agree(rep_f, rep_m)
        if agree and rep_f.pass_unshrunk_zero_tol and rep_f.meets_3n_contacts:
            return (
                circles_50d,
                circles_a_prime,
                rep_f,
                rep_m,
                agree,
                f"tier1_aprime_ok(tol={tol:.0e},{tag})",
            )
    return None, None, None, None, False, "polish_or_verify_failed"


def run_arm0_prime_for_row(
    n: int,
    parent_circles_str: list[tuple[str, str, str]],
    record_sum_n_str: str,
    parent_sum_str: str,
    *,
    seed: int,
    time_budget_sec: float = 60.0,
) -> Arm0PrimeResult:
    """Arm0′（固定パイプライン＋乱数再スタート）を指定計算予算いっぱいまで実行する。

    Args:
        n: 対象行数 N（親配置は N-1 円）。
        parent_circles_str: 親 N-1 配置の `(x, y, r)` 文字列タプル列。
        record_sum_n_str: 現行 Packomania 表の S(N) 文字列。
        parent_sum_str: 親 Packomania 表の S(N-1) 文字列。
        seed: 乱数再スタート用の固定シード。
        time_budget_sec: 1 行あたり計算予算（秒）。

    Returns:
        `Arm0PrimeResult`。
    """
    t0 = time.perf_counter()
    parent_n = n - 1
    rng = np.random.default_rng(seed)

    # 反復 0: 決定論的 Arm0 により初期 Tier 1 解およびスケール基準 r_gap(N) を確定
    base = run_arm0_for_row(
        n=n,
        parent_circles_str=parent_circles_str,
        record_sum_n_str=record_sum_n_str,
        parent_sum_str=parent_sum_str,
        time_budget_sec=min(time_budget_sec, 120.0),
    )
    if (
        not base.achieved_tier1_and_3n
        or base.high_prec_circles_50d is None
        or base.rounded_circles_12d is None
        or base.report_50d_fractions is None
        or base.report_50d_mpmath is None
        or base.inserted_circle_50d is None
        or base.sum_r_50d_shrunk is None
    ):
        raise RuntimeError(f"N={n}: 初期 Arm0 が Tier 1 + 3N に到達しませんでした ({base.stop_reason})。")

    static_r_gap_str = base.inserted_circle_50d[2]
    static_r_gap_f = float(static_r_gap_str)

    # 反復 0 の成果物 (a′) を生成し、無縮小・許容ゼロ検査＋縮小後接触数 >= 3N を独立 2 実装で確認
    base_a_prime = make_shrunk_artifact_a_prime(base.high_prec_circles_50d)
    base_ap_f = verify_circles_fractions(base_a_prime, brute_force=False)
    base_ap_m = verify_circles_mpmath(base_a_prime, brute_force=False)
    if not (
        _reports_agree(base_ap_f, base_ap_m)
        and base_ap_f.pass_unshrunk_zero_tol
        and base_ap_f.meets_3n_contacts
    ):
        raise RuntimeError(f"N={n}: 初期 Arm0 の (a′) 無縮小ゼロ許容検査が不合格でした。")

    # 主張値は (a′) の無縮小厳密和 (= S_shrunk) に統一
    static_sum_shrunk_str = base_ap_f.sum_radii_unshrunk_40d
    static_sum_shrunk_dec = Decimal(static_sum_shrunk_str)

    static_50d = list(base.high_prec_circles_50d)
    best_50d = base.high_prec_circles_50d
    best_a_prime = base_a_prime
    best_12d = base.rounded_circles_12d
    best_rep_ap_f = base_ap_f
    best_rep_ap_m = base_ap_m
    best_sum_sh_dec = static_sum_shrunk_dec
    best_source = "iter0_static_arm0"

    p_xs = np.array([float(c[0]) for c in parent_circles_str], dtype=np.float64)
    p_ys = np.array([float(c[1]) for c in parent_circles_str], dtype=np.float64)
    p_rs = np.array([float(c[2]) for c in parent_circles_str], dtype=np.float64)
    voids = enumerate_apollonian_voids(p_xs, p_ys, p_rs)
    top_voids = voids[: min(8, len(voids))]

    # 固定スケジュールによる乱数再スタート（予算消化まで継続）
    restarts = 0
    tier1_hits = 1
    restart_logs: list[dict[str, Any]] = []

    while (time.perf_counter() - t0) < time_budget_sec:
        restarts += 1
        t_r0 = time.perf_counter()

        # 偶数回は現在最良解（50 桁解）から局所摂動、奇数回は上位空隙（親の 50 桁版）から新規局所緩和
        if restarts % 2 == 1 and len(top_voids) > 0:
            v_idx = int(rng.integers(0, len(top_voids)))
            v = top_voids[v_idx]
            xs = np.array([float(c[0]) for c in static_50d[:parent_n]] + [v.x], dtype=np.float64)
            ys = np.array([float(c[1]) for c in static_50d[:parent_n]] + [v.y], dtype=np.float64)
            rs = np.array([float(c[2]) for c in static_50d[:parent_n]] + [v.r], dtype=np.float64)
            center_idx = parent_n
            init_mode = f"void_{v_idx}"
        else:
            xs = np.array([float(c[0]) for c in best_50d], dtype=np.float64)
            ys = np.array([float(c[1]) for c in best_50d], dtype=np.float64)
            rs = np.array([float(c[2]) for c in best_50d], dtype=np.float64)
            if restarts % 4 == 0:
                small_pool = np.argsort(rs)[: min(10, n)]
                center_idx = int(rng.choice(small_pool))
            else:
                center_idx = parent_n
            init_mode = f"incumbent_c{center_idx}"

        patch_size = int(rng.choice([10, 15, 22]))
        free_idx = select_local_patch(xs, ys, center_idx, patch_size)

        # 局所パッチの中心へ乱数摂動を付与
        sigma = float(rng.uniform(0.05, 0.30)) * max(static_r_gap_f, 1e-4)
        xs[free_idx] = np.clip(xs[free_idx] + rng.normal(0.0, sigma, size=len(free_idx)), -0.499, 0.499)
        ys[free_idx] = np.clip(ys[free_idx] + rng.normal(0.0, sigma, size=len(free_idx)), -0.499, 0.499)

        # 固定連続最適化パイプライン:
        # 局所ペナルティ L-BFGS-B -> 局所 HiGHS LP -> 局所 SLSQP -> 全 N 疎緩和＋全 N 半径 LP で >= 3N 接触回復
        xs, ys, rs = optimize_local_patch_lbfgsb(
            xs, ys, rs, free_idx, penalty_weight=120.0, maxiter=80
        )
        rs_lp = maximize_radii_lp(xs, ys, rs, free_idx, safety_margin=1e-9)
        if rs_lp is not None:
            rs = rs_lp
        if (time.perf_counter() - t0) >= time_budget_sec:
            break
        xs, ys, rs, _ = optimize_local_patch_slsqp(xs, ys, rs, free_idx, maxiter=90, ftol=1e-12)
        if (time.perf_counter() - t0) >= time_budget_sec:
            break
        xs, ys, rs = relax_all_circles_sparse_alm(
            xs, ys, rs, deadline=t0 + time_budget_sec
        )

        if (time.perf_counter() - t0) >= time_budget_sec:
            break

        # 全 N 緩和後の配置を 50 桁研磨し、(a′) の無縮小・許容ゼロ検査＋>=3N接触を独立 2 実装で検証
        cand_50d, cand_ap, rep_f, rep_m, agree, status = polish_and_verify_50d(xs, ys, rs)
        improved = False
        cand_sum_sh_str = ""
        if (
            cand_50d is not None
            and cand_ap is not None
            and rep_f is not None
            and rep_m is not None
            and agree
        ):
            tier1_hits += 1
            cand_sum_sh_str = rep_f.sum_radii_unshrunk_40d
            cand_sum_sh_dec = Decimal(cand_sum_sh_str)
            if cand_sum_sh_dec > best_sum_sh_dec:
                best_50d = cand_50d
                best_a_prime = cand_ap
                best_12d = round_to_12d_tier2_format(cand_50d)
                best_rep_ap_f = rep_f
                best_rep_ap_m = rep_m
                best_sum_sh_dec = cand_sum_sh_dec
                best_source = f"restart_{restarts}_{init_mode}_m{patch_size}"
                improved = True

        restart_logs.append(
            {
                "restart": restarts,
                "init_mode": init_mode,
                "patch_size": patch_size,
                "sigma": round(sigma, 8),
                "status": status,
                "improved": improved,
                "cand_sum_shrunk": cand_sum_sh_str,
                "elapsed_restart_sec": round(time.perf_counter() - t_r0, 4),
            }
        )

    # 最終最良解の 12 桁丸め版 (b) を独立 2 実装で検証
    rep_12_f = verify_circles_fractions(best_12d, brute_force=False)
    rep_12_m = verify_circles_mpmath(best_12d, brute_force=False)
    agree_12 = _reports_agree(rep_12_f, rep_12_m)

    with localcontext() as ctx:
        ctx.prec = 80
        gain_over_static = best_sum_sh_dec - static_sum_shrunk_dec
        sum_12_dec = Decimal(rep_12_f.sum_radii_unshrunk_40d)
        best_unshrunk_a_sum = sum((Decimal(c[2]) for c in best_50d), Decimal(0))

    _ = ALL_WALLS  # 共通定数の明示参照
    return Arm0PrimeResult(
        n=n,
        parent_n=parent_n,
        seed=seed,
        time_budget_sec=time_budget_sec,
        elapsed_sec=round(time.perf_counter() - t0, 4),
        restarts_completed=restarts,
        verified_tier1_hits=tier1_hits,
        static_arm0_r_gap=static_r_gap_str,
        static_arm0_sum_shrunk=static_sum_shrunk_str,
        best_sum_shrunk_40d=best_rep_ap_f.sum_radii_unshrunk_40d,
        best_sum_unshrunk_40d=f"{best_unshrunk_a_sum:.40f}",
        best_gain_over_static_arm0=f"{gain_over_static:.15f}",
        best_contacts_50d=best_rep_ap_f.contacts_lt_3e12,
        best_tier1_pass=best_rep_ap_f.pass_unshrunk_zero_tol,
        best_tier2_12d_pass=rep_12_f.pass_tier2_empirical,
        best_sum_12d=f"{sum_12_dec:.12f}",
        best_impl_agree_50d=_reports_agree(best_rep_ap_f, best_rep_ap_m),
        best_impl_agree_12d=agree_12,
        best_source=best_source,
        best_high_prec_50d=best_50d,
        best_shrunk_a_prime_50d=best_a_prime,
        best_rounded_12d=best_12d,
        best_report_a_prime_f=best_rep_ap_f,
        best_report_a_prime_m=best_rep_ap_m,
        restart_logs=restart_logs,
    )
