"""G3 Arm1（Gemini 提案変種）探索モジュール（dev 8 行探索用・ハッシュ連鎖台帳統合）。

事前登録計画 (`docs/preregistration.md`) に従い、Arm0′ の共通部品に加えて
新しい部品（KKT 誘導パッチ選択、1 自由度機構追跡、大円の 1→2 分裂［Mitosis］、
小円除去＋大円分裂［Mitosis-Apoptosis］、2 段階高速スクリーニング等）を実装する。

禁止事項順守:
    - `dev_only_guard=True`（デフォルト）では `assert_dev_only(n)` により `eval` 15 行で即例外送出。
    - 凍結済みファイル（`verifier_*.py`, `arm0_solver.py`, `arm0_prime_solver.py`, `claim_ledger.py`）は
      読取専用インポートのみ行い一切変更しない。
    - すべての Arm1 候補は、独立 2 実装検証器（`fractions` / `mpmath`）を呼ぶ**前**に
      `logs/arm1_claims_chain.jsonl` へ予想をハッシュ連鎖記録し、検証直後に実判定を記録する。
    - 2 実装の判定が不一致になった場合は即座に `VerifierDisagreementError` を送出して停止する。
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import linprog, minimize
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from src.arm0_prime_solver import (
    make_shrunk_artifact_a_prime,
    maximize_radii_lp,
    maximize_radii_lp_all_sparse,
    optimize_local_patch_lbfgsb,
    optimize_local_patch_slsqp,
    relax_all_circles_sparse_alm,
    select_local_patch,
)
from src.arm0_solver import (
    _extract_contacts_float,
    _polish_contact_graph_to_50d,
    _reports_agree,
    enumerate_apollonian_voids,
    round_to_12d_tier2_format,
    run_arm0_for_row,
)
from src.claim_ledger import append_post_verify_verdict, append_pre_verify_claim
from src.kkt_diagnostics import assert_dev_only, build_active_constraint_matrix
from src.verifier_fractions import VerificationReport, verify_circles_fractions
from src.verifier_mpmath import MpmathVerificationReport, verify_circles_mpmath


class VerifierDisagreementError(RuntimeError):
    """独立 2 実装検証器（fractions / mpmath）の判定不一致時に即停止するための例外。"""


@dataclass(frozen=True)
class Arm1Result:
    """Arm1 単一変種・単一行の実行結果。"""

    variant_id: str
    n: int
    parent_n: int
    seed: int
    time_budget_sec: float
    elapsed_sec: float
    attempts_total: int
    claims_logged: int
    claims_passed_tier1_3n: int
    claims_passed_tier2_12d: int
    static_arm0_r_gap: str
    static_arm0_sum_shrunk: str
    best_sum_shrunk_40d: str
    best_gain_over_static_arm0: str
    best_contacts_a_prime: int
    best_tier1_a_prime_pass: bool
    best_tier2_12d_pass: bool
    best_impl_agree_a_prime: bool
    best_impl_agree_12d: bool
    best_source: str
    best_high_prec_50d: list[tuple[str, str, str]]
    best_shrunk_a_prime_50d: list[tuple[str, str, str]]
    best_rounded_12d: list[tuple[str, str, str]]
    attempt_logs: list[dict[str, Any]]


def _canonical_circles_sha256(circles: list[tuple[str, str, str]]) -> str:
    """配置文字列リストの正規表現に対する SHA-256 を返す。"""
    h = hashlib.sha256()
    for idx, (xs, ys, rs) in enumerate(circles, start=1):
        h.update(f"{idx} {xs} {ys} {rs}\n".encode("ascii"))
    return h.hexdigest()


def _fast_float_preflight(
    circles_ap: list[tuple[str, str, str]],
) -> tuple[str, bool, bool, int]:
    """検証器を呼ぶ前の高速 float64 自己評価（claim_ledger 事前予想用）。

    Returns:
        `(claimed_sum_r_40d, est_zero_tol_ok, est_contacts_ge_3n, est_contacts)`。
    """
    n = len(circles_ap)
    xs = np.array([float(c[0]) for c in circles_ap], dtype=np.float64)
    ys = np.array([float(c[1]) for c in circles_ap], dtype=np.float64)
    rs = np.array([float(c[2]) for c in circles_ap], dtype=np.float64)
    with localcontext() as ctx:
        ctx.prec = 60
        s_dec = sum((Decimal(c[2]) for c in circles_ap), Decimal(0))
        sum_str = f"{s_dec:.40f}"

    max_wv = float(np.max(np.maximum(np.abs(xs) + rs - 0.5, np.abs(ys) + rs - 0.5)))
    pts = np.column_stack((xs, ys))
    tree = cKDTree(pts)
    pairs = tree.query_pairs(r=2.0 * float(np.max(rs)) + 1e-6, output_type="ndarray")
    max_pv = -10.0
    if pairs.size > 0:
        pi = pairs[:, 0]
        pj = pairs[:, 1]
        d = np.hypot(xs[pi] - xs[pj], ys[pi] - ys[pj])
        max_pv = float(np.max((rs[pi] + rs[pj]) - d))

    w_c, p_c = _extract_contacts_float(xs, ys, rs, tol=3e-12)
    n_c = len(w_c) + len(p_c)
    # float64 では 1e-15 程度の丸め誤差があるため、事前予想は 1e-14 未満なら合格見込みとする
    est_ok = bool(np.all(rs > 0.0) and max_wv <= 1e-14 and max_pv <= 1e-14)
    return sum_str, est_ok, (n_c >= 3 * n), n_c


def polish_50d_and_make_a_prime_no_verify(
    xs: np.ndarray,
    ys: np.ndarray,
    rs: np.ndarray,
    *,
    contact_tols: tuple[float, ...] = (1e-8, 1e-7, 1e-6),
) -> tuple[list[tuple[str, str, str]] | None, list[tuple[str, str, str]] | None, str]:
    """独立検証器を呼ばずに全体 50 桁接触研磨と (a′) 生成のみを行う。"""
    n = len(rs)
    for tol in contact_tols:
        wall_c, pair_c = _extract_contacts_float(xs, ys, rs, tol=tol)
        if len(wall_c) + len(pair_c) < 3 * n:
            continue
        circles_50d, _, st = _polish_contact_graph_to_50d(xs, ys, rs, wall_c, pair_c)
        if circles_50d is not None:
            circles_ap = make_shrunk_artifact_a_prime(circles_50d)
            return circles_50d, circles_ap, f"polished(tol={tol:.0e},{st})"
    return None, None, "polish_failed"


def relax_sparse_alm_schedule(
    xs: np.ndarray,
    ys: np.ndarray,
    rs: np.ndarray,
    schedule: tuple[tuple[float, int], ...],
    *,
    deadline: float | None = None,
    maxcor: int = 30,
    run_final_lp: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """指定スケジュールで全 N 疎拡張ラグランジュ L-BFGS-B（＋任意で全 N 疎 LP）を実行する。"""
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
    pi, pj, mu_p = _build_pairs(xs, ys, rs, {})
    ref_x = xs.copy()
    ref_y = ys.copy()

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
            options={"maxiter": maxiter, "maxcor": maxcor, "ftol": 0.0, "gtol": 1e-11},
        )
        z = res.x
        cx, cy, cr = z[0::3], z[1::3], z[2::3]
        gwr = cx + cr - 0.5
        gwl = -cx + cr - 0.5
        gwt = cy + cr - 0.5
        gwb = -cy + cr - 0.5
        mu_wr = np.maximum(0.0, mu_wr + rho * gwr)
        mu_wl = np.maximum(0.0, mu_wl + rho * gwl)
        mu_wt = np.maximum(0.0, mu_wt + rho * gwt)
        mu_wb = np.maximum(0.0, mu_wb + rho * gwb)
        max_v = max(float(np.max(gwr)), float(np.max(gwl)), float(np.max(gwt)), float(np.max(gwb)))
        if pi.size > 0:
            gp = (cr[pi] + cr[pj]) - np.hypot(cx[pi] - cx[pj], cy[pi] - cy[pj])
            mu_p = np.maximum(0.0, mu_p + rho * gp)
            max_v = max(max_v, float(np.max(gp)))

        max_disp = float(np.max(np.hypot(cx - ref_x, cy - ref_y)))
        if stage_idx == 0 or max_disp > 0.008:
            prev_mu_map = {
                (int(a), int(b)): float(mv)
                for a, b, mv in zip(pi, pj, mu_p, strict=True)
                if mv > 0.0
            }
            pi, pj, mu_p = _build_pairs(cx, cy, cr, prev_mu_map)
            ref_x = cx.copy()
            ref_y = cy.copy()
            if pi.size > 0:
                gp_chk = (cr[pi] + cr[pj]) - np.hypot(cx[pi] - cx[pj], cy[pi] - cy[pj])
                max_v = max(max_v, float(np.max(gp_chk)))

        if run_final_lp:
            w_c, p_c = _extract_contacts_float(cx, cy, cr, tol=1e-6)
            if max_v < 1e-9 and (len(w_c) + len(p_c)) >= 3 * n:
                break

    x_out = z[0::3].copy()
    y_out = z[1::3].copy()
    r_out = z[2::3].copy()
    if run_final_lp:
        r_lp = maximize_radii_lp_all_sparse(x_out, y_out, r_out, safety_margin=0.0)
        if r_lp is not None:
            r_out = r_lp
    return x_out, y_out, r_out


def _fast_kkt_multipliers(
    xs: np.ndarray,
    ys: np.ndarray,
    rs: np.ndarray,
    contact_tol: float = 1e-7,
) -> tuple[np.ndarray | None, list[Any], Any]:
    """正方活性制約系 A λ = ∇f を疎 LU で高速に解き (λ, specs, A) を返す。"""
    n = len(rs)
    a_mat, grad_f, specs = build_active_constraint_matrix(xs, ys, rs, contact_tol=contact_tol)
    if a_mat.shape[1] != 3 * n:
        return None, specs, a_mat
    try:
        lam = spsolve(a_mat, grad_f)
    except Exception:  # noqa: BLE001
        return None, specs, a_mat
    if not np.all(np.isfinite(lam)):
        return None, specs, a_mat
    return lam, specs, a_mat


def _split_one_circle_into_two(
    xs: np.ndarray,
    ys: np.ndarray,
    rs: np.ndarray,
    big_idx: int,
    theta: float,
    *,
    drop_idx: int | None = None,
    offset_ratio: float = 0.46,
    radius_ratio: float = 0.54,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """円 `big_idx` を角度 `theta` 方向へ 2 円へ分裂させる（`drop_idx` 指定時は同時除去して N 不変）。"""
    xb = float(xs[big_idx])
    yb = float(ys[big_idx])
    rb = float(rs[big_idx])
    # 壁近傍の大円は壁に沿う方向へ自動補正して壁はみ出しを抑える
    if (0.5 - abs(xb) - rb) < 1e-3 and abs(math.cos(theta)) > 0.7:
        theta = math.pi / 2.0
    elif (0.5 - abs(yb) - rb) < 1e-3 and abs(math.sin(theta)) > 0.7:
        theta = 0.0

    off = offset_ratio * rb
    r_d = radius_ratio * rb
    dx = off * math.cos(theta)
    dy = off * math.sin(theta)
    x1 = min(0.5 - r_d, max(-0.5 + r_d, xb + dx))
    y1 = min(0.5 - r_d, max(-0.5 + r_d, yb + dy))
    x2 = min(0.5 - r_d, max(-0.5 + r_d, xb - dx))
    y2 = min(0.5 - r_d, max(-0.5 + r_d, yb - dy))

    if drop_idx is None:
        # 親 N-1 → N: big_idx を 1 番目の娘円に置換し、2 番目の娘円を末尾へ追加
        xn = np.append(xs.copy(), x2)
        yn = np.append(ys.copy(), y2)
        rn = np.append(rs.copy(), r_d)
        xn[big_idx] = x1
        yn[big_idx] = y1
        rn[big_idx] = r_d
        return xn, yn, rn

    # N → N（Mitosis-Apoptosis）: big_idx と drop_idx を 2 娘円で置き換える
    xn = xs.copy()
    yn = ys.copy()
    rn = rs.copy()
    xn[big_idx] = x1
    yn[big_idx] = y1
    rn[big_idx] = r_d
    xn[drop_idx] = x2
    yn[drop_idx] = y2
    rn[drop_idx] = r_d
    return xn, yn, rn


def _step_along_1dof_mechanism(
    xs: np.ndarray,
    ys: np.ndarray,
    rs: np.ndarray,
    a_mat: Any,
    release_col: int,
    *,
    step_scale: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """活性制約 1 本を外した 1 自由度機構 v（A^T v = -e_release）に沿って安全距離だけ前進する。"""
    n = len(rs)
    m = a_mat.shape[1]
    if m != 3 * n or release_col < 0 or release_col >= m:
        return None
    rhs = np.zeros(m, dtype=np.float64)
    rhs[release_col] = -1.0
    try:
        v = spsolve(a_mat.T.tocsc(), rhs)
    except Exception:  # noqa: BLE001
        return None
    if not np.all(np.isfinite(v)):
        return None
    # 目的関数 Σr が増加する向きか確認（負乗数なら常に > 0、正乗数のエッジフリップ時は符号調整）
    dr_sum = float(np.sum(v[2::3]))
    if abs(dr_sum) < 1e-12:
        return None
    v_norm = float(np.max(np.abs(v)))
    if v_norm < 1e-15:
        return None
    v_unit = v / v_norm
    # 最小半径の一定比率で前進（新接触の閉鎖を狙いつつ大崩壊を避ける）
    alpha = step_scale * max(float(np.min(rs)), 1e-3)
    xn = np.clip(xs + alpha * v_unit[0::3], -0.499, 0.499)
    yn = np.clip(ys + alpha * v_unit[1::3], -0.499, 0.499)
    rn = np.maximum(rs + alpha * v_unit[2::3], 1e-5)
    return xn, yn, rn


def _step_along_2dof_mechanism(
    xs: np.ndarray,
    ys: np.ndarray,
    rs: np.ndarray,
    a_mat: Any,
    col1: int,
    col2: int,
    *,
    step_scale: float = 0.55,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """最弱の 2 接触を同時開放した協調機構 v（A^T v = -e_col1 - e_col2）に沿って前進する。"""
    n = len(rs)
    m = a_mat.shape[1]
    if m != 3 * n or col1 == col2 or not (0 <= col1 < m and 0 <= col2 < m):
        return None
    rhs = np.zeros(m, dtype=np.float64)
    rhs[col1] = -1.0
    rhs[col2] = -1.0
    try:
        v = spsolve(a_mat.T.tocsc(), rhs)
    except Exception:  # noqa: BLE001
        return None
    if not np.all(np.isfinite(v)):
        return None
    v_norm = float(np.max(np.abs(v)))
    if v_norm < 1e-15:
        return None
    v_unit = v / v_norm
    alpha = step_scale * max(float(np.min(rs)), 1e-3)
    xn = np.clip(xs + alpha * v_unit[0::3], -0.499, 0.499)
    yn = np.clip(ys + alpha * v_unit[1::3], -0.499, 0.499)
    rn = np.maximum(rs + alpha * v_unit[2::3], 1e-5)
    return xn, yn, rn


def ccp_slp_finish(
    xs: np.ndarray,
    ys: np.ndarray,
    rs: np.ndarray,
    *,
    max_iters: int = 6,
    init_box: float = 5.0e-4,
    deadline: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """厳密内近似・逐次線形計画（CCP-SLP / HiGHS）により 3N 接触 KKT 頂点へ高速収束させる。

    ユークリッド距離 ||c_i - c_j|| の凸性により一次線形化は厳密な非重複内近似となるため、
    各反復は厳密実行可能かつ単調に Σr を増加させ、単体法頂点で >= 3N 接触を回復する。
    """
    n = len(rs)
    if n < 3:
        return xs.copy(), ys.copy(), rs.copy()
    cx = xs.copy()
    cy = ys.copy()
    cr = rs.copy()
    r0 = maximize_radii_lp_all_sparse(cx, cy, cr, safety_margin=0.0)
    if r0 is not None:
        cr = r0

    box = init_box
    c_obj = np.zeros(3 * n, dtype=np.float64)
    c_obj[2::3] = -1.0
    idx = np.arange(n, dtype=np.int64)
    w_r = np.repeat(np.arange(4 * n, dtype=np.int64), 2)
    w_c = np.empty(8 * n, dtype=np.int64)
    w_v = np.empty(8 * n, dtype=np.float64)
    w_c[0 : 2 * n : 2] = 3 * idx
    w_c[1 : 2 * n : 2] = 3 * idx + 2
    w_v[0 : 2 * n : 2] = 1.0
    w_v[1 : 2 * n : 2] = 1.0
    w_c[2 * n : 4 * n : 2] = 3 * idx
    w_c[2 * n + 1 : 4 * n : 2] = 3 * idx + 2
    w_v[2 * n : 4 * n : 2] = -1.0
    w_v[2 * n + 1 : 4 * n : 2] = 1.0
    w_c[4 * n : 6 * n : 2] = 3 * idx + 1
    w_c[4 * n + 1 : 6 * n : 2] = 3 * idx + 2
    w_v[4 * n : 6 * n : 2] = 1.0
    w_v[4 * n + 1 : 6 * n : 2] = 1.0
    w_c[6 * n : 8 * n : 2] = 3 * idx + 1
    w_c[6 * n + 1 : 8 * n : 2] = 3 * idx + 2
    w_v[6 * n : 8 * n : 2] = -1.0
    w_v[6 * n + 1 : 8 * n : 2] = 1.0

    for _ in range(max_iters):
        if deadline is not None and time.perf_counter() >= deadline:
            break
        pts = np.column_stack((cx, cy))
        tree = cKDTree(pts)
        q_rad = min(1.5, 2.0 * float(np.max(cr)) + 3.0 * box + 5.0e-4)
        pairs = tree.query_pairs(r=q_rad, output_type="ndarray")
        w_rhs = np.concatenate([0.5 - cx - cr, 0.5 + cx - cr, 0.5 - cy - cr, 0.5 + cy - cr])

        if pairs.size > 0:
            pi = pairs[:, 0]
            pj = pairs[:, 1]
            dx = cx[pi] - cx[pj]
            dy = cy[pi] - cy[pj]
            d = np.hypot(dx, dy)
            gap = d - (cr[pi] + cr[pj])
            keep = (d > 1e-12) & (gap < (3.0 * box + 5.0e-5))
            pi, pj, dx, dy, d, gap = (
                pi[keep],
                pj[keep],
                dx[keep],
                dy[keep],
                d[keep],
                gap[keep],
            )
            mp_cnt = len(pi)
            if mp_cnt > 0:
                ux = dx / d
                uy = dy / d
                p_r = np.repeat(np.arange(4 * n, 4 * n + mp_cnt, dtype=np.int64), 6)
                p_c = np.empty(6 * mp_cnt, dtype=np.int64)
                p_v = np.empty(6 * mp_cnt, dtype=np.float64)
                p_c[0::6] = 3 * pi
                p_c[1::6] = 3 * pi + 1
                p_c[2::6] = 3 * pi + 2
                p_c[3::6] = 3 * pj
                p_c[4::6] = 3 * pj + 1
                p_c[5::6] = 3 * pj + 2
                p_v[0::6] = -ux
                p_v[1::6] = -uy
                p_v[2::6] = 1.0
                p_v[3::6] = ux
                p_v[4::6] = uy
                p_v[5::6] = 1.0
                a_ub = sparse.csc_matrix(
                    (
                        np.concatenate([w_v, p_v]),
                        (np.concatenate([w_r, p_r]), np.concatenate([w_c, p_c])),
                    ),
                    shape=(4 * n + mp_cnt, 3 * n),
                    dtype=np.float64,
                )
                all_rhs = np.concatenate([w_rhs, gap])
            else:
                a_ub = sparse.csc_matrix((w_v, (w_r, w_c)), shape=(4 * n, 3 * n), dtype=np.float64)
                all_rhs = w_rhs
        else:
            a_ub = sparse.csc_matrix((w_v, (w_r, w_c)), shape=(4 * n, 3 * n), dtype=np.float64)
            all_rhs = w_rhs

        lb = np.empty(3 * n, dtype=np.float64)
        ub = np.empty(3 * n, dtype=np.float64)
        lb[0::3] = -box
        ub[0::3] = box
        lb[1::3] = -box
        ub[1::3] = box
        lb[2::3] = np.maximum(-box, 1e-6 - cr)
        ub[2::3] = box
        res = linprog(c_obj, A_ub=a_ub, b_ub=all_rhs, bounds=list(zip(lb, ub, strict=True)), method="highs")
        if not res.success or res.x is None:
            box *= 0.5
            continue
        dz = res.x
        cx += dz[0::3]
        cy += dz[1::3]
        cr += dz[2::3]
        gain = float(np.sum(dz[2::3]))
        max_step = float(np.max(np.abs(dz)))
        if max_step < 0.3 * box and box > 2.0e-5:
            box = max(2.0e-5, max_step * 2.0)
        if gain < 1e-13 and max_step < 1e-9:
            break
    return cx, cy, cr


def _select_local_apop_mito_pair(
    xs: np.ndarray,
    ys: np.ndarray,
    rs: np.ndarray,
    rng: np.random.Generator,
    *,
    max_dist: float = 0.20,
) -> tuple[int, int]:
    """近傍距離内で Jensen 利得 (0.414 * r_big - r_small) が高い (小円, 大円) ペアを選ぶ。"""
    n = len(rs)
    small_pool = np.argsort(rs)[: min(15, n)]
    candidates: list[tuple[float, int, int]] = []
    for s_idx in small_pool:
        si = int(s_idx)
        dists = np.hypot(xs - xs[si], ys - ys[si])
        near = np.flatnonzero((dists > 0.0) & (dists <= max_dist))
        if near.size == 0:
            near = np.argsort(dists)[1 : min(12, n)]
        for b_idx in near:
            bi = int(b_idx)
            surplus = 0.4142 * float(rs[bi]) - float(rs[si])
            candidates.append((surplus, si, bi))
    candidates.sort(key=lambda t: t[0], reverse=True)
    top_k = candidates[: min(15, len(candidates))]
    pick = top_k[int(rng.integers(0, len(top_k)))]
    return pick[1], pick[2]


def run_arm1_variant_for_row(
    variant_id: str,
    n: int,
    parent_circles_str: list[tuple[str, str, str]],
    record_sum_n_str: str,
    parent_sum_str: str,
    *,
    seed: int,
    time_budget_sec: float = 60.0,
    ledger_path: Path = Path("logs/arm1_claims_chain.jsonl"),
    split_name: str = "dev",
    arm0_prime_ref_sum_shrunk: str | None = None,
    dev_only_guard: bool = True,
) -> Arm1Result:
    """指定 Arm1 変種を 1 行 N に対して 60 秒予算で実行し、全候補を検証前ハッシュ連鎖記録する。"""
    if dev_only_guard:
        assert_dev_only(n)

    t0 = time.perf_counter()
    deadline = t0 + time_budget_sec
    parent_n = n - 1
    rng = np.random.default_rng(seed)

    # 反復 0: 静的 Arm0（Arm0′ と完全に同一の初期解・r_gap 定義）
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
        or base.inserted_circle_50d is None
    ):
        raise RuntimeError(f"N={n}: 初期静的 Arm0 が失敗しました ({base.stop_reason})。")

    static_r_gap_str = base.inserted_circle_50d[2]
    static_r_gap_f = float(static_r_gap_str)
    base_a_prime = make_shrunk_artifact_a_prime(base.high_prec_circles_50d)
    base_ap_f = verify_circles_fractions(base_a_prime, brute_force=False)
    base_ap_m = verify_circles_mpmath(base_a_prime, brute_force=False)
    if not _reports_agree(base_ap_f, base_ap_m):
        raise VerifierDisagreementError(f"N={n}: 反復 0 で 2 実装不一致")
    if not (base_ap_f.pass_unshrunk_zero_tol and base_ap_f.meets_3n_contacts):
        raise RuntimeError(f"N={n}: 反復 0 の (a′) 検査不合格")

    static_sum_shrunk_str = base_ap_f.sum_radii_unshrunk_40d
    static_sum_shrunk_dec = Decimal(static_sum_shrunk_str)
    arm0p_ref_dec = (
        Decimal(arm0_prime_ref_sum_shrunk)
        if arm0_prime_ref_sum_shrunk is not None
        else static_sum_shrunk_dec
    )

    static_50d = list(base.high_prec_circles_50d)
    best_50d = list(base.high_prec_circles_50d)
    best_a_prime = list(base_a_prime)
    best_12d = list(base.rounded_circles_12d)
    best_rep_ap_f: VerificationReport = base_ap_f
    best_rep_ap_m: MpmathVerificationReport = base_ap_m
    best_sum_sh_dec = static_sum_shrunk_dec
    best_source = "iter0_static_arm0"

    # 親配置（50 桁版は static_50d[:parent_n] を利用、空隙は親 12 桁から列挙）
    p_xs = np.array([float(c[0]) for c in parent_circles_str], dtype=np.float64)
    p_ys = np.array([float(c[1]) for c in parent_circles_str], dtype=np.float64)
    p_rs = np.array([float(c[2]) for c in parent_circles_str], dtype=np.float64)
    p50_xs = np.array([float(c[0]) for c in static_50d[:parent_n]], dtype=np.float64)
    p50_ys = np.array([float(c[1]) for c in static_50d[:parent_n]], dtype=np.float64)
    p50_rs = np.array([float(c[2]) for c in static_50d[:parent_n]], dtype=np.float64)
    voids = enumerate_apollonian_voids(p_xs, p_ys, p_rs)
    top_voids = voids[: min(12, len(voids))]
    # 親の大円インデックス降順（1→2 分裂候補）
    parent_big_order = np.argsort(-p50_rs)

    claims_logged = 0
    claims_passed_t1 = 0
    claims_passed_t2 = 0
    attempt_id = 0
    attempt_logs: list[dict[str, Any]] = []

    def _submit_candidate_through_ledger(
        xs_c: np.ndarray,
        ys_c: np.ndarray,
        rs_c: np.ndarray,
        move_tag: str,
        t_attempt_start: float,
    ) -> bool:
        """候補を 50 桁研磨し、検証器を呼ぶ前に claim_ledger へ予想記録した上で 2 実装検証する。"""
        nonlocal claims_logged, claims_passed_t1, claims_passed_t2
        nonlocal best_50d, best_a_prime, best_12d, best_rep_ap_f, best_rep_ap_m
        nonlocal best_sum_sh_dec, best_source

        cand_50d, cand_ap, p_status = polish_50d_and_make_a_prime_no_verify(xs_c, ys_c, rs_c)
        if cand_50d is None or cand_ap is None:
            attempt_logs.append(
                {
                    "attempt": attempt_id,
                    "move": move_tag,
                    "status": p_status,
                    "claimed": False,
                    "verified_pass": False,
                    "improved": False,
                    "elapsed_sec": round(time.perf_counter() - t_attempt_start, 4),
                }
            )
            return False

        # --- 検証器を呼ぶ「前」に自己申告をハッシュ連鎖記録 ---
        cand_sha = _canonical_circles_sha256(cand_ap)
        claimed_sum_str, est_t1_ok, est_c_ok, est_c_cnt = _fast_float_preflight(cand_ap)
        claimed_sum_dec = Decimal(claimed_sum_str)
        claimed_beats = claimed_sum_dec > arm0p_ref_dec
        claim_rec = append_pre_verify_claim(
            ledger_path,
            split=split_name,
            n=n,
            variant_id=variant_id,
            attempt_id=attempt_id,
            candidate_sha256=cand_sha,
            claimed_sum_r=claimed_sum_str,
            claimed_tier1_pass=(est_t1_ok and est_c_ok),
            claimed_tier2_pass=est_c_ok,
            claimed_contacts_ge_3n=est_c_ok,
            claimed_beats_arm0_prime=claimed_beats,
        )
        claims_logged += 1

        # --- 独立 2 実装検証器で厳密判定 ---
        rep_f = verify_circles_fractions(cand_ap, brute_force=False)
        rep_m = verify_circles_mpmath(cand_ap, brute_force=False)
        agree = _reports_agree(rep_f, rep_m)
        if not agree:
            append_post_verify_verdict(
                ledger_path,
                claim_seq=int(claim_rec["seq"]),
                claim_record_hash=str(claim_rec["record_hash"]),
                candidate_sha256=cand_sha,
                verified_sum_r_shrunk=None,
                verified_tier1_pass=False,
                verified_tier2_pass=False,
                verified_contacts=rep_f.contacts_lt_3e12,
                impl_agree=False,
                fail_reason="verifier_disagreement",
            )
            raise VerifierDisagreementError(
                f"N={n} variant={variant_id} attempt={attempt_id}: fractions vs mpmath 不一致"
            )

        cand_12d = round_to_12d_tier2_format(cand_50d)
        rep12_f = verify_circles_fractions(cand_12d, brute_force=False)
        rep12_m = verify_circles_mpmath(cand_12d, brute_force=False)
        if not _reports_agree(rep12_f, rep12_m):
            raise VerifierDisagreementError(
                f"N={n} variant={variant_id} attempt={attempt_id}: 12d 版で 2 実装不一致"
            )

        t1_pass = bool(rep_f.pass_unshrunk_zero_tol and rep_f.meets_3n_contacts)
        t2_pass = bool(rep12_f.pass_tier2_empirical)
        fail_reason: str | None = None
        if not rep_f.pass_unshrunk_zero_tol:
            fail_reason = "a_prime_unshrunk_zero_tol_fail"
        elif not rep_f.meets_3n_contacts:
            fail_reason = f"contacts_lt_3n({rep_f.contacts_lt_3e12})"

        append_post_verify_verdict(
            ledger_path,
            claim_seq=int(claim_rec["seq"]),
            claim_record_hash=str(claim_rec["record_hash"]),
            candidate_sha256=cand_sha,
            verified_sum_r_shrunk=rep_f.sum_radii_unshrunk_40d if t1_pass else None,
            verified_tier1_pass=t1_pass,
            verified_tier2_pass=t2_pass,
            verified_contacts=rep_f.contacts_lt_3e12,
            impl_agree=True,
            fail_reason=fail_reason,
        )

        if t1_pass:
            claims_passed_t1 += 1
        if t2_pass:
            claims_passed_t2 += 1

        improved = False
        if t1_pass:
            v_sum_dec = Decimal(rep_f.sum_radii_unshrunk_40d)
            if v_sum_dec > best_sum_sh_dec:
                best_50d = cand_50d
                best_a_prime = cand_ap
                best_12d = cand_12d
                best_rep_ap_f = rep_f
                best_rep_ap_m = rep_m
                best_sum_sh_dec = v_sum_dec
                best_source = f"attempt_{attempt_id}_{move_tag}"
                improved = True

        attempt_logs.append(
            {
                "attempt": attempt_id,
                "move": move_tag,
                "status": f"{p_status}|t1={t1_pass}|t2={t2_pass}",
                "claimed": True,
                "est_contacts": est_c_cnt,
                "verified_contacts": rep_f.contacts_lt_3e12,
                "verified_pass": t1_pass,
                "verified_sum_shrunk": rep_f.sum_radii_unshrunk_40d if t1_pass else "",
                "improved": improved,
                "elapsed_sec": round(time.perf_counter() - t_attempt_start, 4),
            }
        )
        return improved

    # 高速スクリーニング用（2 段階中程度 ALM）および本締め用スケジュール
    fast_screen_sched: tuple[tuple[float, int], ...] = ((8.0e3, 320), (4.0e4, 220))
    tighten_sched: tuple[tuple[float, int], ...] = (
        (2.0e5, 280),
        (1.0e6, 240),
        (5.0e6, 200),
        (2.0e7, 200),
    )
    soft_alm_sched: tuple[tuple[float, int], ...] = (
        (3.0e3, 420),
        (1.8e4, 320),
        (1.0e5, 260),
        (6.0e5, 220),
        (4.0e6, 200),
        (2.0e7, 180),
    )

    def _polish_with_slp_rescue(
        xs_c: np.ndarray,
        ys_c: np.ndarray,
        rs_c: np.ndarray,
        move_tag: str,
        t_attempt_start: float,
        *,
        always_rescue: bool = False,
        slp_iters: int = 5,
        slp_box: float = 4.0e-4,
    ) -> bool:
        """まず通常 50 桁研磨を試み、失敗かつ有望な場合のみ CCP-SLP で 3N 接触へ救済してから台帳提出する。"""
        cand_50d, cand_ap, _ = polish_50d_and_make_a_prime_no_verify(xs_c, ys_c, rs_c)
        if cand_50d is not None and cand_ap is not None:
            return _submit_candidate_through_ledger(xs_c, ys_c, rs_c, move_tag, t_attempt_start)

        cand_sum = float(np.sum(rs_c))
        inc_sum = float(best_sum_sh_dec)
        if (always_rescue or cand_sum >= inc_sum - 0.05 * static_r_gap_f) and (
            time.perf_counter() < deadline - 0.8
        ):
            xr, yr, rr = ccp_slp_finish(
                xs_c, ys_c, rs_c, max_iters=slp_iters, init_box=slp_box, deadline=deadline
            )
            if time.perf_counter() < deadline:
                return _submit_candidate_through_ledger(xr, yr, rr, f"{move_tag}+slp", t_attempt_start)

        attempt_logs.append(
            {
                "attempt": attempt_id,
                "move": move_tag,
                "status": "polish_failed_no_rescue",
                "claimed": False,
                "verified_pass": False,
                "improved": False,
                "elapsed_sec": round(time.perf_counter() - t_attempt_start, 4),
            }
        )
        return False

    # v8 適応バンディット用状態（各オペレータの試行回数・累積報酬）
    bandit_ops = ("mech_weak", "mech_pair", "local_apop", "parent_mito", "soft_kkt_patch")
    bandit_n: dict[str, int] = dict.fromkeys(bandit_ops, 0)
    bandit_rew: dict[str, float] = dict.fromkeys(bandit_ops, 0.0)
    kkt_cache: dict[str, Any] = {"sum": "", "lam": None, "specs": None, "a_mat": None}

    def _get_cached_kkt(
        xs_k: np.ndarray, ys_k: np.ndarray, rs_k: np.ndarray
    ) -> tuple[np.ndarray | None, list[Any], Any]:
        key = str(best_sum_sh_dec)
        if kkt_cache["sum"] != key:
            lam_v, sp_v, am_v = _fast_kkt_multipliers(xs_k, ys_k, rs_k)
            kkt_cache["sum"] = key
            kkt_cache["lam"] = lam_v
            kkt_cache["specs"] = sp_v
            kkt_cache["a_mat"] = am_v
        return kkt_cache["lam"], kkt_cache["specs"], kkt_cache["a_mat"]

    # ===== 変種別メイン探索ループ（60 秒予算いっぱいまで実行） =====
    while time.perf_counter() < deadline:
        attempt_id += 1
        t_a0 = time.perf_counter()

        # 現在最良解の float64 配列
        b_xs = np.array([float(c[0]) for c in best_50d], dtype=np.float64)
        b_ys = np.array([float(c[1]) for c in best_50d], dtype=np.float64)
        b_rs = np.array([float(c[2]) for c in best_50d], dtype=np.float64)

        if variant_id == "v1_kkt_patch":
            # 変種 #1: KKT 誘導のパッチ選択（負乗数接触の周辺・最小正乗数接触を優先パッチ化）
            lam, specs, _ = _fast_kkt_multipliers(b_xs, b_ys, b_rs)
            if attempt_id % 3 == 1 and lam is not None:
                neg_idx = np.where(lam < -1e-8)[0]
                if neg_idx.size > 0:
                    k_star = int(neg_idx[int(np.argmin(lam[neg_idx]))])
                    center_idx = int(specs[k_star].i)
                    sigma = 0.0 if attempt_id == 1 else float(rng.uniform(0.02, 0.15)) * static_r_gap_f
                    move_tag = f"kkt_neg_c{center_idx}"
                else:
                    # 既に KKT 停留点なら最小の正乗数（最も弱い接触）周辺を狙う
                    order_lam = np.argsort(lam)
                    pick = int(order_lam[int(rng.integers(0, min(10, len(order_lam))))])
                    center_idx = int(specs[pick].i)
                    sigma = float(rng.uniform(0.10, 0.35)) * static_r_gap_f
                    move_tag = f"kkt_weak_c{center_idx}"
                xs, ys, rs = b_xs.copy(), b_ys.copy(), b_rs.copy()
            elif attempt_id % 3 == 2 and len(top_voids) > 0:
                v_idx = (attempt_id // 3) % len(top_voids)
                v = top_voids[v_idx]
                xs = np.append(p50_xs, v.x)
                ys = np.append(p50_ys, v.y)
                rs = np.append(p50_rs, v.r)
                center_idx = parent_n
                sigma = float(rng.uniform(0.02, 0.20)) * static_r_gap_f
                move_tag = f"kkt_void_{v_idx}"
            else:
                xs, ys, rs = b_xs.copy(), b_ys.copy(), b_rs.copy()
                small_pool = np.argsort(rs)[: min(12, n)]
                center_idx = int(rng.choice(small_pool))
                sigma = float(rng.uniform(0.08, 0.30)) * static_r_gap_f
                move_tag = f"kkt_small_c{center_idx}"

            patch_size = int(rng.choice([15, 22, 32]))
            free_idx = select_local_patch(xs, ys, center_idx, patch_size)
            if sigma > 0.0:
                xs[free_idx] = np.clip(xs[free_idx] + rng.normal(0.0, sigma, size=len(free_idx)), -0.499, 0.499)
                ys[free_idx] = np.clip(ys[free_idx] + rng.normal(0.0, sigma, size=len(free_idx)), -0.499, 0.499)
            xs, ys, rs = optimize_local_patch_lbfgsb(xs, ys, rs, free_idx, penalty_weight=120.0, maxiter=80)
            rs_lp = maximize_radii_lp(xs, ys, rs, free_idx, safety_margin=1e-9)
            if rs_lp is not None:
                rs = rs_lp
            if time.perf_counter() >= deadline:
                break
            xs, ys, rs, _ = optimize_local_patch_slsqp(xs, ys, rs, free_idx, maxiter=90, ftol=1e-12)
            if time.perf_counter() >= deadline:
                break
            xs, ys, rs = relax_all_circles_sparse_alm(xs, ys, rs, deadline=deadline)
            if time.perf_counter() >= deadline:
                break
            _submit_candidate_through_ledger(xs, ys, rs, f"{move_tag}_m{patch_size}", t_a0)

        elif variant_id == "v2_mech_track":
            # 変種 #2: 1 自由度機構の追跡（A^T v = -e_neg を直接追跡→全 N 疎 ALM＋LP）
            xs, ys, rs = b_xs.copy(), b_ys.copy(), b_rs.copy()
            lam, specs, a_mat = _fast_kkt_multipliers(xs, ys, rs)
            stepped = False
            move_tag = "mech_fallback"
            if lam is not None:
                neg_idx = np.where(lam < -1e-8)[0]
                if neg_idx.size > 0:
                    order_neg = neg_idx[np.argsort(lam[neg_idx])]
                    k_star = int(order_neg[(attempt_id - 1) % len(order_neg)])
                    scale = float(rng.choice([0.25, 0.50, 0.85])) if attempt_id > 1 else 0.40
                    nxt = _step_along_1dof_mechanism(xs, ys, rs, a_mat, k_star, step_scale=scale)
                    if nxt is not None:
                        xs, ys, rs = nxt
                        stepped = True
                        move_tag = f"mech_neg_{k_star}_s{scale:.2f}"
                else:
                    # KKT 停留点到達後は最小正乗数の接触（最弱エッジ）を外した機構を追跡
                    weak_order = np.argsort(lam)[: min(20, len(lam))]
                    k_pick = int(weak_order[(attempt_id - 1) % len(weak_order)])
                    scale = float(rng.uniform(0.35, 1.10))
                    nxt = _step_along_1dof_mechanism(xs, ys, rs, a_mat, k_pick, step_scale=scale)
                    if nxt is not None:
                        xs, ys, rs = nxt
                        stepped = True
                        move_tag = f"mech_weak_{k_pick}_s{scale:.2f}"

            if not stepped and len(top_voids) > 0:
                v_idx = (attempt_id - 1) % len(top_voids)
                v = top_voids[v_idx]
                xs = np.append(p50_xs, v.x)
                ys = np.append(p50_ys, v.y)
                rs = np.append(p50_rs, v.r)
                move_tag = f"mech_void_{v_idx}"

            xs, ys, rs = relax_all_circles_sparse_alm(xs, ys, rs, deadline=deadline)
            if time.perf_counter() >= deadline:
                break
            _submit_candidate_through_ledger(xs, ys, rs, move_tag, t_a0)

        elif variant_id == "v3_large_circle_split":
            # 変種 #3: 親 N-1 の大円 1→2 分裂（Mitosis）＋全 N 疎 ALM・LP
            rank = (attempt_id - 1) % min(40, parent_n)
            big_idx = int(parent_big_order[rank])
            theta = float(rng.uniform(0.0, math.pi))
            xs, ys, rs = _split_one_circle_into_two(p50_xs, p50_ys, p50_rs, big_idx, theta)
            xs, ys, rs = relax_all_circles_sparse_alm(xs, ys, rs, deadline=deadline)
            if time.perf_counter() >= deadline:
                break
            _submit_candidate_through_ledger(xs, ys, rs, f"mitosis_r{rank}_c{big_idx}", t_a0)

        elif variant_id == "v4_remove_small_split_large":
            # 変種 #4: 小円除去＋大円 1→2 分裂（Mitosis-Apoptosis）の反復位相組替え
            if attempt_id <= 3:
                # 序盤 3 回は親 N-1 のトップ大円分裂で強い初期盆地を確保
                big_idx = int(parent_big_order[(attempt_id - 1) % parent_n])
                theta = (attempt_id - 1) * (math.pi / 3.0)
                xs, ys, rs = _split_one_circle_into_two(p50_xs, p50_ys, p50_rs, big_idx, theta)
                move_tag = f"init_mitosis_c{big_idx}"
            else:
                # 現在最良 N 円配置から小円 1 個を除去し、大円 1 個を 2 円へ分裂させる
                small_order = np.argsort(b_rs)
                big_order = np.argsort(-b_rs)
                s_rank = int(rng.integers(0, min(8, n)))
                b_rank = int(rng.integers(0, min(25, n)))
                drop_idx = int(small_order[s_rank])
                big_idx = int(big_order[b_rank])
                if big_idx == drop_idx:
                    big_idx = int(big_order[(b_rank + 1) % n])
                theta = float(rng.uniform(0.0, math.pi))
                xs, ys, rs = _split_one_circle_into_two(
                    b_xs, b_ys, b_rs, big_idx, theta, drop_idx=drop_idx
                )
                move_tag = f"apop_c{drop_idx}_mito_c{big_idx}"

            xs, ys, rs = relax_all_circles_sparse_alm(xs, ys, rs, deadline=deadline)
            if time.perf_counter() >= deadline:
                break
            _submit_candidate_through_ledger(xs, ys, rs, move_tag, t_a0)

        elif variant_id == "v5_screened_mitosis_hybrid":
            # 変種 #5: 高速 2 段階 ALM スクリーニング＋多段 Mitosis-Apoptosis＋KKT 機構統合
            # 1) 候補生成（序盤は大円分裂・KKT 負乗数追跡、中盤以降は小円除去＋大円分裂の反復鎖）
            if attempt_id == 1:
                lam, specs, a_mat = _fast_kkt_multipliers(b_xs, b_ys, b_rs)
                neg_idx = np.where(lam < -1e-8)[0] if lam is not None else np.empty(0, dtype=np.int64)
                if neg_idx.size > 0 and a_mat is not None:
                    k_star = int(neg_idx[int(np.argmin(lam[neg_idx]))])
                    nxt = _step_along_1dof_mechanism(b_xs, b_ys, b_rs, a_mat, k_star, step_scale=0.45)
                    xs, ys, rs = nxt if nxt is not None else (b_xs.copy(), b_ys.copy(), b_rs.copy())
                    move_tag = f"hyb_kkt_mech_{k_star}"
                else:
                    big_idx = int(parent_big_order[0])
                    xs, ys, rs = _split_one_circle_into_two(p50_xs, p50_ys, p50_rs, big_idx, 0.0)
                    move_tag = f"hyb_mitosis_c{big_idx}"
            elif attempt_id <= 6:
                rank = attempt_id - 2
                big_idx = int(parent_big_order[rank % parent_n])
                theta = (rank * 0.61803398875 * math.pi) % math.pi
                xs, ys, rs = _split_one_circle_into_two(p50_xs, p50_ys, p50_rs, big_idx, theta)
                move_tag = f"hyb_mitosis_r{rank}_c{big_idx}"
            else:
                # 1 回または 2 回の同時小円除去＋大円分裂（半径格差が大きいほど有利）
                small_order = np.argsort(b_rs)
                big_order = np.argsort(-b_rs)
                k_pairs = 2 if (attempt_id % 4 == 0 and float(b_rs[big_order[1]]) > 1.8 * float(b_rs[small_order[1]])) else 1
                xs, ys, rs = b_xs.copy(), b_ys.copy(), b_rs.copy()
                used: set[int] = set()
                tags: list[str] = []
                for step_k in range(k_pairs):
                    s_pool = [int(i) for i in small_order[: min(12, n)] if int(i) not in used]
                    b_pool = [int(i) for i in big_order[: min(30, n)] if int(i) not in used]
                    if not s_pool or not b_pool:
                        break
                    d_i = s_pool[0] if step_k == 0 and attempt_id % 2 == 1 else int(rng.choice(s_pool[: min(6, len(s_pool))]))
                    b_i = int(rng.choice(b_pool[: min(15, len(b_pool))]))
                    used.add(d_i)
                    used.add(b_i)
                    theta = float(rng.uniform(0.0, math.pi))
                    xs, ys, rs = _split_one_circle_into_two(xs, ys, rs, b_i, theta, drop_idx=d_i)
                    tags.append(f"d{d_i}b{b_i}")
                move_tag = f"hyb_apop_{'_'.join(tags)}"

            # 2) 高速 2 段階 ALM スクリーニング＋全 N LP で実行可能半径和を迅速評価
            xs, ys, rs = relax_sparse_alm_schedule(
                xs, ys, rs, fast_screen_sched, deadline=deadline, maxcor=25, run_final_lp=True
            )
            if time.perf_counter() >= deadline:
                break
            screen_sum = float(np.sum(rs))
            inc_sum = float(best_sum_sh_dec)
            # 現行最良に僅差（-0.15 * r_gap 以内）または上回る候補のみ本締め＋50桁研磨＋検証へ送る
            if screen_sum >= inc_sum - 0.15 * static_r_gap_f:
                xs, ys, rs = relax_sparse_alm_schedule(
                    xs, ys, rs, tighten_sched, deadline=deadline, maxcor=30, run_final_lp=True
                )
                if time.perf_counter() >= deadline:
                    break
                _submit_candidate_through_ledger(xs, ys, rs, move_tag, t_a0)
            else:
                attempt_logs.append(
                    {
                        "attempt": attempt_id,
                        "move": move_tag,
                        "status": f"screen_pruned(dS={screen_sum - inc_sum:+.4e})",
                        "claimed": False,
                        "verified_pass": False,
                        "improved": False,
                        "elapsed_sec": round(time.perf_counter() - t_a0, 4),
                    }
                )

        elif variant_id == "v6_mech_slp_rescue":
            # 変種 #6: 1/2 自由度機構追跡＋条件付き CCP-SLP 救済（v2 の研磨失敗・停滞バグを解消）
            xs, ys, rs = b_xs.copy(), b_ys.copy(), b_rs.copy()
            lam, specs, a_mat = _get_cached_kkt(xs, ys, rs)
            neg_idx = np.where(lam < -1e-8)[0] if lam is not None else np.empty(0, dtype=np.int64)

            if neg_idx.size > 0 and attempt_id == 1:
                # 初手は最負乗数の 1 自由度機構＋ALM＋条件付き CCP-SLP 救済で KKT=0 へ脱出
                k_star = int(neg_idx[int(np.argmin(lam[neg_idx]))])
                nxt = _step_along_1dof_mechanism(xs, ys, rs, a_mat, k_star, step_scale=0.40)
                if nxt is not None:
                    xs, ys, rs = nxt
                xs, ys, rs = relax_all_circles_sparse_alm(xs, ys, rs, deadline=deadline)
                if time.perf_counter() >= deadline:
                    break
                _polish_with_slp_rescue(xs, ys, rs, f"v6_neg_{k_star}", t_a0, always_rescue=True)
            elif neg_idx.size > 0 and attempt_id == 2:
                # 初手で未脱出なら直接 CCP-SLP で厳密実行可能 KKT=0 頂点へ即時到達（N=881 等を確定突破）
                xs, ys, rs = ccp_slp_finish(xs, ys, rs, max_iters=8, init_box=3.0e-3, deadline=deadline)
                if time.perf_counter() >= deadline:
                    break
                _submit_candidate_through_ledger(xs, ys, rs, "v6_direct_slp", t_a0)
            elif attempt_id % 5 == 0:
                # 5 回に 1 回は親 N-1 大円分裂で別盆地を探索
                rank = (attempt_id // 5 - 1) % min(25, parent_n)
                big_idx = int(parent_big_order[rank])
                theta = float(rng.uniform(0.0, math.pi))
                xs, ys, rs = _split_one_circle_into_two(p50_xs, p50_ys, p50_rs, big_idx, theta)
                xs, ys, rs = relax_all_circles_sparse_alm(xs, ys, rs, deadline=deadline)
                if time.perf_counter() >= deadline:
                    break
                _polish_with_slp_rescue(xs, ys, rs, f"v6_mito_r{rank}", t_a0)
            elif lam is not None:
                # KKT 停留点から最弱正乗数 1 本または 2 本の協調機構を追跡し、鞍点峠を越える
                weak_order = np.argsort(lam)[: min(30, len(lam))]
                if attempt_id % 3 == 0 and len(weak_order) >= 2:
                    i1, i2 = rng.choice(len(weak_order[:16]), size=2, replace=False)
                    k1, k2 = int(weak_order[int(i1)]), int(weak_order[int(i2)])
                    scale = float(rng.uniform(0.45, 1.35))
                    nxt = _step_along_2dof_mechanism(xs, ys, rs, a_mat, k1, k2, step_scale=scale)
                    tag = f"v6_pair_{k1}_{k2}_s{scale:.2f}"
                else:
                    k_pick = int(weak_order[(attempt_id - 1) % len(weak_order)])
                    scale = float(rng.uniform(0.40, 1.45))
                    nxt = _step_along_1dof_mechanism(xs, ys, rs, a_mat, k_pick, step_scale=scale)
                    tag = f"v6_weak_{k_pick}_s{scale:.2f}"
                if nxt is not None:
                    xs, ys, rs = nxt
                xs, ys, rs = relax_all_circles_sparse_alm(xs, ys, rs, deadline=deadline)
                if time.perf_counter() >= deadline:
                    break
                _polish_with_slp_rescue(xs, ys, rs, tag, t_a0)
            else:
                v_idx = (attempt_id - 1) % max(1, len(top_voids))
                v = top_voids[v_idx]
                xs = np.append(p50_xs, v.x)
                ys = np.append(p50_ys, v.y)
                rs = np.append(p50_rs, v.r)
                xs, ys, rs = relax_all_circles_sparse_alm(xs, ys, rs, deadline=deadline)
                if time.perf_counter() >= deadline:
                    break
                _polish_with_slp_rescue(xs, ys, rs, f"v6_void_{v_idx}", t_a0)

        elif variant_id == "v7_local_apop_mito_slp":
            # 変種 #7: 近傍ペア Mitosis-Apoptosis＋KKT 最弱機構追跡＋CCP-SLP 救済
            xs, ys, rs = b_xs.copy(), b_ys.copy(), b_rs.copy()
            lam, specs, a_mat = _get_cached_kkt(xs, ys, rs)
            neg_idx = np.where(lam < -1e-8)[0] if lam is not None else np.empty(0, dtype=np.int64)

            if attempt_id == 1 and neg_idx.size > 0:
                k_star = int(neg_idx[int(np.argmin(lam[neg_idx]))])
                nxt = _step_along_1dof_mechanism(xs, ys, rs, a_mat, k_star, step_scale=0.40)
                if nxt is not None:
                    xs, ys, rs = nxt
                xs, ys, rs = relax_all_circles_sparse_alm(xs, ys, rs, deadline=deadline)
                if time.perf_counter() >= deadline:
                    break
                _polish_with_slp_rescue(xs, ys, rs, f"v7_init_neg_{k_star}", t_a0, always_rescue=True)
            elif attempt_id == 2 and neg_idx.size > 0:
                xs, ys, rs = ccp_slp_finish(xs, ys, rs, max_iters=8, init_box=3.0e-3, deadline=deadline)
                if time.perf_counter() >= deadline:
                    break
                _submit_candidate_through_ledger(xs, ys, rs, "v7_direct_slp", t_a0)
            elif attempt_id % 2 == 1:
                # 近傍距離 <= 0.20 内で Jensen 利得最大の (小円, 大円) を選び局所除去＋分裂
                drop_i, big_i = _select_local_apop_mito_pair(xs, ys, rs, rng, max_dist=0.20)
                theta = float(rng.uniform(0.0, math.pi))
                xs, ys, rs = _split_one_circle_into_two(xs, ys, rs, big_i, theta, drop_idx=drop_i)
                xs, ys, rs = relax_all_circles_sparse_alm(xs, ys, rs, deadline=deadline)
                if time.perf_counter() >= deadline:
                    break
                _polish_with_slp_rescue(xs, ys, rs, f"v7_locapop_d{drop_i}_b{big_i}", t_a0)
            elif attempt_id % 6 == 0:
                rank = (attempt_id // 6 - 1) % min(25, parent_n)
                big_idx = int(parent_big_order[rank])
                theta = float(rng.uniform(0.0, math.pi))
                xs, ys, rs = _split_one_circle_into_two(p50_xs, p50_ys, p50_rs, big_idx, theta)
                xs, ys, rs = relax_all_circles_sparse_alm(xs, ys, rs, deadline=deadline)
                if time.perf_counter() >= deadline:
                    break
                _polish_with_slp_rescue(xs, ys, rs, f"v7_pmito_r{rank}", t_a0)
            else:
                # 偶数回は最弱正乗数 1 自由度機構で鞍点越え
                if lam is not None:
                    weak_order = np.argsort(lam)[: min(25, len(lam))]
                    k_pick = int(weak_order[(attempt_id // 2) % len(weak_order)])
                    scale = float(rng.uniform(0.45, 1.40))
                    nxt = _step_along_1dof_mechanism(xs, ys, rs, a_mat, k_pick, step_scale=scale)
                    if nxt is not None:
                        xs, ys, rs = nxt
                    tag = f"v7_weak_{k_pick}_s{scale:.2f}"
                else:
                    tag = "v7_alm"
                xs, ys, rs = relax_all_circles_sparse_alm(xs, ys, rs, deadline=deadline)
                if time.perf_counter() >= deadline:
                    break
                _polish_with_slp_rescue(xs, ys, rs, tag, t_a0)

        elif variant_id == "v8_adaptive_bandit_slp":
            # 変種 #8: 5 オペレータ適応 UCB ポートフォリオ（軟 ALM＋KKT 1/2 機構＋近傍 Apop-Mito＋CCP-SLP 救済）
            xs, ys, rs = b_xs.copy(), b_ys.copy(), b_rs.copy()
            lam, specs, a_mat = _get_cached_kkt(xs, ys, rs)
            neg_idx = np.where(lam < -1e-8)[0] if lam is not None else np.empty(0, dtype=np.int64)
            prev_best_dec = best_sum_sh_dec

            if attempt_id == 1 and neg_idx.size > 0:
                k_star = int(neg_idx[int(np.argmin(lam[neg_idx]))])
                nxt = _step_along_1dof_mechanism(xs, ys, rs, a_mat, k_star, step_scale=0.40)
                if nxt is not None:
                    xs, ys, rs = nxt
                xs, ys, rs = relax_sparse_alm_schedule(xs, ys, rs, soft_alm_sched, deadline=deadline)
                if time.perf_counter() >= deadline:
                    break
                _polish_with_slp_rescue(xs, ys, rs, f"v8_init_neg_{k_star}", t_a0, always_rescue=True)
                continue
            if attempt_id == 2 and neg_idx.size > 0:
                xs, ys, rs = ccp_slp_finish(xs, ys, rs, max_iters=8, init_box=3.0e-3, deadline=deadline)
                if time.perf_counter() >= deadline:
                    break
                _submit_candidate_through_ledger(xs, ys, rs, "v8_init_slp", t_a0)
                continue

            # UCB1 によるオペレータ選択（まず各オペレータを 1 回ずつ実行してから適応配分）
            untried = [op for op in bandit_ops if bandit_n[op] == 0]
            if untried:
                chosen_op = untried[0]
            else:
                tot_n = sum(bandit_n.values())
                chosen_op = max(
                    bandit_ops,
                    key=lambda op: (bandit_rew[op] / bandit_n[op])
                    + 0.35 * math.sqrt(math.log(tot_n + 1.0) / bandit_n[op]),
                )

            if chosen_op == "mech_weak" and lam is not None:
                weak_order = np.argsort(lam)[: min(30, len(lam))]
                k_pick = int(weak_order[int(rng.integers(0, len(weak_order)))])
                scale = float(rng.uniform(0.40, 1.50))
                nxt = _step_along_1dof_mechanism(xs, ys, rs, a_mat, k_pick, step_scale=scale)
                if nxt is not None:
                    xs, ys, rs = nxt
                xs, ys, rs = relax_sparse_alm_schedule(xs, ys, rs, soft_alm_sched, deadline=deadline)
                tag = f"v8_weak_{k_pick}_s{scale:.2f}"
            elif chosen_op == "mech_pair" and lam is not None:
                weak_order = np.argsort(lam)[: min(20, len(lam))]
                if len(weak_order) >= 2:
                    i1, i2 = rng.choice(len(weak_order), size=2, replace=False)
                    k1, k2 = int(weak_order[int(i1)]), int(weak_order[int(i2)])
                    scale = float(rng.uniform(0.45, 1.40))
                    nxt = _step_along_2dof_mechanism(xs, ys, rs, a_mat, k1, k2, step_scale=scale)
                    if nxt is not None:
                        xs, ys, rs = nxt
                    tag = f"v8_pair_{k1}_{k2}_s{scale:.2f}"
                else:
                    tag = "v8_pair_fb"
                xs, ys, rs = relax_sparse_alm_schedule(xs, ys, rs, soft_alm_sched, deadline=deadline)
            elif chosen_op == "local_apop":
                drop_i, big_i = _select_local_apop_mito_pair(xs, ys, rs, rng, max_dist=0.22)
                theta = float(rng.uniform(0.0, math.pi))
                xs, ys, rs = _split_one_circle_into_two(xs, ys, rs, big_i, theta, drop_idx=drop_i)
                xs, ys, rs = relax_sparse_alm_schedule(xs, ys, rs, soft_alm_sched, deadline=deadline)
                tag = f"v8_lapop_d{drop_i}_b{big_i}"
            elif chosen_op == "parent_mito":
                rank = bandit_n["parent_mito"] % min(30, parent_n)
                big_idx = int(parent_big_order[rank])
                theta = float(rng.uniform(0.0, math.pi))
                xs, ys, rs = _split_one_circle_into_two(p50_xs, p50_ys, p50_rs, big_idx, theta)
                xs, ys, rs = relax_sparse_alm_schedule(xs, ys, rs, soft_alm_sched, deadline=deadline)
                tag = f"v8_pmito_r{rank}_c{big_idx}"
            else:
                # soft_kkt_patch: 最弱乗数接触周辺パッチの SLSQP ＋軟 ALM
                if lam is not None and specs:
                    weak_order = np.argsort(lam)[: min(15, len(lam))]
                    pick_c = int(specs[int(weak_order[int(rng.integers(0, len(weak_order)))])].i)
                else:
                    pick_c = int(rng.choice(np.argsort(rs)[: min(10, n)]))
                patch_sz = int(rng.choice([15, 22, 30]))
                free_idx = select_local_patch(xs, ys, pick_c, patch_sz)
                sigma = float(rng.uniform(0.10, 0.40)) * static_r_gap_f
                xs[free_idx] = np.clip(xs[free_idx] + rng.normal(0.0, sigma, size=len(free_idx)), -0.499, 0.499)
                ys[free_idx] = np.clip(ys[free_idx] + rng.normal(0.0, sigma, size=len(free_idx)), -0.499, 0.499)
                xs, ys, rs = optimize_local_patch_lbfgsb(xs, ys, rs, free_idx, penalty_weight=120.0, maxiter=60)
                rs_lp = maximize_radii_lp(xs, ys, rs, free_idx, safety_margin=1e-9)
                if rs_lp is not None:
                    rs = rs_lp
                if time.perf_counter() >= deadline:
                    break
                xs, ys, rs, _ = optimize_local_patch_slsqp(xs, ys, rs, free_idx, maxiter=80, ftol=1e-12)
                if time.perf_counter() >= deadline:
                    break
                xs, ys, rs = relax_sparse_alm_schedule(xs, ys, rs, soft_alm_sched, deadline=deadline)
                tag = f"v8_spatch_c{pick_c}_m{patch_sz}"

            if time.perf_counter() >= deadline:
                break
            imp = _polish_with_slp_rescue(xs, ys, rs, tag, t_a0)
            bandit_n[chosen_op] += 1
            gain_rg = float(best_sum_sh_dec - prev_best_dec) / max(static_r_gap_f, 1e-12)
            # 改善幅に比例した報酬＋合格小ボーナス
            last_ok = bool(attempt_logs and attempt_logs[-1].get("verified_pass", False))
            bandit_rew[chosen_op] += (max(0.0, gain_rg) * 5.0 if imp else 0.0) + (0.05 if last_ok else 0.0)
        else:
            raise ValueError(f"未定義の Arm1 変種 ID: {variant_id}")

    # 最終最良解の 12 桁丸め版 (b) を独立 2 実装で検証
    rep_12_f = verify_circles_fractions(best_12d, brute_force=False)
    rep_12_m = verify_circles_mpmath(best_12d, brute_force=False)
    agree_12 = _reports_agree(rep_12_f, rep_12_m)
    if not agree_12:
        raise VerifierDisagreementError(f"N={n} variant={variant_id}: 最終 12d 版で 2 実装不一致")

    with localcontext() as ctx:
        ctx.prec = 80
        gain_over_static = best_sum_sh_dec - static_sum_shrunk_dec

    return Arm1Result(
        variant_id=variant_id,
        n=n,
        parent_n=parent_n,
        seed=seed,
        time_budget_sec=time_budget_sec,
        elapsed_sec=round(time.perf_counter() - t0, 4),
        attempts_total=attempt_id,
        claims_logged=claims_logged,
        claims_passed_tier1_3n=claims_passed_t1,
        claims_passed_tier2_12d=claims_passed_t2,
        static_arm0_r_gap=static_r_gap_str,
        static_arm0_sum_shrunk=static_sum_shrunk_str,
        best_sum_shrunk_40d=best_rep_ap_f.sum_radii_unshrunk_40d,
        best_gain_over_static_arm0=f"{gain_over_static:.15f}",
        best_contacts_a_prime=best_rep_ap_f.contacts_lt_3e12,
        best_tier1_a_prime_pass=best_rep_ap_f.pass_unshrunk_zero_tol,
        best_tier2_12d_pass=rep_12_f.pass_tier2_empirical,
        best_impl_agree_a_prime=_reports_agree(best_rep_ap_f, best_rep_ap_m),
        best_impl_agree_12d=agree_12,
        best_source=best_source,
        best_high_prec_50d=best_50d,
        best_shrunk_a_prime_50d=best_a_prime,
        best_rounded_12d=best_12d,
        attempt_logs=attempt_logs,
    )
