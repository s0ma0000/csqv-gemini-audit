"""Arm0 決定論的ベースラインソルバ: 空隙探索 → 3 接触アポロニウス円挿入 → 50 桁高精度研磨。

本モジュールは G2（Arm0 のみ）および G3（対照実験の Arm0）で使用する決定論的ベースラインである。
乱数を一切使わず、以下の手順で N-1 円の公開配置から N 円配置を構成する。
1. Delaunay 三角分割および壁近傍円から全候補 3 対象組 (A, B, C) を列挙し、
   閉形式 2 次方程式でアポロニウス内接円を解く。
2. 非重複かつ正方形内に収まる有効空隙を半径降順で決定論的に試行する。
3. 接触グラフ F(z)=0 を float64 疎 Newton（＋非活性衝突ガード）で研磨した後、
   70 桁 mpmath 混合精度反復改良（Wilkinson iterative refinement）で残差 < 1e-50 まで収束させる。
4. 成果物 (a) 50 桁高精度表現を独立 2 実装検証器で判定し、最初に
   「Tier 1 かつ接触数 >= 3N かつ S_shrunk > S_record(N)」を満たした時点で即座に停止する。
5. 併せて成果物 (b) 12 桁丸め版（壁内側クランプ付き）を生成し、独立 2 実装で Tier 2 判定を記録する。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, localcontext
from typing import Any

import numpy as np
from mpmath import mp
from scipy import sparse
from scipy.sparse.linalg import splu, spsolve
from scipy.spatial import Delaunay

from src.verifier_fractions import VerificationReport, verify_circles_fractions
from src.verifier_mpmath import MpmathVerificationReport, verify_circles_mpmath

# 壁識別子（公開可能な3対象識別子として使用）
WALL_LEFT = "wall_left"
WALL_RIGHT = "wall_right"
WALL_BOTTOM = "wall_bottom"
WALL_TOP = "wall_top"
ALL_WALLS = (WALL_LEFT, WALL_RIGHT, WALL_BOTTOM, WALL_TOP)


@dataclass(frozen=True)
class VoidCandidate:
    """3 対象に内接するアポロニウス空隙円の候補。

    Attributes:
        x: 挿入円の中心 x 座標（float64 初期値）。
        y: 挿入円の中心 y 座標（float64 初期値）。
        r: 挿入円の半径（float64 初期値）。
        touched_objects: 接する 3 対象の識別子タプル（例: `("circle_12", "circle_45", "wall_top")`）。
    """

    x: float
    y: float
    r: float
    touched_objects: tuple[str, str, str]


@dataclass(frozen=True)
class Arm0RunResult:
    """Arm0 単一行の実行結果。"""

    n: int
    parent_n: int
    record_sum_n: str
    parent_sum_n_minus_1: str
    achieved_tier1_and_3n: bool
    achieved_tier2_12d: bool
    stop_reason: str
    elapsed_sec: float
    iterations_tried: int
    total_valid_voids_found: int
    touched_objects: tuple[str, str, str] | None
    inserted_circle_50d: tuple[str, str, str] | None
    inserted_circle_12d: tuple[str, str, str] | None
    max_parent_shift: float | None
    polish_max_residual_mp: float | None
    high_prec_circles_50d: list[tuple[str, str, str]] | None
    rounded_circles_12d: list[tuple[str, str, str]] | None
    report_50d_fractions: VerificationReport | None
    report_50d_mpmath: MpmathVerificationReport | None
    report_12d_fractions: VerificationReport | None
    report_12d_mpmath: MpmathVerificationReport | None
    impl_agree_50d: bool
    impl_agree_12d: bool
    sum_r_50d_unshrunk: str | None
    sum_r_50d_shrunk: str | None
    delta_vs_parent_unshrunk: str | None
    delta_vs_parent_shrunk: str | None
    delta_vs_record_shrunk: str | None
    sum_r_12d_unshrunk: str | None
    delta_12d_vs_record: str | None
    attempt_logs: list[dict[str, Any]]


def _solve_quadratic_real(a: float, b: float, c: float) -> list[float]:
    """2 次方程式 a*r^2 + b*r + c = 0 の実数解をすべて返す。"""
    if abs(a) < 1e-18:
        if abs(b) < 1e-18:
            return []
        return [-c / b]
    disc = b * b - 4.0 * a * c
    if disc < -1e-18:
        return []
    sd = math.sqrt(max(0.0, disc))
    return [(-b - sd) / (2.0 * a), (-b + sd) / (2.0 * a)]


def solve_apollonian_2walls_1circle(
    sx: int,
    sy: int,
    xc: float,
    yc: float,
    rc: float,
) -> list[tuple[float, float, float]]:
    """隅の 2 壁（x = sx*0.5, y = sy*0.5）と 1 円に内接する円を閉形式で解く。"""
    u = 0.5 - sx * xc
    v = 0.5 - sy * yc
    if u <= 0.0 or v <= 0.0:
        return []
    # (u - r)^2 + (v - r)^2 = (r + rc)^2 <=> r^2 - 2*(u+v+rc)*r + (u^2+v^2-rc^2) = 0
    roots = _solve_quadratic_real(1.0, -2.0 * (u + v + rc), u * u + v * v - rc * rc)
    out: list[tuple[float, float, float]] = []
    for r in roots:
        if r > 1e-11 and r < min(u, v) + 1e-9:
            x = sx * (0.5 - r)
            y = sy * (0.5 - r)
            out.append((x, y, r))
    return out


def solve_apollonian_1wall_2circles(
    wall: str,
    x1: float,
    y1: float,
    r1: float,
    x2: float,
    y2: float,
    r2: float,
) -> list[tuple[float, float, float]]:
    """1 壁と 2 円に同時接する円を閉形式で解く。"""
    # 座標変換により必ず「右壁 x = 0.5 - r」へ帰着させて解く
    if wall == WALL_RIGHT:
        u1, v1, u2, v2 = x1, y1, x2, y2
    elif wall == WALL_LEFT:
        u1, v1, u2, v2 = -x1, y1, -x2, y2
    elif wall == WALL_TOP:
        u1, v1, u2, v2 = y1, x1, y2, x2
    elif wall == WALL_BOTTOM:
        u1, v1, u2, v2 = -y1, x1, -y2, x2
    else:
        return []

    # (0.5 - r - u_k)^2 + (v - v_k)^2 = (r + r_k)^2
    # 展開すると (0.5 - u_k)^2 - 2*(0.5 - u_k + r_k)*r + (v - v_k)^2 = r_k^2
    a1 = 0.5 - u1
    a2 = 0.5 - u2
    dv = v2 - v1
    # 2式の差: 2*(v1 - v2)*v + 2*((a1+r1) - (a2+r2))*r = (r1^2 - a1^2 - v1^2) - (r2^2 - a2^2 - v2^2)
    c1 = a1 * a1 + v1 * v1 - r1 * r1
    c2 = a2 * a2 + v2 * v2 - r2 * r2
    b1 = a1 + r1
    b2 = a2 + r2

    if abs(dv) < 1e-14:
        # v1 == v2 の対称ケース: r が直接求まり v は 2 次式
        if abs(b1 - b2) < 1e-14:
            return []
        r = (c1 - c2) / (2.0 * (b1 - b2))
        if r <= 1e-11:
            return []
        rhs = (r + r1) ** 2 - (a1 - r) ** 2
        if rhs < -1e-15:
            return []
        sv = math.sqrt(max(0.0, rhs))
        sols_uv = [(0.5 - r, v1 + sv, r), (0.5 - r, v1 - sv, r)]
    else:
        # v = p + q * r
        p = (c2 - c1) / (2.0 * dv)
        q = (b1 - b2) / dv
        dp = p - v1
        # (a1 - r)^2 + (dp + q*r)^2 = (r + r1)^2
        # q^2 * r^2 + 2*(q*dp - a1 - r1)*r + (a1^2 + dp^2 - r1^2) = 0
        qa = q * q
        qb = 2.0 * (q * dp - a1 - r1)
        qc = a1 * a1 + dp * dp - r1 * r1
        sols_uv = []
        for r in _solve_quadratic_real(qa, qb, qc):
            if r > 1e-11:
                sols_uv.append((0.5 - r, p + q * r, r))

    out: list[tuple[float, float, float]] = []
    for u, v, r in sols_uv:
        if wall == WALL_RIGHT:
            out.append((u, v, r))
        elif wall == WALL_LEFT:
            out.append((-u, v, r))
        elif wall == WALL_TOP:
            out.append((v, u, r))
        else:
            out.append((v, -u, r))
    return out


def solve_apollonian_3circles(
    x1: float,
    y1: float,
    r1: float,
    x2: float,
    y2: float,
    r2: float,
    x3: float,
    y3: float,
    r3: float,
) -> list[tuple[float, float, float]]:
    """3 円に同時外接するアポロニウス円を閉形式で解く。"""
    # 平行移動して円 1 を原点に置くと数値安定性が高い
    dx2, dy2 = x2 - x1, y2 - y1
    dx3, dy3 = x3 - x1, y3 - y1
    dr2, dr3 = r2 - r1, r3 - r1
    det = dx2 * dy3 - dx3 * dy2
    if abs(det) < 1e-16:
        return []

    k2 = 0.5 * (dx2 * dx2 + dy2 * dy2 - (r2 * r2 - r1 * r1))
    k3 = 0.5 * (dx3 * dx3 + dy3 * dy3 - (r3 * r3 - r1 * r1))

    # dx2 * X + dy2 * Y = k2 - dr2 * r
    # dx3 * X + dy3 * Y = k3 - dr3 * r
    ax = (k2 * dy3 - k3 * dy2) / det
    bx = (-dr2 * dy3 + dr3 * dy2) / det
    ay = (dx2 * k3 - dx3 * k2) / det
    by = (dx2 * (-dr3) - dx3 * (-dr2)) / det

    # (ax + bx*r)^2 + (ay + by*r)^2 = (r + r1)^2
    qa = bx * bx + by * by - 1.0
    qb = 2.0 * (ax * bx + ay * by - r1)
    qc = ax * ax + ay * ay - r1 * r1

    out: list[tuple[float, float, float]] = []
    for r in _solve_quadratic_real(qa, qb, qc):
        if r > 1e-11:
            out.append((x1 + ax + bx * r, y1 + ay + by * r, r))
    return out


def enumerate_apollonian_voids(
    xs: np.ndarray,
    ys: np.ndarray,
    rs: np.ndarray,
    *,
    feas_tol: float = 1e-10,
) -> list[VoidCandidate]:
    """N-1 円配置から有効な 3 接触アポロニウス空隙円を決定論的に全列挙する。

    Args:
        xs: 親配置の x 座標配列（長さ N-1）。
        ys: 親配置の y 座標配列（長さ N-1）。
        rs: 親配置の半径配列（長さ N-1）。
        feas_tol: 初期空隙判定での非重複許容誤差（親の 12 桁丸め誤差を吸収）。

    Returns:
        半径降順にソートされた `VoidCandidate` のリスト。
    """
    m = len(rs)
    raw_candidates: list[VoidCandidate] = []

    def _is_valid(x: float, y: float, r: float) -> bool:
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(r)):
            return False
        if r <= 1e-9 or r >= 0.5:
            return False
        if abs(x) + r > 0.5 + feas_tol or abs(y) + r > 0.5 + feas_tol:
            return False
        dx = xs - x
        dy = ys - y
        # 非重複チェック（全既存円）
        d = np.hypot(dx, dy)
        return bool(np.all(d >= (rs + r) - feas_tol))

    def _cid(idx: int) -> str:
        return f"circle_{idx + 1}"

    # 1. 4 隅（2 壁 + 隅近傍の 6 円）
    corners = [
        (-1, -1, WALL_LEFT, WALL_BOTTOM),
        (-1, 1, WALL_LEFT, WALL_TOP),
        (1, -1, WALL_RIGHT, WALL_BOTTOM),
        (1, 1, WALL_RIGHT, WALL_TOP),
    ]
    for sx, sy, wx, wy in corners:
        dist_corner = np.hypot(xs - sx * 0.5, ys - sy * 0.5) - rs
        nearest = np.argsort(dist_corner)[: min(6, m)]
        for idx in nearest:
            i = int(idx)
            for x, y, r in solve_apollonian_2walls_1circle(sx, sy, float(xs[i]), float(ys[i]), float(rs[i])):
                if _is_valid(x, y, r):
                    triple = tuple(sorted((wx, wy, _cid(i))))
                    raw_candidates.append(VoidCandidate(x=x, y=y, r=r, touched_objects=triple))  # type: ignore[arg-type]

    # 2. Delaunay 三角分割で隣接ペア・内部三角形を網羅
    edge_set: set[tuple[int, int]] = set()
    if m >= 3:
        pts = np.column_stack([xs, ys])
        tri = Delaunay(pts)
        for simplex in tri.simplices:
            i, j, k = sorted(int(v) for v in simplex)
            edge_set.add((i, j))
            edge_set.add((j, k))
            edge_set.add((i, k))
            for x, y, r in solve_apollonian_3circles(
                float(xs[i]),
                float(ys[i]),
                float(rs[i]),
                float(xs[j]),
                float(ys[j]),
                float(rs[j]),
                float(xs[k]),
                float(ys[k]),
                float(rs[k]),
            ):
                if _is_valid(x, y, r):
                    triple = tuple(sorted((_cid(i), _cid(j), _cid(k))))
                    raw_candidates.append(VoidCandidate(x=x, y=y, r=r, touched_objects=triple))  # type: ignore[arg-type]
    else:
        for i in range(m):
            for j in range(i + 1, m):
                edge_set.add((i, j))

    # 3. 1 壁 + 2 円（各壁近傍の Delaunay 隣接ペアおよび壁沿い隣接ペア）
    med_r = float(np.median(rs))
    wall_band = max(4.0 * med_r, 0.08)
    wall_dists = {
        WALL_LEFT: (xs + 0.5) - rs,
        WALL_RIGHT: (0.5 - xs) - rs,
        WALL_BOTTOM: (ys + 0.5) - rs,
        WALL_TOP: (0.5 - ys) - rs,
    }
    for wall, wdist in wall_dists.items():
        near_mask = wdist <= wall_band
        near_indices = np.flatnonzero(near_mask)
        # 壁沿い順序での隣接ペアも追加して境界空隙を取りこぼさない
        if near_indices.size >= 2:
            coord_along = ys[near_indices] if wall in (WALL_LEFT, WALL_RIGHT) else xs[near_indices]
            order_w = near_indices[np.argsort(coord_along)]
            wall_pairs: set[tuple[int, int]] = set()
            for p in range(len(order_w)):
                for q in range(p + 1, min(p + 4, len(order_w))):
                    a, b = int(order_w[p]), int(order_w[q])
                    wall_pairs.add((min(a, b), max(a, b)))
            for a, b in edge_set:
                if near_mask[a] and near_mask[b]:
                    wall_pairs.add((a, b))
            for i, j in sorted(wall_pairs):
                for x, y, r in solve_apollonian_1wall_2circles(
                    wall,
                    float(xs[i]),
                    float(ys[i]),
                    float(rs[i]),
                    float(xs[j]),
                    float(ys[j]),
                    float(rs[j]),
                ):
                    if _is_valid(x, y, r):
                        triple = tuple(sorted((wall, _cid(i), _cid(j))))
                        raw_candidates.append(VoidCandidate(x=x, y=y, r=r, touched_objects=triple))  # type: ignore[arg-type]

    # 半径降順（タイは識別子辞書順）に並べ、同一位置の重複候補を除去する
    raw_candidates.sort(key=lambda c: (-c.r, c.touched_objects))
    unique: list[VoidCandidate] = []
    for cand in raw_candidates:
        if all(
            math.hypot(cand.x - u.x, cand.y - u.y) > 1e-7 or abs(cand.r - u.r) > 1e-7
            for u in unique
        ):
            unique.append(cand)
    return unique


def _extract_contacts_float(
    xs: np.ndarray,
    ys: np.ndarray,
    rs: np.ndarray,
    *,
    tol: float = 3e-12,
) -> tuple[list[tuple[int, str]], list[tuple[int, int]]]:
    """float64 配列からギャップ < tol の壁接触・ペア接触を抽出する。"""
    n = len(rs)
    wall_contacts: list[tuple[int, str]] = []
    for i in range(n):
        if (0.5 - (xs[i] + rs[i])) < tol:
            wall_contacts.append((i, WALL_RIGHT))
        if (0.5 - (-xs[i] + rs[i])) < tol:
            wall_contacts.append((i, WALL_LEFT))
        if (0.5 - (ys[i] + rs[i])) < tol:
            wall_contacts.append((i, WALL_TOP))
        if (0.5 - (-ys[i] + rs[i])) < tol:
            wall_contacts.append((i, WALL_BOTTOM))

    pair_contacts: list[tuple[int, int]] = []
    pad = max(tol * 10.0, 1e-9)
    left = xs - rs
    right = xs + rs
    order = np.argsort(left, kind="mergesort")
    ord_left = left[order]
    ord_right = right[order]
    ord_y = ys[order]
    ord_r = rs[order]
    stops = np.searchsorted(ord_left, ord_right + pad, side="right")

    for pos_i in range(n):
        stop_j = int(stops[pos_i])
        if stop_j <= pos_i + 1:
            continue
        i = int(order[pos_i])
        sl = slice(pos_i + 1, stop_j)
        hits = np.flatnonzero(np.abs(ord_y[sl] - ord_y[pos_i]) <= ord_r[pos_i] + ord_r[sl] + pad)
        for off in hits:
            j = int(order[pos_i + 1 + int(off)])
            gap = math.hypot(float(xs[i] - xs[j]), float(ys[i] - ys[j])) - float(rs[i] + rs[j])
            if gap < tol:
                pair_contacts.append((min(i, j), max(i, j)))

    return sorted(set(wall_contacts)), sorted(set(pair_contacts))


def _build_sparse_system_f64(
    z: np.ndarray,
    wall_contacts: list[tuple[int, str]],
    pair_contacts: list[tuple[int, int]],
) -> tuple[np.ndarray, sparse.csc_matrix]:
    """距離スケールの接触方程式 F(z) と疎ヤコビアン J(z) を float64 で構築する。"""
    n_vars = len(z)
    m_eq = len(wall_contacts) + len(pair_contacts)
    f_vec = np.empty(m_eq, dtype=np.float64)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    eq = 0
    for i, wall in wall_contacts:
        xi, yi, ri = float(z[3 * i]), float(z[3 * i + 1]), float(z[3 * i + 2])
        if wall == WALL_RIGHT:
            f_vec[eq] = xi + ri - 0.5
            rows.extend((eq, eq))
            cols.extend((3 * i, 3 * i + 2))
            vals.extend((1.0, 1.0))
        elif wall == WALL_LEFT:
            f_vec[eq] = -xi + ri - 0.5
            rows.extend((eq, eq))
            cols.extend((3 * i, 3 * i + 2))
            vals.extend((-1.0, 1.0))
        elif wall == WALL_TOP:
            f_vec[eq] = yi + ri - 0.5
            rows.extend((eq, eq))
            cols.extend((3 * i + 1, 3 * i + 2))
            vals.extend((1.0, 1.0))
        else:
            f_vec[eq] = -yi + ri - 0.5
            rows.extend((eq, eq))
            cols.extend((3 * i + 1, 3 * i + 2))
            vals.extend((-1.0, 1.0))
        eq += 1

    for i, j in pair_contacts:
        dx = float(z[3 * i] - z[3 * j])
        dy = float(z[3 * i + 1] - z[3 * j + 1])
        ri = float(z[3 * i + 2])
        rj = float(z[3 * j + 2])
        d = math.hypot(dx, dy)
        d = max(d, 1e-18)
        ux, uy = dx / d, dy / d
        # g_ij = (r_i + r_j) - d_ij = 0
        f_vec[eq] = (ri + rj) - d
        rows.extend((eq, eq, eq, eq, eq, eq))
        cols.extend((3 * i, 3 * i + 1, 3 * i + 2, 3 * j, 3 * j + 1, 3 * j + 2))
        vals.extend((-ux, -uy, 1.0, ux, uy, 1.0))
        eq += 1

    jac = sparse.csc_matrix((vals, (rows, cols)), shape=(m_eq, n_vars), dtype=np.float64)
    return f_vec, jac


def _eval_residuals_mp(
    z_mp: list[mp.mpf],
    wall_contacts: list[tuple[int, str]],
    pair_contacts: list[tuple[int, int]],
) -> list[mp.mpf]:
    """70 桁 mpmath で全接触残差 F(z) を高精度評価する。"""
    half = mp.mpf("0.5")
    res: list[mp.mpf] = []
    for i, wall in wall_contacts:
        xi, yi, ri = z_mp[3 * i], z_mp[3 * i + 1], z_mp[3 * i + 2]
        if wall == WALL_RIGHT:
            res.append(xi + ri - half)
        elif wall == WALL_LEFT:
            res.append(-xi + ri - half)
        elif wall == WALL_TOP:
            res.append(yi + ri - half)
        else:
            res.append(-yi + ri - half)
    for i, j in pair_contacts:
        dx = z_mp[3 * i] - z_mp[3 * j]
        dy = z_mp[3 * i + 1] - z_mp[3 * j + 1]
        d = mp.hypot(dx, dy)
        res.append((z_mp[3 * i + 2] + z_mp[3 * j + 2]) - d)
    return res


def _polish_contact_graph_to_50d(
    xs_init: np.ndarray,
    ys_init: np.ndarray,
    rs_init: np.ndarray,
    wall_contacts: list[tuple[int, str]],
    pair_contacts: list[tuple[int, int]],
    *,
    max_mp_iters: int = 18,
    target_residual: float = 1e-52,
) -> tuple[list[tuple[str, str, str]] | None, float, str]:
    """接触グラフ F(z)=0 を float64 疎 Newton＋70 桁混合精度反復改良で 50 桁まで研磨する。

    Returns:
        (50桁文字列リストまたはNone, 最終最大残差, ステータスメッセージ)。
    """
    n = len(rs_init)
    z = np.empty(3 * n, dtype=np.float64)
    z[0::3] = xs_init
    z[1::3] = ys_init
    z[2::3] = rs_init

    n_vars = 3 * n
    m_eq = len(wall_contacts) + len(pair_contacts)
    if m_eq < n_vars:
        return None, float("inf"), f"underdetermined_contacts({m_eq}<{n_vars})"

    # Stage A: float64 疎 Newton（特異・過決定時は正則化正規方程式にフォールバック）
    for _ in range(15):
        f_vec, jac = _build_sparse_system_f64(z, wall_contacts, pair_contacts)
        max_f = float(np.max(np.abs(f_vec)))
        if max_f < 1e-14:
            break
        dz = None
        if m_eq == n_vars:
            try:
                dz_cand = spsolve(jac, -f_vec)
                if np.all(np.isfinite(dz_cand)):
                    dz = dz_cand
            except Exception:  # noqa: BLE001
                dz = None
        if dz is None:
            try:
                jtj = (jac.T @ jac).tocsc() + sparse.eye(n_vars, format="csc") * 1e-20
                dz = spsolve(jtj, -(jac.T @ f_vec))
            except Exception as exc:  # noqa: BLE001
                return None, max_f, f"f64_solve_error:{type(exc).__name__}"

        if not np.all(np.isfinite(dz)):
            return None, max_f, "f64_nonfinite_step"

        # 過大なステップによる配置崩壊を防ぐためバックトラッキング
        step = 1.0
        while step >= 1e-4:
            z_try = z + step * dz
            if np.all(z_try[2::3] > 1e-10):
                f_try, _ = _build_sparse_system_f64(z_try, wall_contacts, pair_contacts)
                if float(np.max(np.abs(f_try))) < max_f or max_f < 1e-13:
                    z = z_try
                    break
            step *= 0.5
        else:
            return None, max_f, "f64_line_search_failed"

    # Stage B: 70 桁 mpmath 混合精度反復改良（Wilkinson iterative refinement）
    def _factor_jac(jac_mat: sparse.csc_matrix) -> tuple[Any, sparse.csc_matrix | None]:
        if m_eq == n_vars:
            try:
                return splu(jac_mat), None
            except RuntimeError:
                pass
        jt_mat = jac_mat.T.tocsc()
        return splu((jt_mat @ jac_mat).tocsc() + sparse.eye(n_vars, format="csc") * 1e-26), jt_mat

    with mp.workdps(72):
        z_mp = [mp.mpf(repr(float(v))) for v in z]
        _, jac_f64 = _build_sparse_system_f64(z, wall_contacts, pair_contacts)
        try:
            lu, jt_f64 = _factor_jac(jac_f64)
        except Exception as exc:  # noqa: BLE001
            return None, float("inf"), f"mp_factor_error:{type(exc).__name__}"

        prev_res = float("inf")
        last_res = float("inf")
        for it in range(max_mp_iters):
            f_mp = _eval_residuals_mp(z_mp, wall_contacts, pair_contacts)
            max_abs_mp = max(abs(v) for v in f_mp)
            last_res = float(max_abs_mp)
            if last_res < target_residual or last_res == 0.0:
                break

            # 残差を最大値で正規化してから float64 で解くことで 1e-300 までアンダーフロー回避
            inv_scale = mp.mpf(1) / max_abs_mp
            f_scaled = np.fromiter((float(v * inv_scale) for v in f_mp), dtype=np.float64, count=m_eq)
            if jt_f64 is None:
                dz_scaled = lu.solve(-f_scaled)
            else:
                dz_scaled = lu.solve(-(jt_f64 @ f_scaled))

            if not np.all(np.isfinite(dz_scaled)):
                return None, last_res, "mp_nonfinite_step"

            for idx in range(n_vars):
                z_mp[idx] += max_abs_mp * mp.mpf(repr(float(dz_scaled[idx])))

            # 収束が鈍った場合は最新 z_mp でヤコビアンを再分解
            if it >= 1 and last_res > prev_res * 0.1:
                z_cur_f64 = np.fromiter((float(v) for v in z_mp), dtype=np.float64, count=n_vars)
                _, jac_f64 = _build_sparse_system_f64(z_cur_f64, wall_contacts, pair_contacts)
                try:
                    lu, jt_f64 = _factor_jac(jac_f64)
                except Exception as exc:  # noqa: BLE001
                    return None, last_res, f"mp_refactor_error:{type(exc).__name__}"
            prev_res = last_res

        # 最終残差チェック
        f_final = _eval_residuals_mp(z_mp, wall_contacts, pair_contacts)
        last_res = float(max(abs(v) for v in f_final))
        if last_res > 1e-25:
            return None, last_res, f"mp_did_not_converge({last_res:.2e})"

        # 50 桁固定小数文字列として出力（デフォルト prec=28 では不足するため prec=80 を明示）
        circles_50d: list[tuple[str, str, str]] = []
        q50 = Decimal("1e-50")
        with localcontext() as ctx:
            ctx.prec = 80
            for i in range(n):
                xi_s = mp.nstr(z_mp[3 * i], 60)
                yi_s = mp.nstr(z_mp[3 * i + 1], 60)
                ri_s = mp.nstr(z_mp[3 * i + 2], 60)
                x_dec = Decimal(xi_s).quantize(q50, rounding=ROUND_HALF_UP)
                y_dec = Decimal(yi_s).quantize(q50, rounding=ROUND_HALF_UP)
                r_dec = Decimal(ri_s).quantize(q50, rounding=ROUND_HALF_UP)
                circles_50d.append((f"{x_dec:.50f}", f"{y_dec:.50f}", f"{r_dec:.50f}"))

        return circles_50d, last_res, "converged"


def round_to_12d_tier2_format(
    circles_50d: list[tuple[str, str, str]],
) -> list[tuple[str, str, str]]:
    """50 桁高精度表現から 12 桁丸めの Tier 2 版を生成する（壁内側クランプ付き）。

    Packomania 公開データの実測特性に合わせ、各座標・半径を 12 桁最近接丸めした上で、
    `|x| + r > 0.5` となった壁近傍円のみ座標を内側へ 1 最終桁単位 (`1e-12`) 戻す。
    """
    q12 = Decimal("1e-12")
    half = Decimal("0.500000000000")
    out: list[tuple[str, str, str]] = []
    with localcontext() as ctx:
        ctx.prec = 80
        for xs, ys, rs in circles_50d:
            xd = Decimal(xs).quantize(q12, rounding=ROUND_HALF_UP)
            yd = Decimal(ys).quantize(q12, rounding=ROUND_HALF_UP)
            rd = Decimal(rs).quantize(q12, rounding=ROUND_HALF_UP)
            # 壁超過 <= 0 を保証するための内側クランプ
            if xd + rd > half:
                xd = half - rd
            elif -xd + rd > half:
                xd = -(half - rd)
            if yd + rd > half:
                yd = half - rd
            elif -yd + rd > half:
                yd = -(half - rd)
            out.append((f"{xd:.12f}", f"{yd:.12f}", f"{rd:.12f}"))
    return out


def _reports_agree(rep_f: VerificationReport, rep_m: MpmathVerificationReport) -> bool:
    """独立 2 実装の合否・接触数・半径和 (< 1e-30) の完全一致を確認する。"""
    with localcontext() as ctx:
        ctx.prec = 80
        diff_un = abs(
            Decimal(rep_f.sum_radii_unshrunk_40d) - Decimal(rep_m.sum_radii_unshrunk_40d)
        )
        diff_sh = abs(
            Decimal(rep_f.sum_radii_shrunk_40d) - Decimal(rep_m.sum_radii_shrunk_40d)
        )
    return (
        rep_f.n == rep_m.n
        and rep_f.all_radii_positive == rep_m.all_radii_positive
        and rep_f.pass_tier1_shrink_1e12 == rep_m.pass_tier1_shrink_1e12
        and rep_f.pass_tier1_wall == rep_m.pass_tier1_wall
        and rep_f.pass_tier1_pair == rep_m.pass_tier1_pair
        and rep_f.pass_unshrunk_zero_tol == rep_m.pass_unshrunk_zero_tol
        and rep_f.pass_tier2_empirical == rep_m.pass_tier2_empirical
        and rep_f.pass_tier2_geometry == rep_m.pass_tier2_geometry
        and rep_f.contacts_lt_3e12 == rep_m.contacts_lt_3e12
        and diff_un < Decimal("1e-30")
        and diff_sh < Decimal("1e-30")
    )


def run_arm0_for_row(
    n: int,
    parent_circles_str: list[tuple[str, str, str]],
    record_sum_n_str: str,
    parent_sum_str: str,
    *,
    time_budget_sec: float = 1800.0,
) -> Arm0RunResult:
    """Arm0 決定論的ベースラインを単一行 N に対して実行する。

    事前登録規則に従い、時間上限内で最初に「(a) 50 桁表現が独立 2 実装で
    Tier 1 合格 かつ 接触数 >= 3N かつ S_shrunk > S_record(N)」を達成した時点で即座に停止する。

    Args:
        n: 対象行数 N（親配置は N-1 円）。
        parent_circles_str: 親 N-1 配置の `(x, y, r)` 文字列タプル列。
        record_sum_n_str: 現行 Packomania 表の S(N) 文字列。
        parent_sum_str: 親 Packomania 表の S(N-1) 文字列。
        time_budget_sec: 1 行あたり時間上限（秒、デフォルト 1800 秒 = 30 分）。

    Returns:
        `Arm0RunResult`。
    """
    t0 = time.perf_counter()
    parent_n = len(parent_circles_str)
    if parent_n != n - 1:
        raise ValueError(f"親配置の円数が N-1 と一致しません: {parent_n} != {n - 1}")

    record_dec = Decimal(record_sum_n_str)
    parent_dec = Decimal(parent_sum_str)

    p_xs = np.array([float(c[0]) for c in parent_circles_str], dtype=np.float64)
    p_ys = np.array([float(c[1]) for c in parent_circles_str], dtype=np.float64)
    p_rs = np.array([float(c[2]) for c in parent_circles_str], dtype=np.float64)

    # 親配置の接触グラフ（Packomania 基準 3e-12 で G0/G1 にて 100% 一致を確認済み）
    parent_wall_c, parent_pair_c = _extract_contacts_float(p_xs, p_ys, p_rs, tol=3e-12)

    # 決定論的に全有効アポロニウス空隙を列挙（半径降順）
    voids = enumerate_apollonian_voids(p_xs, p_ys, p_rs)
    attempt_logs: list[dict[str, Any]] = []

    best_tier2_fallback: dict[str, Any] | None = None

    for iter_idx, void in enumerate(voids, start=1):
        elapsed_now = time.perf_counter() - t0
        if elapsed_now >= time_budget_sec:
            break

        # N 円配置を組み立て、新円の 3 接触を追加する
        xs_n = np.append(p_xs, void.x)
        ys_n = np.append(p_ys, void.y)
        rs_n = np.append(p_rs, void.r)
        new_idx = parent_n

        wall_c = list(parent_wall_c)
        pair_c = list(parent_pair_c)
        for obj in void.touched_objects:
            if obj in ALL_WALLS:
                wall_c.append((new_idx, obj))
            elif obj.startswith("circle_"):
                other_idx = int(obj.split("_", 1)[1]) - 1
                pair_c.append((min(other_idx, new_idx), max(other_idx, new_idx)))
        wall_c = sorted(set(wall_c))
        pair_c = sorted(set(pair_c))

        circles_50d, max_res, status = _polish_contact_graph_to_50d(
            xs_n, ys_n, rs_n, wall_c, pair_c
        )
        if circles_50d is None:
            attempt_logs.append(
                {
                    "iter": iter_idx,
                    "void_r_init": void.r,
                    "touched": list(void.touched_objects),
                    "polish_status": status,
                    "polish_max_res": max_res if math.isfinite(max_res) else None,
                    "tier1_pass": False,
                }
            )
            continue

        # 成果物 (a) 50 桁表現を独立 2 実装で検証
        rep_50_f = verify_circles_fractions(circles_50d, brute_force=False)
        rep_50_m = verify_circles_mpmath(circles_50d, brute_force=False)
        agree_50 = _reports_agree(rep_50_f, rep_50_m)

        with localcontext() as ctx:
            ctx.prec = 80
            sum_50_sh = Decimal(rep_50_f.sum_radii_shrunk_40d)
            sum_50_un = Decimal(rep_50_f.sum_radii_unshrunk_40d)
            beats_record = sum_50_sh > record_dec
            delta_vs_parent_un_str = f"{(sum_50_un - parent_dec):.15f}"
            delta_vs_parent_sh_str = f"{(sum_50_sh - parent_dec):.15f}"
            delta_vs_record_sh_str = f"{(sum_50_sh - record_dec):.15f}"
        hit_tier1_3n = (
            agree_50
            and rep_50_f.pass_tier1_shrink_1e12
            and rep_50_f.meets_3n_contacts
            and beats_record
        )

        # 成果物 (b) 12 桁丸め版も生成し、独立 2 実装で Tier 2 を検証
        circles_12d = round_to_12d_tier2_format(circles_50d)
        rep_12_f = verify_circles_fractions(circles_12d, brute_force=False)
        rep_12_m = verify_circles_mpmath(circles_12d, brute_force=False)
        agree_12 = _reports_agree(rep_12_f, rep_12_m)
        with localcontext() as ctx:
            ctx.prec = 80
            sum_12_un = Decimal(rep_12_f.sum_radii_unshrunk_40d)
            delta_12_vs_record_str = f"{(sum_12_un - record_dec):.12f}"
        hit_tier2_12d = agree_12 and rep_12_f.pass_tier2_empirical and (sum_12_un > record_dec)

        # 親円の最大移動量（12 桁丸めノイズ解消幅の診断）
        shifts = [
            max(
                abs(float(circles_50d[i][0]) - float(p_xs[i])),
                abs(float(circles_50d[i][1]) - float(p_ys[i])),
                abs(float(circles_50d[i][2]) - float(p_rs[i])),
            )
            for i in range(parent_n)
        ]
        max_shift = max(shifts) if shifts else 0.0

        attempt_logs.append(
            {
                "iter": iter_idx,
                "void_r_init": void.r,
                "touched": list(void.touched_objects),
                "polish_status": status,
                "polish_max_res": max_res,
                "impl_agree_50d": agree_50,
                "tier1_pass": rep_50_f.pass_tier1_shrink_1e12,
                "contacts_50d": rep_50_f.contacts_lt_3e12,
                "meets_3n_50d": rep_50_f.meets_3n_contacts,
                "tier2_12d_pass": hit_tier2_12d,
                "max_parent_shift": max_shift,
            }
        )

        if hit_tier2_12d and best_tier2_fallback is None:
            best_tier2_fallback = {
                "iter": iter_idx,
                "void": void,
                "circles_50d": circles_50d,
                "circles_12d": circles_12d,
                "rep_50_f": rep_50_f,
                "rep_50_m": rep_50_m,
                "rep_12_f": rep_12_f,
                "rep_12_m": rep_12_m,
                "agree_50": agree_50,
                "agree_12": agree_12,
                "max_shift": max_shift,
                "max_res": max_res,
            }

        # 事前登録停止条件: 最初に Tier 1 かつ >= 3N 接触（かつ S_shrunk > S_record）を達成した時点で停止
        if hit_tier1_3n:
            elapsed = time.perf_counter() - t0
            return Arm0RunResult(
                n=n,
                parent_n=parent_n,
                record_sum_n=record_sum_n_str,
                parent_sum_n_minus_1=parent_sum_str,
                achieved_tier1_and_3n=True,
                achieved_tier2_12d=hit_tier2_12d,
                stop_reason="achieved_tier1_and_3n",
                elapsed_sec=round(elapsed, 4),
                iterations_tried=iter_idx,
                total_valid_voids_found=len(voids),
                touched_objects=void.touched_objects,
                inserted_circle_50d=circles_50d[new_idx],
                inserted_circle_12d=circles_12d[new_idx],
                max_parent_shift=max_shift,
                polish_max_residual_mp=max_res,
                high_prec_circles_50d=circles_50d,
                rounded_circles_12d=circles_12d,
                report_50d_fractions=rep_50_f,
                report_50d_mpmath=rep_50_m,
                report_12d_fractions=rep_12_f,
                report_12d_mpmath=rep_12_m,
                impl_agree_50d=agree_50,
                impl_agree_12d=agree_12,
                sum_r_50d_unshrunk=rep_50_f.sum_radii_unshrunk_40d,
                sum_r_50d_shrunk=rep_50_f.sum_radii_shrunk_40d,
                delta_vs_parent_unshrunk=delta_vs_parent_un_str,
                delta_vs_parent_shrunk=delta_vs_parent_sh_str,
                delta_vs_record_shrunk=delta_vs_record_sh_str,
                sum_r_12d_unshrunk=f"{sum_12_un:.12f}",
                delta_12d_vs_record=delta_12_vs_record_str,
                attempt_logs=attempt_logs,
            )

    # 30 分上限または全候補探索後に Tier 1 未達の場合（Tier 2 フォールバックがあれば記録）
    elapsed = time.perf_counter() - t0
    reason = "time_budget_exhausted" if elapsed >= time_budget_sec else "all_voids_exhausted"
    if best_tier2_fallback is not None:
        fb = best_tier2_fallback
        sum_50_un = Decimal(fb["rep_50_f"].sum_radii_unshrunk_40d)
        sum_50_sh = Decimal(fb["rep_50_f"].sum_radii_shrunk_40d)
        sum_12_un = Decimal(fb["rep_12_f"].sum_radii_unshrunk_40d)
        return Arm0RunResult(
            n=n,
            parent_n=parent_n,
            record_sum_n=record_sum_n_str,
            parent_sum_n_minus_1=parent_sum_str,
            achieved_tier1_and_3n=False,
            achieved_tier2_12d=True,
            stop_reason=f"{reason}_tier2_only",
            elapsed_sec=round(elapsed, 4),
            iterations_tried=len(attempt_logs),
            total_valid_voids_found=len(voids),
            touched_objects=fb["void"].touched_objects,
            inserted_circle_50d=fb["circles_50d"][parent_n],
            inserted_circle_12d=fb["circles_12d"][parent_n],
            max_parent_shift=fb["max_shift"],
            polish_max_residual_mp=fb["max_res"],
            high_prec_circles_50d=fb["circles_50d"],
            rounded_circles_12d=fb["circles_12d"],
            report_50d_fractions=fb["rep_50_f"],
            report_50d_mpmath=fb["rep_50_m"],
            report_12d_fractions=fb["rep_12_f"],
            report_12d_mpmath=fb["rep_12_m"],
            impl_agree_50d=fb["agree_50"],
            impl_agree_12d=fb["agree_12"],
            sum_r_50d_unshrunk=fb["rep_50_f"].sum_radii_unshrunk_40d,
            sum_r_50d_shrunk=fb["rep_50_f"].sum_radii_shrunk_40d,
            delta_vs_parent_unshrunk=f"{(sum_50_un - parent_dec):.15f}",
            delta_vs_parent_shrunk=f"{(sum_50_sh - parent_dec):.15f}",
            delta_vs_record_shrunk=f"{(sum_50_sh - record_dec):.15f}",
            sum_r_12d_unshrunk=f"{sum_12_un:.12f}",
            delta_12d_vs_record=f"{(sum_12_un - record_dec):.12f}",
            attempt_logs=attempt_logs,
        )

    return Arm0RunResult(
        n=n,
        parent_n=parent_n,
        record_sum_n=record_sum_n_str,
        parent_sum_n_minus_1=parent_sum_str,
        achieved_tier1_and_3n=False,
        achieved_tier2_12d=False,
        stop_reason=reason,
        elapsed_sec=round(elapsed, 4),
        iterations_tried=len(attempt_logs),
        total_valid_voids_found=len(voids),
        touched_objects=None,
        inserted_circle_50d=None,
        inserted_circle_12d=None,
        max_parent_shift=None,
        polish_max_residual_mp=None,
        high_prec_circles_50d=None,
        rounded_circles_12d=None,
        report_50d_fractions=None,
        report_50d_mpmath=None,
        report_12d_fractions=None,
        report_12d_mpmath=None,
        impl_agree_50d=False,
        impl_agree_12d=False,
        sum_r_50d_unshrunk=None,
        sum_r_50d_shrunk=None,
        delta_vs_parent_unshrunk=None,
        delta_vs_parent_shrunk=None,
        delta_vs_record_shrunk=None,
        sum_r_12d_unshrunk=None,
        delta_12d_vs_record=None,
        attempt_logs=attempt_logs,
    )
