"""Gemini Challenge 提出用の視覚資料 4 種（GIF 1 点＋PNG 4 点）を生成するスクリプト。

方針:
- 非専門家の読者にも直感的に伝わる日本語表記（専門略語を避けた言い換え、凡例、注釈）を採用する。
- 他者座標および投稿済み 26 行の座標は一切描画・出力しない。
- 図 ① のアニメーション GIF および 4 コマ静止画は、記録とは関係のない仕組み説明用の自作トイ配置
  （単純 4×4 格子 N=16 → 空隙挿入 N=17 → 連続最適化 → 凍結 2 実装厳密検証）のみを用いて生成する。
- 図 ②・③・④ の数値・誤り分類はリポジトリ内の確定済み成果物（JSON・related_work.md 第 3.3 節）に一致させる。
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from PIL import Image

from src.arm0_solver import _reports_agree
from src.arm1_variants import (
    _extract_contacts_float,
    ccp_slp_finish,
    polish_50d_and_make_a_prime_no_verify,
    relax_sparse_alm_schedule,
)
from src.exploratory_eval_ablation import verify_frozen_code_hashes
from src.plot_feasibility import (
    PLOT_FEASIBILITY_TOL,
    assert_feasible_for_plot,
    compute_wall_and_pair_violations,
)
from src.verifier_fractions import verify_circles_fractions
from src.verifier_mpmath import verify_circles_mpmath

OUTPUT_DIR = Path("outputs")
FIG_DIR = OUTPUT_DIR / "figures"

# Okabe-Ito colorblind-friendly palette
C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_TEAL = "#009E73"
C_ORANGE = "#E69F00"
C_VERMILION = "#D55E00"
C_PURPLE = "#CC79A7"
C_DARK = "#222222"
C_GRAY = "#666666"
C_LIGHT_BG = "#F7F9FB"


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 を返す。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configure_japanese_font() -> str:
    """macOS の日本語対応フォントを設定して採用名を返す。"""
    import matplotlib.font_manager as fm

    preferred = [
        "Hiragino Kaku Gothic ProN",
        "Hiragino Sans",
        "Hiragino Kaku Gothic Pro",
        "YuGothic",
        "Noto Sans CJK JP",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = "DejaVu Sans"
    for name in preferred:
        if name in available:
            chosen = name
            break
    plt.rcParams["font.family"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return chosen


def _compute_overlap_and_contacts(
    xs: np.ndarray, ys: np.ndarray, rs: np.ndarray, contact_tol: float = 1e-4
) -> tuple[float, list[tuple[int, int]], int]:
    """最大違反量、ペア接触辺一覧、総接触数（壁＋ペア）を返す。"""
    n = len(rs)
    w_viol = float(
        max(
            np.max(xs + rs - 0.5),
            np.max(-0.5 - (xs - rs)),
            np.max(ys + rs - 0.5),
            np.max(-0.5 - (ys - rs)),
        )
    )
    max_p_viol = -1.0
    pair_edges: list[tuple[int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            d = math.hypot(float(xs[i] - xs[j]), float(ys[i] - ys[j]))
            viol = float(rs[i] + rs[j]) - d
            max_p_viol = max(max_p_viol, viol)
            if abs(viol) <= contact_tol:
                pair_edges.append((i, j))
    wall_cnt = int(
        np.sum(np.abs(0.5 - (xs + rs)) <= contact_tol)
        + np.sum(np.abs((xs - rs) + 0.5) <= contact_tol)
        + np.sum(np.abs(0.5 - (ys + rs)) <= contact_tol)
        + np.sum(np.abs((ys - rs) + 0.5) <= contact_tol)
    )
    return max(w_viol, max_p_viol), pair_edges, wall_cnt + len(pair_edges)


def build_synthetic_toy_trajectory() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """ゼロから自作した 4×4 格子（N=16→17）の最適化軌跡と 2 実装厳密検証結果を生成する。"""
    coords = np.array([-0.375, -0.125, 0.125, 0.375], dtype=np.float64)
    gx, gy = np.meshgrid(coords, coords)
    xs16 = gx.ravel()
    ys16 = gy.ravel()
    rs16 = np.full(16, 0.125, dtype=np.float64)

    frames: list[dict[str, Any]] = []

    def _record(
        xs: np.ndarray,
        ys: np.ndarray,
        rs: np.ndarray,
        phase: str,
        badge: str,
        badge_color: str,
        subtitle: str,
        highlight_idx: int | None = None,
        verified_meta: dict[str, Any] | None = None,
        contact_tol: float = 1e-4,
    ) -> None:
        assert_feasible_for_plot(xs, ys, rs, tol=PLOT_FEASIBILITY_TOL, label=badge)
        max_v, edges, c_cnt = _compute_overlap_and_contacts(xs, ys, rs, contact_tol=contact_tol)
        frames.append(
            {
                "xs": xs.copy(),
                "ys": ys.copy(),
                "rs": rs.copy(),
                "n": len(rs),
                "sum_r": float(np.sum(rs)),
                "max_viol": max_v,
                "pair_edges": edges,
                "contacts": c_cnt,
                "phase": phase,
                "badge": badge,
                "badge_color": badge_color,
                "subtitle": subtitle,
                "highlight_idx": highlight_idx,
                "verified_meta": verified_meta,
            }
        )

    _record(
        xs16,
        ys16,
        rs16,
        phase="1. 初期状態（同じ大きさの円 16 個を並べた格子）",
        badge="STEP 1: 初期配置 (N=16)",
        badge_color=C_GRAY,
        subtitle="同じ大きさの円 16 個を格子状に配置（中央に大きな隙間が残る）",
    )

    r_gap = (math.sqrt(2.0) - 1.0) * 0.125
    xs17 = np.append(xs16, 0.0)
    ys17 = np.append(ys16, 0.0)
    rs17 = np.append(rs16, r_gap)

    for frac in (0.35, 0.70, 1.0):
        rs_tmp = rs17.copy()
        rs_tmp[-1] = r_gap * frac
        _record(
            xs17,
            ys17,
            rs_tmp,
            phase="2. 空隙へ +1 円挿入（N=16 → 17）",
            badge="STEP 2: 隙間に +1 円 (N=17)",
            badge_color=C_VERMILION,
            subtitle="中央の隙間に円を 1 個足すだけで、半径の合計が増える",
            highlight_idx=16,
        )

    best_final: dict[str, Any] | None = None
    # seed 選択規則: 各 seed で途中経過の実行可能性検査（重なり ≤ 1e-9・はみ出し ≤ 1e-9）を
    # 通る配置だけを採用し、50 桁研磨と 2 実装厳密検証（重なり 0・接触 ≥ 51）を通過した候補の
    # うち、最終の半径和が最大の seed を選ぶ（同値時は先の候補を維持）。
    # 以前は 20261205 だったが、検査を入れると 20261205〜20261207 は途中で検査を通らず
    # 最終検証に至らないため、通過した 42（2.099310）と 77（2.092351）のうち最大の 42 が選ばれる。
    for seed_cand in (20261205, 20261206, 20261207, 42, 77):
        rng = np.random.default_rng(seed_cand)
        tx = xs17 + rng.normal(0.0, 0.010, size=17)
        ty = ys17 + rng.normal(0.0, 0.010, size=17)
        tr = rs17 * rng.uniform(0.95, 1.00, size=17)

        alm_x, alm_y, alm_r = relax_sparse_alm_schedule(
            tx,
            ty,
            tr,
            schedule=((30.0, 6), (250.0, 10)),
            run_final_lp=True,
        )
        alm_w, alm_p = compute_wall_and_pair_violations(alm_x, alm_y, alm_r)
        if alm_w > PLOT_FEASIBILITY_TOL or alm_p > PLOT_FEASIBILITY_TOL:
            continue

        traj_steps: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = [
            (alm_x.copy(), alm_y.copy(), alm_r.copy())
        ]
        cx, cy, cr = alm_x.copy(), alm_y.copy(), alm_r.copy()
        box_schedule = [0.008] * 14 + [0.005] * 8 + [0.002] * 6 + [0.0005] * 4 + [0.0001] * 3
        for box in box_schedule:
            nx, ny, nr = ccp_slp_finish(cx, cy, cr, max_iters=1, init_box=box)
            step_w, step_p = compute_wall_and_pair_violations(nx, ny, nr)
            if (
                float(np.sum(nr)) >= float(np.sum(cr)) - 1e-12
                and step_w <= PLOT_FEASIBILITY_TOL
                and step_p <= PLOT_FEASIBILITY_TOL
            ):
                cx, cy, cr = nx, ny, nr
            traj_steps.append((cx.copy(), cy.copy(), cr.copy()))

        _, circles_ap, polish_msg = polish_50d_and_make_a_prime_no_verify(
            cx, cy, cr, contact_tols=(1e-8, 1e-7, 1e-6, 1e-5)
        )
        if circles_ap is None:
            continue
        rf = verify_circles_fractions(circles_ap, brute_force=True)
        rm = verify_circles_mpmath(circles_ap, brute_force=True)
        agree = _reports_agree(rf, rm)
        ok = (
            agree
            and rf.pass_unshrunk_zero_tol
            and rm.pass_unshrunk_zero_tol
            and rf.contacts_lt_3e12 >= 3 * 17
        )
        if not ok:
            continue
        fx = np.array([float(x) for x, _, _ in circles_ap], dtype=np.float64)
        fy = np.array([float(y) for _, y, _ in circles_ap], dtype=np.float64)
        fr = np.array([float(r) for _, _, r in circles_ap], dtype=np.float64)
        cand_sum = float(np.sum(fr))
        if best_final is None or cand_sum > best_final["sum_r"]:
            best_final = {
                "seed": seed_cand,
                "sum_r": cand_sum,
                "traj_steps": traj_steps,
                "fx": fx,
                "fy": fy,
                "fr": fr,
                "polish_msg": polish_msg,
                "rf": rf,
                "rm": rm,
                "agree": agree,
            }

    if best_final is None:
        raise RuntimeError("自作トイ問題 N=17 の 2 実装厳密検証済み軌跡の生成に失敗しました。")

    ax0, ay0, ar0 = best_final["traj_steps"][0]
    _record(
        ax0,
        ay0,
        ar0,
        phase="3. 格子をわずかに崩す（動き出すきっかけを作る）",
        badge="STEP 3: 格子を少し崩す",
        badge_color=C_ORANGE,
        subtitle="硬直した格子を少し崩し、大小の円が噛み合って動けるようにする",
        highlight_idx=16,
    )

    traj = best_final["traj_steps"][1:]
    traj_sums = np.array([float(np.sum(s[2])) for s in traj], dtype=np.float64)
    s_lo, s_hi = float(traj_sums[0]), float(traj_sums[-1])
    target_sums = np.linspace(s_lo, s_hi, 18)
    pick_indices: list[int] = []
    for ts in target_sums:
        cand_i = int(np.argmin(np.abs(traj_sums - ts)))
        if not pick_indices or cand_i != pick_indices[-1]:
            pick_indices.append(cand_i)
    if pick_indices[-1] != len(traj) - 1:
        pick_indices.append(len(traj) - 1)

    for step_no, idx in enumerate(pick_indices, start=1):
        sx, sy, sr = traj[idx]
        _record(
            sx,
            sy,
            sr,
            phase=f"4. 円の大きさと位置を同時に調整（段階 {step_no}/{len(pick_indices)}）",
            badge="STEP 4: 大きさと位置を調整",
            badge_color=C_BLUE,
            subtitle="重なりを出さずに押し広げ、大小の円を組み合わせて半径の合計を伸ばす",
            highlight_idx=None,
            contact_tol=1e-4,
        )

    rf = best_final["rf"]
    rm = best_final["rm"]
    wc, pc = _extract_contacts_float(best_final["fx"], best_final["fy"], best_final["fr"], tol=3e-12)
    verified_info = {
        "sum_r_exact_12d": f"{best_final['sum_r']:.12f}",
        "contacts_lt_3e12": int(rf.contacts_lt_3e12),
        "required_3n": 3 * 17,
        "max_wall_viol": float(rf.max_wall_violation_unshrunk),
        "max_pair_viol": float(rf.max_pair_violation_unshrunk),
        "impl_agree": bool(best_final["agree"]),
        "zero_tol_pass": bool(rf.pass_unshrunk_zero_tol and rm.pass_unshrunk_zero_tol),
        "wall_contacts": len(wc),
        "pair_contacts": len(pc),
        "seed": int(best_final["seed"]),
    }
    _record(
        best_final["fx"],
        best_final["fy"],
        best_final["fr"],
        phase="5. 重なりがないことを 2 つの方法で厳密に確認（合格）",
        badge="STEP 5: 厳密確認 合格",
        badge_color=C_TEAL,
        subtitle="正確な分数計算と 80 桁計算で一致：重なり 0・接触 52 本（必要なのは 51 本以上）",
        highlight_idx=None,
        verified_meta=verified_info,
        contact_tol=3e-12,
    )

    meta = {
        "toy_n_start": 16,
        "toy_n_end": 17,
        "sum_r_grid16": float(np.sum(rs16)),
        "sum_r_insert17": float(np.sum(rs17)),
        "sum_r_final_a_prime": float(best_final["sum_r"]),
        "gain_over_grid16": float(best_final["sum_r"] - np.sum(rs16)),
        "gain_over_insert17": float(best_final["sum_r"] - np.sum(rs17)),
        "verified": verified_info,
        "total_key_states": len(frames),
    }
    return frames, meta


def _visual_legend_handles() -> list[Any]:
    """図 ① 共通の「色＝円の大きさ」「線＝接している円どうし」凡例ハンドルを返す。"""
    cmap = plt.get_cmap("YlGnBu")
    return [
        patches.Patch(
            facecolor=cmap(0.86),
            edgecolor="#1B3B5A",
            label="色＝円の大きさ（濃い青ほど大／水色ほど小）",
        ),
        patches.Patch(
            facecolor=C_VERMILION,
            edgecolor="#8A2B00",
            label="橙＝隙間に追加した円",
        ),
        Line2D([0], [0], color="#222222", lw=1.4, alpha=0.65, label="線＝接している円どうし"),
    ]


def _render_toy_frame_to_pil(
    frames: list[dict[str, Any]],
    frame_idx: int,
    r_min_all: float,
    r_max_all: float,
) -> Image.Image:
    """トイ最適化の 1 フレームを描画して PIL Image で返す。"""
    f = frames[frame_idx]
    fig, (ax_sq, ax_curve) = plt.subplots(
        1,
        2,
        figsize=(10.6, 5.6),
        dpi=135,
        gridspec_kw={"width_ratios": [1.02, 1.05]},
    )
    fig.patch.set_facecolor("white")

    fig.suptitle(
        "正方形にいろいろな大きさの円を詰める問題：最適化と厳密確認（N=16 → 17 の例）",
        fontsize=12.6,
        fontweight="bold",
        color=C_DARK,
        y=0.97,
    )
    fig.text(
        0.5,
        0.916,
        f"{f['phase']}  |  {f['subtitle']}",
        ha="center",
        va="center",
        fontsize=9.1,
        color=C_GRAY,
    )

    # 左パネル: 単位正方形と円・接触線
    ax_sq.set_facecolor("#FAFBFD")
    ax_sq.set_xlim(-0.54, 0.54)
    ax_sq.set_ylim(-0.54, 0.54)
    ax_sq.set_aspect("equal")
    ax_sq.set_xticks([-0.5, 0.0, 0.5])
    ax_sq.set_yticks([-0.5, 0.0, 0.5])
    ax_sq.tick_params(labelsize=8.3, colors=C_GRAY)
    ax_sq.set_xlabel("x（1 辺 1 の正方形）", fontsize=8.8, color=C_DARK)
    ax_sq.set_ylabel("y", fontsize=8.8, color=C_DARK)

    ax_sq.add_patch(
        patches.Rectangle(
            (-0.5, -0.5),
            1.0,
            1.0,
            linewidth=2.0,
            edgecolor=C_DARK,
            facecolor="white",
            zorder=1,
        )
    )

    cmap = plt.get_cmap("YlGnBu")
    xs, ys, rs = f["xs"], f["ys"], f["rs"]
    assert_feasible_for_plot(
        xs, ys, rs, tol=PLOT_FEASIBILITY_TOL, label=f"gc_01_gif[{frame_idx}]"
    )
    hl = f["highlight_idx"]
    for i in range(f["n"]):
        norm_r = (float(rs[i]) - r_min_all) / max(r_max_all - r_min_all, 1e-6)
        norm_r = min(max(norm_r, 0.0), 1.0)
        if hl is not None and i == hl:
            fc, ec, lw, alpha = C_VERMILION, "#8A2B00", 1.8, 0.86
        else:
            fc, ec, lw, alpha = cmap(0.22 + 0.68 * norm_r), "#1B3B5A", 1.1, 0.83
        ax_sq.add_patch(
            patches.Circle(
                (float(xs[i]), float(ys[i])),
                float(rs[i]),
                facecolor=fc,
                edgecolor=ec,
                linewidth=lw,
                alpha=alpha,
                zorder=2,
            )
        )

    if f["pair_edges"]:
        segs = [[(float(xs[i]), float(ys[i])), (float(xs[j]), float(ys[j]))] for i, j in f["pair_edges"]]
        lc = LineCollection(segs, colors="#111111", linewidths=0.95, alpha=0.45, zorder=3)
        ax_sq.add_collection(lc)

    ax_sq.text(
        -0.50,
        0.515,
        f["badge"],
        fontsize=8.8,
        fontweight="bold",
        color="white",
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": f["badge_color"], "edgecolor": "none"},
        zorder=5,
    )

    if f["verified_meta"] is not None:
        vm = f["verified_meta"]
        ax_sq.text(
            0.0,
            0.0,
            (
                "厳密確認 合格\n"
                "2 つの独立した方法で一致\n"
                f"重なり 0・接触 {vm['contacts_lt_3e12']} 本（{vm['required_3n']} 本以上）"
            ),
            ha="center",
            va="center",
            fontsize=9.1,
            fontweight="bold",
            color="white",
            bbox={
                "boxstyle": "round,pad=0.45",
                "facecolor": C_TEAL,
                "edgecolor": "#005A40",
                "linewidth": 1.6,
                "alpha": 0.93,
            },
            zorder=6,
        )

    # 右パネル: 半径和の推移曲線（予定点線なし・実測のみ）＋ライブ状態カード
    sums_all = [fr["sum_r"] for fr in frames]
    x_all = list(range(len(frames)))
    y_lo = min(sums_all) - 0.025
    y_hi = max(sums_all) + 0.045

    ax_curve.set_facecolor(C_LIGHT_BG)
    ax_curve.grid(True, linestyle="--", alpha=0.45, color="#B0BEC5")
    ax_curve.plot(
        x_all[: frame_idx + 1],
        sums_all[: frame_idx + 1],
        color=C_BLUE,
        linewidth=2.7,
        label="半径の合計（Σr）",
    )
    ax_curve.scatter(
        [frame_idx],
        [f["sum_r"]],
        color=f["badge_color"],
        s=78,
        zorder=5,
        edgecolors="white",
        linewidths=1.2,
    )

    ax_curve.axhline(frames[0]["sum_r"], color=C_GRAY, linestyle="--", linewidth=1.0, alpha=0.7)
    ax_curve.text(
        0.15,
        frames[0]["sum_r"] - 0.004,
        f"N=16 格子: {frames[0]['sum_r']:.4f}",
        ha="left",
        va="top",
        fontsize=8.0,
        color=C_GRAY,
    )
    ax_curve.axhline(frames[3]["sum_r"], color=C_VERMILION, linestyle=":", linewidth=1.0, alpha=0.75)
    ax_curve.text(
        len(frames) - 0.5,
        frames[3]["sum_r"] + 0.0035,
        f"+1 円挿入直後: {frames[3]['sum_r']:.4f}",
        ha="right",
        va="bottom",
        fontsize=8.0,
        color=C_VERMILION,
    )

    ax_curve.set_xlim(-0.5, len(frames) - 0.3)
    ax_curve.set_ylim(y_lo, y_hi)
    ax_curve.set_xlabel("調整ステップ", fontsize=8.8, color=C_DARK)
    ax_curve.set_ylabel("半径の合計 Σr（大きいほど良い）", fontsize=8.8, color=C_DARK)
    ax_curve.tick_params(labelsize=8.3)
    ax_curve.legend(loc="upper left", fontsize=8.2, framealpha=0.92)

    req_3n = 3 * f["n"]
    if f["verified_meta"] is not None:
        vm = f["verified_meta"]
        viol_str = "0 以下（重なり・はみ出しゼロ）"
        c_str = f"接触 {vm['contacts_lt_3e12']} 本（必要なのは {req_3n} 本以上）"
        status_str = "2 つの方法で厳密に確認 合格"
    else:
        viol_str = f"{max(0.0, f['max_viol']):.2e}" if f["max_viol"] > 1e-12 else "0 以下（重なりなし）"
        c_str = f"接触 {f['contacts']} 本（必要なのは {req_3n} 本以上）"
        status_str = "配置を調整中"

    gain_from_16 = f["sum_r"] - frames[0]["sum_r"]
    card_text = (
        f"円の個数 : {f['n']} 個\n"
        f"半径の合計: {f['sum_r']:.6f}（初期比 +{gain_from_16:.6f}）\n"
        f"{c_str}\n"
        f"最大重なり: {viol_str}\n"
        f"確認状態 : {status_str}"
    )
    ax_curve.text(
        0.97,
        0.04,
        card_text,
        transform=ax_curve.transAxes,
        fontsize=7.7,
        family=plt.rcParams["font.family"][0],
        va="bottom",
        ha="right",
        color=C_DARK,
        bbox={
            "boxstyle": "round,pad=0.38",
            "facecolor": "white",
            "edgecolor": f["badge_color"],
            "linewidth": 1.3,
            "alpha": 0.96,
        },
    )

    # 図全体の視覚凡例（色＝円の大きさ、線＝接している円どうし）
    fig.legend(
        handles=_visual_legend_handles(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.048),
        ncol=3,
        fontsize=8.1,
        frameon=True,
        facecolor="#FAFBFD",
        edgecolor="#CFD8DC",
    )

    fig.text(
        0.5,
        0.010,
        "※ 記録とは関係のない、仕組みの説明用の例です（4×4 格子から自作）。他者座標および投稿済み 26 行の座標は一切使用していません。",
        ha="center",
        va="bottom",
        fontsize=7.9,
        color=C_GRAY,
    )

    fig.subplots_adjust(left=0.065, right=0.975, top=0.865, bottom=0.19, wspace=0.22)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=135)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=256)


def generate_fig1_toy_gif_and_storyboard() -> dict[str, Any]:
    """図 ①: 自作トイ問題の最適化 GIF と 4 コマ静止画ストーリーボードを生成する。"""
    frames, meta = build_synthetic_toy_trajectory()
    r_min_all = min(float(np.min(fr["rs"])) for fr in frames)
    r_max_all = max(float(np.max(fr["rs"])) for fr in frames)

    pil_frames: list[Image.Image] = []
    durations: list[int] = []
    n_f = len(frames)
    for idx in range(n_f):
        pil_frames.append(_render_toy_frame_to_pil(frames, idx, r_min_all, r_max_all))
        if idx == 0:
            durations.append(1200)
        elif idx == 3:
            durations.append(1300)
        elif idx == n_f - 1:
            durations.append(2600)
        elif idx == 4:
            durations.append(550)
        else:
            durations.append(300)

    gif_path = FIG_DIR / "gc_01_toy_optimization_demo.gif"
    pil_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )

    # 4 コマ静止画ストーリーボード
    mid_target = 0.5 * (frames[3]["sum_r"] + frames[-1]["sum_r"])
    mid_candidates = list(range(4, len(frames) - 1))
    mid_idx = min(mid_candidates, key=lambda i: abs(frames[i]["sum_r"] - mid_target))
    pick4 = [0, 3, mid_idx, len(frames) - 1]
    panel_titles = [
        "1. 初期状態: 単純 4×4 格子 (N=16)",
        "2. 空隙へ +1 円挿入 (N=17)",
        "3. 円の大きさと位置を同時に調整",
        "4. 重なりがないことを\n2 つの方法で厳密に確認",
    ]

    fig, axes = plt.subplots(1, 4, figsize=(15.4, 5.15), dpi=220)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "正方形にいろいろな大きさの円を詰める問題：最適化と厳密確認の 4 段階（N=16 → 17 の例）",
        fontsize=13.5,
        fontweight="bold",
        color=C_DARK,
        y=0.965,
    )
    cmap = plt.get_cmap("YlGnBu")
    for ax, idx, ptitle in zip(axes, pick4, panel_titles, strict=True):
        f = frames[idx]
        assert_feasible_for_plot(
            f["xs"], f["ys"], f["rs"], tol=PLOT_FEASIBILITY_TOL, label=f"gc_01_storyboard[{idx}]"
        )
        ax.set_xlim(-0.53, 0.53)
        ax.set_ylim(-0.53, 0.53)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.add_patch(
            patches.Rectangle((-0.5, -0.5), 1.0, 1.0, linewidth=1.8, edgecolor=C_DARK, facecolor="white")
        )
        xs, ys, rs = f["xs"], f["ys"], f["rs"]
        hl = f["highlight_idx"]
        for i in range(f["n"]):
            norm_r = (float(rs[i]) - r_min_all) / max(r_max_all - r_min_all, 1e-6)
            norm_r = min(max(norm_r, 0.0), 1.0)
            if hl is not None and i == hl:
                fc, ec, lw = C_VERMILION, "#8A2B00", 1.6
            else:
                fc, ec, lw = cmap(0.22 + 0.68 * norm_r), "#1B3B5A", 0.95
            ax.add_patch(
                patches.Circle((float(xs[i]), float(ys[i])), float(rs[i]), facecolor=fc, edgecolor=ec, lw=lw, alpha=0.84)
            )
        if f["pair_edges"]:
            segs = [[(float(xs[i]), float(ys[i])), (float(xs[j]), float(ys[j]))] for i, j in f["pair_edges"]]
            ax.add_collection(LineCollection(segs, colors="#111111", linewidths=0.8, alpha=0.42))
        ax.set_title(ptitle, fontsize=9.6, fontweight="bold", color=C_DARK, pad=7)
        req_3n = 3 * f["n"]
        c_disp = f["verified_meta"]["contacts_lt_3e12"] if f["verified_meta"] else f["contacts"]
        foot = f"半径の合計 Σr = {f['sum_r']:.5f}\n接触 {c_disp} 本（必要なのは {req_3n} 本以上）"
        if f["verified_meta"]:
            foot += "\n重なり 0・2 つの方法で一致 合格"
        ax.set_xlabel(
            foot,
            fontsize=8.3,
            color=C_TEAL if f["verified_meta"] else C_GRAY,
            fontweight="bold" if f["verified_meta"] else "normal",
        )
        for sp in ax.spines.values():
            sp.set_visible(False)

    fig.legend(
        handles=_visual_legend_handles(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.052),
        ncol=3,
        fontsize=8.7,
        frameon=True,
        facecolor="#FAFBFD",
        edgecolor="#CFD8DC",
    )
    fig.text(
        0.5,
        0.012,
        "※ 記録とは関係のない、仕組みの説明用の例です（4×4 格子から自作）。他者座標および Packomania 投稿済み 26 行の座標は一切使用していません。",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color=C_GRAY,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.81, bottom=0.225, wspace=0.08)
    sb_path = FIG_DIR / "gc_01_toy_optimization_storyboard.png"
    fig.savefig(sb_path, dpi=220)
    plt.close(fig)

    meta["gif_path"] = gif_path.as_posix()
    meta["gif_sha256"] = sha256_file(gif_path)
    meta["storyboard_path"] = sb_path.as_posix()
    meta["storyboard_sha256"] = sha256_file(sb_path)
    return meta


def generate_fig2_submitted_26rows() -> dict[str, Any]:
    """図 ②: Packomania 投稿済み 26 行の公開記録に対する上乗せ幅まとめ図を生成する。"""
    sub = json.loads((OUTPUT_DIR / "g5_submission_hp_30d_check.json").read_text(encoding="utf-8"))
    rows = sub["rows"]

    origin_meta = {
        "polished_11": ("既存候補を 30 分再調整して改善（3 行）", C_VERMILION),
        "original_11_unchanged": ("既存候補からそのまま採用（8 行）", C_BLUE),
        "g5_extend": ("第 1 ラウンド探索＋延長で改善（7 行）", C_TEAL),
        "g5_screen_60s": ("第 1 ラウンド 60 秒探索で発見（6 行）", C_SKY),
        "g5_round2_screen_60s": ("第 2 ラウンド無作為抽出で発見（2 行）", C_PURPLE),
    }

    sorted_rows = sorted(rows, key=lambda r: float(r["margin_30d_vs_max_ref"]), reverse=True)

    fig = plt.figure(figsize=(15.0, 8.7), dpi=220)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(
        2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.52, 0.98], hspace=0.30, wspace=0.22
    )
    ax_bar = fig.add_subplot(gs[:, 0])
    ax_scat = fig.add_subplot(gs[0, 1])
    ax_sum = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        "Packomania へ投稿した 26 行の、公開されている記録に対する上乗せ幅",
        fontsize=14.4,
        fontweight="bold",
        color=C_DARK,
        y=0.975,
    )
    # 審査待ち・候補である旨を図上部の目立つ注意帯に明記
    fig.text(
        0.5,
        0.928,
        "審査待ち。新記録ではなく、公開されている記録を上回る候補です（比較: Packomania 2026-11-17 版 & Hillenbrand 2026-12-01 公開版）",
        ha="center",
        va="center",
        fontsize=9.4,
        fontweight="bold",
        color="#7A2E00",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#FFF4E8",
            "edgecolor": C_VERMILION,
            "linewidth": 1.3,
        },
    )

    y_pos = np.arange(len(sorted_rows))
    vals_milli = [float(r["margin_30d_vs_max_ref"]) * 1000.0 for r in sorted_rows]
    colors = [origin_meta[r["origin"]][1] for r in sorted_rows]
    labels = [f"N = {r['n']}" for r in sorted_rows]

    ax_bar.set_facecolor(C_LIGHT_BG)
    ax_bar.grid(axis="x", linestyle="--", alpha=0.45, color="#B0BEC5")
    ax_bar.barh(y_pos, vals_milli, color=colors, height=0.72, edgecolor="white", linewidth=0.5, zorder=3)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(labels, fontsize=8.8)
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0.0, max(vals_milli) * 1.24)
    ax_bar.set_xlabel("最新の公開記録 max(Packomania, Hillenbrand) からの上乗せ幅（× 10⁻³）", fontsize=9.6, color=C_DARK)
    ax_bar.set_title("全 26 行の上乗せ幅（大きい順・すべて公開記録を上回る）", fontsize=10.8, fontweight="bold", color=C_DARK, pad=8)

    for y, v in zip(y_pos, vals_milli, strict=True):
        ax_bar.text(v + 0.045, y, f"+{v:.3f}×10⁻³", va="center", ha="left", fontsize=7.9, color=C_DARK)

    legend_handles = [
        patches.Patch(facecolor=col, edgecolor="none", label=lbl)
        for _, (lbl, col) in origin_meta.items()
    ]
    ax_bar.legend(
        handles=legend_handles,
        loc="lower right",
        fontsize=8.0,
        framealpha=0.95,
        title="見つけた経緯（計 26 行）",
        title_fontsize=8.4,
    )

    ax_scat.set_facecolor(C_LIGHT_BG)
    ax_scat.grid(True, linestyle="--", alpha=0.45, color="#B0BEC5")
    label_offsets: dict[int, tuple[int, int, str]] = {
        1157: (6, 2, "left"),
        1027: (-6, 2, "right"),
        762: (6, 2, "left"),
        1091: (-6, 4, "right"),
        1166: (6, 4, "left"),
        1306: (6, 3, "left"),
        1101: (6, -2, "left"),
        915: (6, 3, "left"),
        741: (-6, -2, "right"),
        856: (6, 3, "left"),
        567: (0, -13, "center"),
        1397: (0, 8, "center"),
    }
    for orig_key, (lbl, col) in origin_meta.items():
        sub_r = [r for r in rows if r["origin"] == orig_key]
        ns = [int(r["n"]) for r in sub_r]
        ys_m = [float(r["margin_30d_vs_max_ref"]) * 1000.0 for r in sub_r]
        ax_scat.scatter(ns, ys_m, s=75, color=col, edgecolors="white", linewidths=0.9, label=lbl, zorder=4)
        for r_item in sub_r:
            rn_i = int(r_item["n"])
            if rn_i in label_offsets:
                dx, dy, ha_i = label_offsets[rn_i]
                ax_scat.annotate(
                    f"N={rn_i}",
                    (rn_i, float(r_item["margin_30d_vs_max_ref"]) * 1000.0),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha_i,
                    fontsize=7.8,
                    color=C_DARK,
                )

    ax_scat.set_xlim(510, 1465)
    ax_scat.set_ylim(0.0, max(vals_milli) * 1.15)
    ax_scat.set_xlabel("円の個数 N（提出範囲: N = 567〜1397）", fontsize=9.4, color=C_DARK)
    ax_scat.set_ylabel("最新の公開記録からの上乗せ幅（× 10⁻³）", fontsize=9.4, color=C_DARK)
    ax_scat.set_title("円の個数 N と上乗せ幅の分布（広い範囲で候補を獲得）", fontsize=10.8, fontweight="bold", color=C_DARK, pad=8)

    ax_sum.axis("off")
    vals_raw = [float(r["margin_30d_vs_max_ref"]) for r in rows]
    packo_raw = [float(r["margin_30d_vs_packomania"]) for r in rows]
    summary_txt = (
        "【26 行の要約とステータス】\n\n"
        f"• 状態           : 2026-12-05 投稿済み・審査待ち\n"
        "                   （新記録ではなく、公開されている記録を上回る候補）\n"
        f"• 対象範囲       : N = {min(r['n'] for r in rows)} 〜 {max(r['n'] for r in rows)}（計 26 行）\n"
        f"• 対最新公開記録 : 中央値 +{np.median(vals_raw)*1000:.3f}×10⁻³ / 最大 +{np.max(vals_raw)*1000:.3f}×10⁻³ (N=1157)\n"
        f"• 対公式表単独   : 中央値 +{np.median(packo_raw)*1000:.3f}×10⁻³ / 最大 +{np.max(packo_raw)*1000:.2f}×10⁻³ (N=741)\n"
        "• 厳密確認       : 26/26 重なりゼロ・必要な接触数（3N 本以上）・2 方法一致\n"
        "• 独立検証       : 26/26 別の AI による独立検証済み（8 + 16 + 2）"
    )
    ax_sum.text(
        0.02,
        0.96,
        summary_txt,
        transform=ax_sum.transAxes,
        va="top",
        ha="left",
        fontsize=8.4,
        linespacing=1.42,
        color=C_DARK,
        bbox={
            "boxstyle": "round,pad=0.58",
            "facecolor": "#FAFBFD",
            "edgecolor": C_BLUE,
            "linewidth": 1.6,
        },
    )

    fig.text(
        0.5,
        0.012,
        "※ 出典: outputs/g5_submission_hp_30d_check.json & outputs/g5_indep_verify_manifest.json（座標非掲載）。審査待ちの先着提出が存在するため、表に載るまで「新記録」とは断定しません。",
        ha="center",
        va="bottom",
        fontsize=8.1,
        color=C_GRAY,
    )
    fig.subplots_adjust(left=0.075, right=0.975, top=0.870, bottom=0.082)
    out_path = FIG_DIR / "gc_02_submitted_26rows_gains.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return {"path": out_path.as_posix(), "sha256": sha256_file(out_path)}


def generate_fig3_win_and_refutation() -> dict[str, Any]:
    """図 ③: 事前登録で白黒をつけた 2 つの対照実験（G3 主判定の勝利 vs 第 2 ラウンドの仮説反証）。"""
    g3 = json.loads((OUTPUT_DIR / "g3_eval_15rows_results.json").read_text(encoding="utf-8"))
    exp1 = json.loads((OUTPUT_DIR / "exp1_eval_ablation_arm0p_slp.json").read_text(encoding="utf-8"))
    exp2 = json.loads((OUTPUT_DIR / "exp2_eval_multiseed_results.json").read_text(encoding="utf-8"))
    r2_comp = json.loads((OUTPUT_DIR / "g5_round2_comparison.json").read_text(encoding="utf-8"))
    r2_proto = json.loads((OUTPUT_DIR / "g5_round2_protocol.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(15.2, 7.8), dpi=220)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.0, 1.05], hspace=0.44, wspace=0.26)
    ax_g3 = fig.add_subplot(gs[:, 0])
    ax_r2_top = fig.add_subplot(gs[0, 1])
    ax_r2_bot = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        "実験前にルールを固定して白黒をつけた 2 つの比較：主判定の勝利（左）と仮説の反証（右）",
        fontsize=13.8,
        fontweight="bold",
        color=C_DARK,
        y=0.975,
    )

    exp1_rows = sorted(exp1["rows"], key=lambda r: float(r["total_arm1_minus_arm0p"]), reverse=True)
    y_pos = np.arange(len(exp1_rows))
    rob_vals = np.array([float(r["robustness_arm0p_slp_minus_arm0p"]) for r in exp1_rows])
    esc_vals = np.array([float(r["escape_arm1_minus_arm0p_slp"]) for r in exp1_rows])
    tot_vals = np.array([float(r["total_arm1_minus_arm0p"]) for r in exp1_rows])
    y_labels = [f"N = {r['n']}" for r in exp1_rows]

    ax_g3.set_facecolor(C_LIGHT_BG)
    ax_g3.grid(axis="x", linestyle="--", alpha=0.45, color="#B0BEC5")

    bar_h = 0.36
    ax_g3.barh(
        y_pos - bar_h / 2,
        rob_vals,
        height=bar_h,
        color=C_BLUE,
        label="収束を安定させる工夫の寄与（平均 81.2%）",
        zorder=3,
    )
    ax_g3.barh(
        y_pos + bar_h / 2,
        esc_vals,
        height=bar_h,
        color=C_ORANGE,
        label="行き詰まりから抜ける工夫の寄与（平均 18.8%）",
        zorder=3,
    )
    ax_g3.scatter(
        tot_vals,
        y_pos,
        color=C_DARK,
        marker="D",
        s=36,
        zorder=5,
        label="合計の差：AI 設計法 − 固定基準法（事前登録の本番判定）",
    )
    ax_g3.axvline(0.0, color=C_DARK, linewidth=1.0, zorder=2)
    ax_g3.axvline(0.05, color=C_VERMILION, linestyle="--", linewidth=1.6, zorder=4)
    ax_g3.text(
        0.065,
        len(exp1_rows) - 0.15,
        "勝利ライン 0.05（12/15 勝・合格下限ちょうど）",
        fontsize=8.0,
        color=C_VERMILION,
        fontweight="bold",
        va="bottom",
        ha="left",
    )

    ax_g3.set_yticks(y_pos)
    ax_g3.set_yticklabels(y_labels, fontsize=9)
    ax_g3.invert_yaxis()
    ax_g3.set_xlim(-0.72, 1.18)
    ax_g3.set_xlabel("基準の隙間半径で割って揃えた改善差（右に行くほど AI 設計法が優位）", fontsize=9.3, color=C_DARK)
    ax_g3.set_title(
        f"【事前登録の本番比較＋事後分析】テスト用 15 行（各 60 秒・交互順）\n"
        f"主判定: {g3['wins_tau_ge_005']}/15 勝（片側符号検定 p = {g3['sign_test_exact_p_fraction']} = {g3['sign_test_exact_p_value']:.4f}）",
        fontsize=10.3,
        fontweight="bold",
        color=C_DARK,
        pad=8,
    )

    for y, rv, ev, tv in zip(y_pos, rob_vals, esc_vals, tot_vals, strict=True):
        mark = "勝" if tv >= 0.05 else "非勝"
        col_m = C_TEAL if tv >= 0.05 else C_GRAY
        right_edge = max(float(rv), float(ev), float(tv), 0.05)
        ax_g3.text(
            right_edge + 0.03,
            y,
            f"{tv:+.2f} ({mark})",
            va="center",
            ha="left",
            fontsize=7.7,
            color=col_m,
            fontweight="bold",
        )

    s_wins = [s["wins_tau_ge_005"] for s in exp2["per_seed_summaries"]]
    s_ps = [s["exact_p_value"] for s in exp2["per_seed_summaries"]]
    ms_box = (
        "【事後の追加確認】\n"
        f"・安定化の寄与: {exp1['robustness_mean']:.3f} (81.2%)\n"
        f"・脱出の寄与  : {exp1['escape_mean']:.3f} (18.8%)\n"
        f"・乱数 1 (本番): {s_wins[0]}/15 (p={s_ps[0]:.3f})\n"
        f"・乱数 2 (追試): {s_wins[1]}/15 (p={s_ps[1]:.3f})\n"
        f"・乱数 3 (追試): {s_wins[2]}/15 (p={s_ps[2]:.3f})"
    )
    ax_g3.text(
        0.02,
        0.97,
        ms_box,
        transform=ax_g3.transAxes,
        va="top",
        ha="left",
        fontsize=7.8,
        color=C_DARK,
        bbox={"boxstyle": "round,pad=0.42", "facecolor": "white", "edgecolor": C_BLUE, "alpha": 0.95},
    )
    ax_g3.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.105),
        ncol=1,
        fontsize=8.0,
        framealpha=0.95,
    )

    # 右上: 第 2 ラウンド主判定
    t_hits = int(r2_comp["targeted"]["hits"])
    r_hits = int(r2_comp["random"]["hits"])
    t_rate = 100.0 * t_hits / 45.0
    r_rate = 100.0 * r_hits / 45.0
    p_two = float(r2_comp["fisher_exact_two_sided"]["p_value"])
    p_one = float(r2_comp["fisher_exact_one_sided_targeted_gt_random"]["p_value"])

    ax_r2_top.set_facecolor(C_LIGHT_BG)
    ax_r2_top.grid(axis="y", linestyle="--", alpha=0.45, color="#B0BEC5")
    x_arm = np.array([0, 1])
    bars_r2 = ax_r2_top.bar(
        x_arm,
        [t_rate, r_rate],
        width=0.52,
        color=[C_VERMILION, C_TEAL],
        edgecolor="white",
        linewidth=1.0,
        zorder=3,
    )
    ax_r2_top.set_xticks(x_arm)
    ax_r2_top.set_xticklabels(["狙い撃ち群\n（理論より低い 45 行）", "無作為群\n（くじ引き 45 行）"], fontsize=9)
    ax_r2_top.set_ylim(0.0, 8.2)
    ax_r2_top.set_ylabel("公開記録を上回った割合（%）", fontsize=9.1, color=C_DARK)
    ax_r2_top.set_title(
        "【事前登録・仮説の反証】第 2 ラウンド対照比較\n（未試行 912 行から 45 行ずつ・60 秒交互実行）",
        fontsize=10.1,
        fontweight="bold",
        color=C_DARK,
        pad=7,
    )
    for bar, rate, detail in zip(
        bars_r2,
        [t_rate, r_rate],
        ["0/45 (0.0%)", "2/45 (4.4%)\nN = 567, 856"],
        strict=True,
    ):
        ax_r2_top.text(
            bar.get_x() + bar.get_width() / 2,
            rate + 0.3,
            detail,
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=C_DARK,
        )

    ax_r2_top.text(
        0.04,
        0.92,
        f"フィッシャー正確検定\n両側 p = {p_two:.4f} / 片側 p = {p_one:.4f}\n→ 狙い撃ち仮説は支持されず（棄却）",
        transform=ax_r2_top.transAxes,
        va="top",
        ha="left",
        fontsize=8.2,
        fontweight="bold",
        color=C_VERMILION,
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#FFF5F0", "edgecolor": C_VERMILION, "alpha": 0.96},
    )

    # 右下: 事後の原因分析
    t_rows = [r for r in r2_comp["rows"] if r["arm"] == "targeted"]
    r_rows = [r for r in r2_comp["rows"] if r["arm"] == "random"]
    t_imp_pct = 100.0 * sum(float(r["gain_vs_official_50d"]) > 1e-4 for r in t_rows) / 45.0
    r_imp_pct = 100.0 * sum(float(r["gain_vs_official_50d"]) > 1e-4 for r in r_rows) / 45.0
    _, p_mwu_gain = stats.mannwhitneyu(
        [float(r["gain_vs_official_50d"]) for r in t_rows],
        [float(r["gain_vs_official_50d"]) for r in r_rows],
        alternative="two-sided",
    )

    sched = r2_proto["interleaved_schedule"]
    t_hl = [float(r["hill_lead_over_packo"]) for r in sched if r["arm"] == "targeted"]
    r_hl = [float(r["hill_lead_over_packo"]) for r in sched if r["arm"] == "random"]
    t_close_pct = 100.0 * sum(x < 0.001 for x in t_hl) / 45.0
    r_close_pct = 100.0 * sum(x < 0.001 for x in r_hl) / 45.0
    _, p_mwu_hl = stats.mannwhitneyu(t_hl, r_hl, alternative="two-sided")

    ax_r2_bot.set_facecolor(C_LIGHT_BG)
    ax_r2_bot.grid(axis="y", linestyle="--", alpha=0.45, color="#B0BEC5")
    x_cat = np.array([0, 1])
    w = 0.34
    b1 = ax_r2_bot.bar(x_cat - w / 2, [t_imp_pct, t_close_pct], width=w, color=C_VERMILION, label="狙い撃ち群 (45 行)", zorder=3)
    b2 = ax_r2_bot.bar(x_cat + w / 2, [r_imp_pct, r_close_pct], width=w, color=C_TEAL, label="無作為群 (45 行)", zorder=3)

    ax_r2_bot.set_xticks(x_cat)
    ax_r2_bot.set_xticklabels(
        [
            f"元の公開配置から伸びた割合\n(> 0.0001, 検定 p={p_mwu_gain:.3f})",
            f"先行記録との差が小さい割合\n(< 0.001 で射程内, 検定 p={p_mwu_hl:.3f})",
        ],
        fontsize=8.4,
    )
    ax_r2_bot.set_ylim(0.0, 92.0)
    ax_r2_bot.set_ylabel("該当行の割合（%）", fontsize=9.1, color=C_DARK)
    ax_r2_bot.set_title(
        "【事後の原因分析】なぜ狙い撃ちが 0/45 だったか\n（伸びしろは大きいが、先行研究者の壁も厚く 60 秒では届かず）",
        fontsize=9.7,
        fontweight="bold",
        color=C_DARK,
        pad=7,
    )
    for bars_grp, counts in zip((b1, b2), ([31, 0], [17, 10]), strict=True):
        for bar, cnt in zip(bars_grp, counts, strict=True):
            h = bar.get_height()
            ax_r2_bot.text(
                bar.get_x() + bar.get_width() / 2,
                h + 2.0,
                f"{cnt}/45\n({h:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=7.9,
                fontweight="bold",
                color=C_DARK,
            )
    ax_r2_bot.legend(loc="upper right", fontsize=8.0, framealpha=0.94)

    fig.text(
        0.5,
        0.012,
        "※ 出典: outputs/g3_eval_15rows_results.json, exp1_eval_ablation_arm0p_slp.json, exp2_eval_multiseed_results.json, g5_round2_comparison.json, g5_round2_protocol.json",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color=C_GRAY,
    )
    fig.subplots_adjust(left=0.06, right=0.975, top=0.865, bottom=0.19)
    out_path = FIG_DIR / "gc_03_preregistered_win_and_refutation.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return {"path": out_path.as_posix(), "sha256": sha256_file(out_path)}


def generate_fig4_audit_workflow_and_errors() -> dict[str, Any]:
    """図 ④: 「AI の結果をどう疑ったか」手続きパイプライン＆誤り記録全 8 件（related_work.md 第 3.3 節準拠）。"""
    fig, ax = plt.subplots(figsize=(15.6, 9.2), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 100.0)
    ax.axis("off")

    ax.text(
        50.0,
        96.5,
        "「AI の結果をどう疑ったか」：事前登録・独立検証の流れと、見つかった誤り全 8 件の分類",
        ha="center",
        va="center",
        fontsize=14.4,
        fontweight="bold",
        color=C_DARK,
    )
    ax.text(
        50.0,
        92.5,
        "最大の教訓：数値の正しさは検証プログラムが 100% 守ったが、誤りは文章・実装・手順・出典・監督側で起き、独立検証と監査がそれを検出した",
        ha="center",
        va="center",
        fontsize=9.6,
        color=C_GRAY,
    )

    # 上段: 5 段階パイプライン（非専門家向けに言い換え）
    ax.text(
        2.5,
        86.3,
        "A. 事前登録から独立検証・投稿までの 5 段階（全段階を履歴と改ざん検知ハッシュで固定）",
        ha="left",
        va="center",
        fontsize=10.8,
        fontweight="bold",
        color=C_DARK,
    )

    stages = [
        (
            "1. 公開表の点検 & 事前登録",
            "・Packomania 全 5,112 行を点検\n・明らかな不整合 127 行を発見\n・実験前に勝敗ルールを\n  文書化し commit で固定",
            C_BLUE,
        ),
        (
            "2. 開発用と本番用を分離",
            "・開発用 8 行だけで 8 案を比較\n・最良手法のコードを凍結\n・本番用 15 行は 1 回限り評価\n  （12/15 勝, p=0.0176）",
            C_SKY,
        ),
        (
            "3. 検証前の予想台帳",
            "・検査の前に毎回予想を追記\n・本番系台帳: 986 件\n・探索系台帳: 251 件\n・改ざん検知チェック全件 OK",
            C_ORANGE,
        ),
        (
            "4. 2 つの方法で厳密確認",
            "・正確な分数計算（Fraction）\n・80 桁の高精度計算（mpmath）\n・重なり 0・必要接触数 3N 以上\n・2 方法の食い違い 0 件",
            C_TEAL,
        ),
        (
            "5. 別 AI で独立検証 → 投稿",
            "・Claude 側が仕様から独立実装\n・135 ファイル数値不一致 0 件\n・全 26 行を独立検証済み\n・12/5 投稿（審査待ち候補）",
            C_PURPLE,
        ),
    ]

    box_w = 16.8
    box_h = 21.2
    y_top = 61.8
    xs_left = [2.5 + i * 19.55 for i in range(5)]

    for i, ((title, body, col), x0) in enumerate(zip(stages, xs_left, strict=True)):
        ax.add_patch(
            patches.FancyBboxPatch(
                (x0, y_top),
                box_w,
                box_h,
                boxstyle="round,pad=0.45,rounding_size=1.3",
                facecolor="#FAFBFD",
                edgecolor=col,
                linewidth=2.0,
                zorder=2,
            )
        )
        ax.add_patch(
            patches.FancyBboxPatch(
                (x0, y_top + box_h - 5.0),
                box_w,
                5.0,
                boxstyle="round,pad=0.45,rounding_size=1.1",
                facecolor=col,
                edgecolor="none",
                zorder=3,
            )
        )
        ax.text(
            x0 + box_w / 2,
            y_top + box_h - 2.5,
            title,
            ha="center",
            va="center",
            fontsize=8.7,
            fontweight="bold",
            color="white",
            zorder=4,
        )
        ax.text(
            x0 + 0.85,
            y_top + box_h - 7.0,
            body,
            ha="left",
            va="top",
            fontsize=7.9,
            color=C_DARK,
            linespacing=1.40,
            zorder=4,
        )
        if i < 4:
            ax.annotate(
                "",
                xy=(xs_left[i + 1] - 0.65, y_top + box_h / 2),
                xytext=(x0 + box_w + 0.65, y_top + box_h / 2),
                arrowprops={"arrowstyle": "-|>", "color": C_GRAY, "lw": 2.0, "mutation_scale": 14},
                zorder=5,
            )

    # 下段: 数値の正しさ（左）＋ 誤り全 8 件（中央: Gemini 側 6 件、右上下: 両方 1 件＋監督側 1 件）
    ax.text(
        2.5,
        55.0,
        "B. 検証器が守れた領域と、docs/related_work.md（第 3.3 節）に記録した誤り全 8 件（Gemini 6 件・両方 1 件・監督側 1 件）",
        ha="left",
        va="center",
        fontsize=10.6,
        fontweight="bold",
        color=C_DARK,
    )

    def _draw_card(
        x0: float,
        y0: float,
        w: float,
        h: float,
        title: str,
        col: str,
        bg: str,
        body: str,
        title_fs: float = 8.9,
        body_fs: float = 7.85,
    ) -> None:
        hdr_h = 4.9
        ax.add_patch(
            patches.FancyBboxPatch(
                (x0, y0),
                w,
                h,
                boxstyle="round,pad=0.5,rounding_size=1.2",
                facecolor=bg,
                edgecolor=col,
                linewidth=2.0,
                zorder=2,
            )
        )
        ax.add_patch(
            patches.FancyBboxPatch(
                (x0, y0 + h - hdr_h),
                w,
                hdr_h,
                boxstyle="round,pad=0.5,rounding_size=1.0",
                facecolor=col,
                edgecolor="none",
                zorder=3,
            )
        )
        ax.text(
            x0 + w / 2,
            y0 + h - hdr_h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            color="white",
            zorder=4,
        )
        ax.text(
            x0 + 0.95,
            y0 + h - hdr_h - 1.6,
            body,
            ha="left",
            va="top",
            fontsize=body_fs,
            color=C_DARK,
            linespacing=1.38,
            zorder=4,
        )

    c_w = 30.2
    c_h = 47.0
    c_y = 5.0

    # 左カード: 数値の正しさ（0 件）
    _draw_card(
        2.5,
        c_y,
        c_w,
        c_h,
        "数値の正しさ（検証プログラムが防御）",
        C_TEAL,
        "#F0FAF6",
        (
            "【結果：数値の食い違い 0 件・破損 0 件】\n\n"
            "• 別 AI による独立検証（135 ファイル・\n"
            "  145 項目）で数値の食い違い 0 件\n\n"
            "• 投稿 26 行はすべて重なりゼロ・\n"
            "  必要な接触数（3N 本以上）・\n"
            "  2 つの方法で一致を確認済み\n\n"
            "• 凍結コード 7 本・予想台帳・\n"
            "  日付証明 v1〜v3 の破損 0 件\n\n"
            "→ 機械で判定できる「数値の正しさ」は\n"
            "   極めて高い信頼性で守れた"
        ),
    )

    # 中央カード: Gemini 側 6 件 (#1〜#5, #8)
    _draw_card(
        34.9,
        c_y,
        c_w,
        c_h,
        "Gemini 側の誤り（6 件: #1〜#5, #8）",
        C_VERMILION,
        "#FFF6F2",
        (
            "#1 [文章] 12 桁についての言い過ぎ:\n"
            "   「一般的崩壊の証明」→「3/3 不合格」へ撤回済み\n"
            "#2 [実装] 基準法 Arm0′ の欠陥を 2 回修正:\n"
            "   開発用データ N=1014 の診断で欠陥を発見・修正\n"
            "#3 [文章] 対象行の名前の逆転（5 箇所）:\n"
            "   「非単調性違反行」→「単調性成立行」へ訂正\n"
            "#4 [文章] 無作為比較なしの有効性断定:\n"
            "   「狙い撃ちが極めて有効」を撤回 → 第 2 ラウンド\n"
            "   対照実験で外れた（0/45 対 2/45, p=0.494）\n"
            "#5 [手順] 停止規則の違反:\n"
            "   テスト失敗で止まらず（5 回）／停止分岐で「完了」印\n"
            "#8 [実装・図] 説明アニメ途中配置の重なり:\n"
            "   4.5×10⁻³ 重なった配置を描画 → 独立検証が発見・修正"
        ),
        body_fs=7.35,
    )

    # 右上カード: Gemini と監督側の両方 1 件 (#6)
    gap_r = 2.4
    top_h = 19.6
    bot_h = c_h - top_h - gap_r
    _draw_card(
        67.3,
        c_y + bot_h + gap_r,
        c_w,
        top_h,
        "Gemini と監督側の両方（1 件: #6）",
        C_ORANGE,
        "#FFFBF0",
        (
            "#6 [出典] 上界 √(N/(2√3)) の出典誤認:\n"
            "   ・補題から導いた上界を Agarwal 論文の記載\n"
            "     として扱い、監督側も確かめず「既知」と記述\n"
            "   ・原論文に一般の N の記載はなく「補題から導出\n"
            "     （論文に一般の N の記述はない）」へ訂正"
        ),
        title_fs=8.8,
        body_fs=7.75,
    )

    # 右下カード: 監督側 1 件 (#7)
    _draw_card(
        67.3,
        c_y,
        c_w,
        bot_h,
        "監督側の誤り（1 件: #7）",
        C_PURPLE,
        "#FCF4F8",
        (
            "#7 [助言した Claude と渡した人間]:\n"
            "   ・事前登録の定義では正しかった成功数 8\n"
            "     （N=671 を含む）を「誤り」と判断し、\n"
            "     定義を結果の後に書き換えさせた (928aa4c)\n"
            "   ・独立検証が見つけ、原定義（4/10・8/10）へ\n"
            "     戻したうえで事後分類（0/10・7/10）を別項目化\n"
            "→ 助言・監督する側も誤るため独立検証が不可欠"
        ),
        title_fs=8.8,
        body_fs=7.75,
    )

    ax.text(
        50.0,
        1.4,
        "※ 出典: docs/preregistration.md, docs/related_work.md 第 3.3 節（誤り全 8 件）, outputs/stage_c_rn_analysis.json, logs/arm1_claims_chain.jsonl, logs/g5_claims_chain.jsonl",
        ha="center",
        va="center",
        fontsize=7.8,
        color=C_GRAY,
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    out_path = FIG_DIR / "gc_04_audit_workflow_and_errors.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return {"path": out_path.as_posix(), "sha256": sha256_file(out_path)}


def main() -> None:
    """Gemini Challenge 用の 4 種の図・GIF を一括生成しマニフェストを保存する。"""
    verify_frozen_code_hashes()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    font_used = configure_japanese_font()

    m1 = generate_fig1_toy_gif_and_storyboard()
    m2 = generate_fig2_submitted_26rows()
    m3 = generate_fig3_win_and_refutation()
    m4 = generate_fig4_audit_workflow_and_errors()

    manifest = {
        "gate": "GEMINI_CHALLENGE_VISUALS_GENERATED",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "font_used": font_used,
        "third_party_or_submitted_coordinates_plotted": False,
        "error_log_reconciliation": {
            "source": "docs/related_work.md Section 3.3 (#1-#8)",
            "gemini_6_items": [
                "#1 Gemini（文章）: 12 桁についての言い過ぎ",
                "#2 Gemini（実装）: Arm0′ の欠陥を dev N=1014 で 2 回修正",
                "#3 Gemini（文章）: 対象行の名前の逆転",
                "#4 Gemini（文章）: 無作為比較なしの有効性断定",
                "#5 Gemini（手順）: テスト失敗で止まらず・停止分岐で完了印",
                "#8 Gemini（実装・図）: 説明用アニメーション途中の 1 段階に 4.5×10⁻³ 重なった配置を選んでいた（独立検証が発見・修正）",
            ],
            "both_gemini_and_supervisor_1_item": [
                "#6 Gemini と監督側（出典）: 補題から導いた上界を Agarwal 論文の記載・既知として扱った",
            ],
            "supervisor_1_item": [
                "#7 監督側（助言した Claude と渡した人間）: 事前登録定義では正しい成功数 8（N=671 を含む）を誤りと判断し事後に定義を書き換えさせた",
            ],
        },
        "seed_selection": {
            "rule": "max_final_sum_among_verified_candidates (tie-break: earlier candidate)",
            "candidates": [20261205, 20261206, 20261207, 42, 77],
            "previous_seed": 20261205,
            "selected_seed": int(m1["verified"]["seed"]),
            "reason": "feasibility gate (overlap <= 1e-9) rejects 20261205-20261207",
        },
        "fig1_toy_demo": m1,
        "fig2_submitted_26rows": m2,
        "fig3_win_and_refutation": m3,
        "fig4_audit_workflow_and_errors": m4,
    }
    man_path = OUTPUT_DIR / "gemini_challenge_visuals_manifest.json"
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"VISUALS_DONE font={font_used}")
    print(f"  fig1 gif        : {m1['gif_path']} sha256={m1['gif_sha256']}")
    print(f"  fig1 storyboard : {m1['storyboard_path']} sha256={m1['storyboard_sha256']}")
    print(
        f"  fig1 toy stats  : N=16({m1['sum_r_grid16']:.6f}) -> +1({m1['sum_r_insert17']:.6f}) "
        f"-> final({m1['sum_r_final_a_prime']:.6f}), contacts={m1['verified']['contacts_lt_3e12']}/51, "
        f"zero_tol={m1['verified']['zero_tol_pass']}, agree={m1['verified']['impl_agree']}"
    )
    print(f"  fig2 26rows     : {m2['path']} sha256={m2['sha256']}")
    print(f"  fig3 win/refute : {m3['path']} sha256={m3['sha256']}")
    print(f"  fig4 workflow   : {m4['path']} sha256={m4['sha256']}")
    print(f"  manifest        : {man_path.as_posix()} sha256={sha256_file(man_path)}")


if __name__ == "__main__":
    main()
