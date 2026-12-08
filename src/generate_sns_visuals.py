"""note・X・Instagram 向けの文字少なめ「ぱっと見」視覚資料 4 種（GIF 1 点＋PNG 4 点）を生成する。

方針:
- 既存の詳報版 `gc_01`〜`gc_04` には一切触れず、別名 `outputs/figures/sns_*` に保存する。
- スマホ画面でも 1〜2 秒で要点が伝わるよう、大きな見出し数字・余白・最小限の文字数で構成する。
- 他者座標および投稿済み 26 行の座標は一切描画しない。
- 数値はすべてリポジトリ内の確定済み成果物 JSON から読み込む。
"""

from __future__ import annotations

import hashlib
import io
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.collections import LineCollection
from PIL import Image

from src.exploratory_eval_ablation import verify_frozen_code_hashes
from src.generate_gemini_challenge_visuals import (
    build_synthetic_toy_trajectory,
    configure_japanese_font,
)
from src.plot_feasibility import PLOT_FEASIBILITY_TOL, assert_feasible_for_plot

OUTPUT_DIR = Path("outputs")
FIG_DIR = OUTPUT_DIR / "figures"

# Modern editorial Okabe-Ito inspired palette
C_NAVY = "#182433"
C_SLATE = "#5B6B7C"
C_BG = "#FFFFFF"
C_PANEL = "#F5F7FA"
C_GRID = "#DCE3EC"
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_ORANGE = "#E69F00"
C_CORAL = "#D55E00"
C_PURPLE = "#CC79A7"
C_MUTED = "#B8C4D0"


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 を返す。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _render_sns_toy_frame(
    frames: list[dict[str, Any]],
    frame_idx: int,
    r_min_all: float,
    r_max_all: float,
) -> Image.Image:
    """ミニマル版 GIF の 1 フレームを描画する。"""
    f = frames[frame_idx]
    fig = plt.figure(figsize=(9.6, 6.4), dpi=135)
    fig.patch.set_facecolor(C_BG)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.14)
    ax_sq = fig.add_subplot(gs[0, 0])
    ax_info = fig.add_subplot(gs[0, 1])

    # シンプルな見出し（1 行）
    fig.text(
        0.05,
        0.935,
        "正方形に円を詰めて、半径の合計を最大にする",
        fontsize=15.5,
        fontweight="bold",
        color=C_NAVY,
        va="center",
        ha="left",
    )

    # ステップ短ラベル
    if frame_idx == 0:
        step_lbl, step_col = "① 同じ円を並べる（16 個）", C_SLATE
    elif frame_idx <= 3:
        step_lbl, step_col = "② 隙間に 1 個足す（17 個）", C_CORAL
    elif frame_idx < len(frames) - 1:
        step_lbl, step_col = "③ 大きさも変えて押し広げる", C_BLUE
    else:
        step_lbl, step_col = "④ 完成：重なりゼロを厳密確認", C_TEAL

    fig.text(
        0.05,
        0.875,
        step_lbl,
        fontsize=11.5,
        fontweight="bold",
        color="white",
        va="center",
        ha="left",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": step_col, "edgecolor": "none"},
    )

    # 左: 正方形と円
    ax_sq.set_xlim(-0.53, 0.53)
    ax_sq.set_ylim(-0.53, 0.53)
    ax_sq.set_aspect("equal")
    ax_sq.axis("off")
    ax_sq.add_patch(
        patches.Rectangle((-0.5, -0.5), 1.0, 1.0, linewidth=2.6, edgecolor=C_NAVY, facecolor="#FAFBFD", zorder=1)
    )

    cmap = plt.get_cmap("YlGnBu")
    xs, ys, rs = f["xs"], f["ys"], f["rs"]
    assert_feasible_for_plot(
        xs, ys, rs, tol=PLOT_FEASIBILITY_TOL, label=f"sns_01_gif[{frame_idx}]"
    )
    hl = f["highlight_idx"]
    for i in range(f["n"]):
        norm_r = (float(rs[i]) - r_min_all) / max(r_max_all - r_min_all, 1e-6)
        norm_r = min(max(norm_r, 0.0), 1.0)
        if hl is not None and i == hl:
            fc, ec, lw = C_CORAL, "#8A2B00", 2.0
        else:
            fc, ec, lw = cmap(0.24 + 0.66 * norm_r), "#1C3550", 1.2
        ax_sq.add_patch(
            patches.Circle((float(xs[i]), float(ys[i])), float(rs[i]), facecolor=fc, edgecolor=ec, lw=lw, alpha=0.88, zorder=2)
        )

    if f["pair_edges"]:
        segs = [[(float(xs[i]), float(ys[i])), (float(xs[j]), float(ys[j]))] for i, j in f["pair_edges"]]
        ax_sq.add_collection(LineCollection(segs, colors=C_NAVY, linewidths=0.9, alpha=0.32, zorder=3))

    if f["verified_meta"] is not None:
        ax_sq.text(
            0.0,
            0.0,
            "重なり 0\n厳密確認 OK",
            ha="center",
            va="center",
            fontsize=15.0,
            fontweight="bold",
            color="white",
            bbox={
                "boxstyle": "round,pad=0.55",
                "facecolor": C_TEAL,
                "edgecolor": "white",
                "linewidth": 2.2,
                "alpha": 0.94,
            },
            zorder=6,
        )

    # 右上: 大きな数字表示 + 右下: シンプルな上昇グラフ
    ax_info.axis("off")
    ax_info.set_xlim(0, 1)
    ax_info.set_ylim(0, 1)

    ax_info.text(0.05, 0.92, "半径の合計（大きいほど勝ち）", fontsize=10.5, color=C_SLATE, va="top")
    ax_info.text(
        0.05,
        0.82,
        f"{f['sum_r']:.4f}",
        fontsize=34.0,
        fontweight="bold",
        color=step_col,
        va="top",
    )
    gain = f["sum_r"] - frames[0]["sum_r"]
    gain_str = f"最初より +{gain:.4f}" if gain > 1e-6 else "スタート地点（16 個）"
    ax_info.text(0.05, 0.64, gain_str, fontsize=11.5, fontweight="bold", color=C_NAVY, va="top")

    # 埋め込みミニ推移グラフ
    ax_sub = fig.add_axes((0.555, 0.17, 0.39, 0.34))
    ax_sub.set_facecolor(C_PANEL)
    sums_all = [fr["sum_r"] for fr in frames]
    ax_sub.plot(range(frame_idx + 1), sums_all[: frame_idx + 1], color=step_col, linewidth=3.2)
    ax_sub.scatter([frame_idx], [f["sum_r"]], color=step_col, s=90, edgecolors="white", linewidths=1.5, zorder=5)
    ax_sub.axhline(frames[0]["sum_r"], color=C_MUTED, linestyle="--", linewidth=1.2)
    ax_sub.set_xlim(-0.4, len(frames) - 0.3)
    ax_sub.set_ylim(1.985, 2.118)
    ax_sub.set_xticks([])
    ax_sub.set_yticks([2.00, 2.05, 2.10])
    ax_sub.tick_params(labelsize=9.5, colors=C_SLATE)
    for sp in ("top", "right"):
        ax_sub.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_sub.spines[sp].set_color(C_GRID)
    ax_sub.grid(axis="y", color=C_GRID, linestyle="--", alpha=0.7)

    # ごく短いフッター
    fig.text(
        0.5,
        0.035,
        "色＝円の大きさ（濃い青ほど大・橙＝追加円）  |  ※ 仕組み説明用の自作例（N=16→17、記録とは無関係）",
        ha="center",
        va="center",
        fontsize=8.6,
        color=C_SLATE,
    )

    fig.subplots_adjust(left=0.04, right=0.96, top=0.81, bottom=0.10)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=135)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=256)


def generate_sns_fig1() -> dict[str, Any]:
    """SNS ①: ミニマル GIF ＋ 3 コマ静止画を生成する。"""
    frames, meta = build_synthetic_toy_trajectory()
    r_min_all = min(float(np.min(fr["rs"])) for fr in frames)
    r_max_all = max(float(np.max(fr["rs"])) for fr in frames)

    pil_frames: list[Image.Image] = []
    durations: list[int] = []
    n_f = len(frames)
    for idx in range(n_f):
        pil_frames.append(_render_sns_toy_frame(frames, idx, r_min_all, r_max_all))
        if idx == 0:
            durations.append(1200)
        elif idx == 3:
            durations.append(1250)
        elif idx == n_f - 1:
            durations.append(2500)
        else:
            durations.append(290)

    gif_path = FIG_DIR / "sns_01_problem_and_demo.gif"
    pil_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )

    # 3 コマ静止画（①並べる → ②隙間に足す → ③大きさと位置を調整・完成）
    pick3 = [0, 3, len(frames) - 1]
    titles3 = ["① 並べる（16 個）", "② 隙間に足す（17 個）", "③ 調整して完成（重なり 0）"]
    cols3 = [C_SLATE, C_CORAL, C_TEAL]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.6), dpi=200)
    fig.patch.set_facecolor(C_BG)
    fig.text(
        0.5,
        0.93,
        "正方形に円を詰めて、半径の合計を最大にする",
        ha="center",
        va="center",
        fontsize=18.0,
        fontweight="bold",
        color=C_NAVY,
    )
    fig.text(
        0.5,
        0.865,
        "ルールは単純。でも円が増えると最適解は誰も知らない（仕組みの説明用・自作例）",
        ha="center",
        va="center",
        fontsize=10.5,
        color=C_SLATE,
    )

    cmap = plt.get_cmap("YlGnBu")
    for ax, idx, t3, c3 in zip(axes, pick3, titles3, cols3, strict=True):
        f = frames[idx]
        ax.set_xlim(-0.53, 0.53)
        ax.set_ylim(-0.53, 0.53)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.add_patch(
            patches.Rectangle((-0.5, -0.5), 1.0, 1.0, linewidth=2.4, edgecolor=C_NAVY, facecolor="#FAFBFD")
        )
        xs, ys, rs = f["xs"], f["ys"], f["rs"]
        assert_feasible_for_plot(
            xs, ys, rs, tol=PLOT_FEASIBILITY_TOL, label=f"sns_01_3step[{idx}]"
        )
        hl = f["highlight_idx"]
        for i in range(f["n"]):
            norm_r = (float(rs[i]) - r_min_all) / max(r_max_all - r_min_all, 1e-6)
            norm_r = min(max(norm_r, 0.0), 1.0)
            fc = C_CORAL if (hl is not None and i == hl) else cmap(0.24 + 0.66 * norm_r)
            ec = "#8A2B00" if (hl is not None and i == hl) else "#1C3550"
            ax.add_patch(
                patches.Circle((float(xs[i]), float(ys[i])), float(rs[i]), facecolor=fc, edgecolor=ec, lw=1.1, alpha=0.88)
            )
        if f["pair_edges"]:
            segs = [[(float(xs[i]), float(ys[i])), (float(xs[j]), float(ys[j]))] for i, j in f["pair_edges"]]
            ax.add_collection(LineCollection(segs, colors=C_NAVY, linewidths=0.85, alpha=0.30))

        ax.set_title(t3, fontsize=12.5, fontweight="bold", color=c3, pad=10)
        ax.text(
            0.0,
            -0.62,
            f"合計 {f['sum_r']:.3f}",
            ha="center",
            va="top",
            fontsize=17.0,
            fontweight="bold",
            color=c3,
        )

    # パネル間の矢印
    for x_arr in (0.342, 0.658):
        fig.text(x_arr, 0.49, "→", ha="center", va="center", fontsize=26.0, fontweight="bold", color=C_MUTED)

    fig.text(
        0.5,
        0.04,
        "濃い青＝大きい円 / 水色＝小さい円 / 橙＝追加した円 / 線＝接する円  |  ※ 記録とは無関係の自作例",
        ha="center",
        va="center",
        fontsize=9.2,
        color=C_SLATE,
    )
    fig.subplots_adjust(left=0.04, right=0.96, top=0.77, bottom=0.17, wspace=0.18)
    png_path = FIG_DIR / "sns_01_problem_3step.png"
    fig.savefig(png_path, dpi=200)
    plt.close(fig)

    return {
        "gif_path": gif_path.as_posix(),
        "gif_sha256": sha256_file(gif_path),
        "png_path": png_path.as_posix(),
        "png_sha256": sha256_file(png_path),
        "toy_sum_start": meta["sum_r_grid16"],
        "toy_sum_insert": meta["sum_r_insert17"],
        "toy_sum_final": meta["sum_r_final_a_prime"],
    }


def generate_sns_fig2() -> dict[str, Any]:
    """SNS ②: 公開記録を上回る候補 26 件（ぱっと見 1 パネル版）。"""
    sub = json.loads((OUTPUT_DIR / "g5_submission_hp_30d_check.json").read_text(encoding="utf-8"))
    rows = sorted(sub["rows"], key=lambda r: float(r["margin_30d_vs_max_ref"]), reverse=True)

    # 3 つのシンプルな由来カテゴリへ集約
    def _cat(origin: str) -> tuple[str, str]:
        if origin in ("polished_11", "original_11_unchanged"):
            return "初期候補の厳選・改善（11 件）", C_BLUE
        if origin == "g5_round2_screen_60s":
            return "無作為実験から発見（2 件）", C_CORAL
        return "追加探索で発見（13 件）", C_TEAL

    vals = [float(r["margin_30d_vs_max_ref"]) * 1000.0 for r in rows]
    med_v = float(np.median(vals))
    max_v = float(np.max(vals))
    cols = [_cat(r["origin"])[1] for r in rows]

    fig, ax = plt.subplots(figsize=(12.0, 7.6), dpi=200)
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_BG)

    # 上部の大きな見出し＋ステータスバッジ
    fig.text(0.06, 0.925, "公開記録を上回る候補", fontsize=17.5, fontweight="bold", color=C_NAVY, va="center")
    fig.text(0.325, 0.922, "26 件", fontsize=28.0, fontweight="bold", color=C_BLUE, va="center")
    fig.text(0.455, 0.925, "（N = 567 〜 1397）", fontsize=13.5, fontweight="bold", color=C_SLATE, va="center")
    fig.text(
        0.94,
        0.925,
        "審査待ち・まだ新記録ではない",
        fontsize=10.5,
        fontweight="bold",
        color="#8A3300",
        va="center",
        ha="right",
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#FFF2E6", "edgecolor": C_CORAL, "linewidth": 1.4},
    )
    fig.text(
        0.06,
        0.858,
        "公式表（11/17）と最新公開版（Hillenbrand 12/1）の両方を上回った幅  |  全件・独立検証済み",
        fontsize=10.3,
        color=C_SLATE,
        va="center",
    )

    x_pos = np.arange(len(rows))
    ax.bar(x_pos, vals, width=0.68, color=cols, edgecolor="none", zorder=3)
    ax.axhline(med_v, color=C_NAVY, linestyle="--", linewidth=1.3, alpha=0.55, zorder=2)
    ax.text(
        len(rows) - 0.5,
        med_v + 0.08,
        f"中央値 +{med_v:.2f}×10⁻³",
        ha="right",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
        color=C_NAVY,
    )

    # 代表点のみ大きく注記（文字だらけにせず重なりゼロ）
    highlights = {
        1157: (f"最大 N=1157（+{max_v:.2f}×10⁻³）", 0.22, 1.8),
        856: ("無作為実験\nN=856", 0.30, 0.0),
        567: ("N=567", 0.20, 0.0),
    }
    for idx, r in enumerate(rows):
        rn = int(r["n"])
        if rn in highlights:
            lbl_txt, dy, dx = highlights[rn]
            is_r2 = rn in (567, 856)
            ax.annotate(
                lbl_txt,
                xy=(idx, vals[idx]),
                xytext=(idx + dx, vals[idx] + dy),
                ha="center",
                va="bottom",
                fontsize=10.0,
                fontweight="bold",
                color=C_CORAL if is_r2 else C_NAVY,
                arrowprops={"arrowstyle": "-", "color": C_CORAL if is_r2 else C_NAVY, "lw": 1.3},
            )

    ax.set_xlim(-0.8, len(rows) - 0.2)
    ax.set_ylim(0.0, max_v * 1.24)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(r["n"]) for r in rows], rotation=50, ha="right", fontsize=8.8, color=C_SLATE)
    ax.set_xlabel("円の個数 N（上乗せ幅が大きい順・26 件すべて > 0）", fontsize=11.0, color=C_NAVY, labelpad=8)
    ax.set_ylabel("最新公開記録からの上乗せ（× 10⁻³）", fontsize=11.0, color=C_NAVY)
    ax.tick_params(axis="y", labelsize=10.0, colors=C_SLATE)
    ax.grid(axis="y", color=C_GRID, linestyle="--", alpha=0.8, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(C_GRID)

    # 3 色だけのすっきり凡例
    handles = [
        patches.Patch(facecolor=C_BLUE, label="初期候補の厳選・改善（11 件）"),
        patches.Patch(facecolor=C_TEAL, label="追加探索で発見（13 件）"),
        patches.Patch(facecolor=C_CORAL, label="無作為実験から発見（2 件）"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=10.5, frameon=True, facecolor=C_PANEL, edgecolor=C_GRID)

    fig.text(
        0.06,
        0.025,
        "※ 2026-12-05 Packomania へ提出済み（重なり 0・独立検証済み）。審査待ちの先着提出があるため受理まで新記録とは断定しません。",
        fontsize=8.6,
        color=C_SLATE,
    )
    fig.subplots_adjust(left=0.09, right=0.95, top=0.80, bottom=0.17)
    out_path = FIG_DIR / "sns_02_26_candidates.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return {"path": out_path.as_posix(), "sha256": sha256_file(out_path)}


def generate_sns_fig3() -> dict[str, Any]:
    """SNS ③: 「疑問を確かめたら、予想は外れた」（0/45 vs 2/45 の超シンプル 1 枚絵）。"""
    r2 = json.loads((OUTPUT_DIR / "g5_round2_comparison.json").read_text(encoding="utf-8"))
    t_hits = int(r2["targeted"]["hits"])
    r_hits = int(r2["random"]["hits"])
    p_two = float(r2["fisher_exact_two_sided"]["p_value"])

    fig, ax = plt.subplots(figsize=(11.2, 7.2), dpi=200)
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_BG)

    fig.text(
        0.06,
        0.915,
        "「弱そうな記録を狙えば勝てる」は、外れた。",
        fontsize=19.5,
        fontweight="bold",
        color=C_NAVY,
        va="center",
    )
    fig.text(
        0.06,
        0.848,
        "事前登録した対照実験（未試行から各 45 行・同じ 60 秒条件で交互に比較）",
        fontsize=11.0,
        color=C_SLATE,
        va="center",
    )

    xs = np.array([0, 1])
    heights = [t_hits, r_hits]
    ax.bar(xs, heights, width=0.46, color=[C_MUTED, C_TEAL], edgecolor="none", zorder=3)

    # 0 件でも棒の位置がわかるよう薄いベースラインチップ
    ax.bar([0], [0.05], width=0.46, color=C_CORAL, alpha=0.85, zorder=4)

    # 巨大な結果数字
    ax.text(0, 0.25, f"{t_hits} / 45", ha="center", va="bottom", fontsize=34.0, fontweight="bold", color=C_CORAL)
    ax.text(0, 0.11, "（0.0%）", ha="center", va="bottom", fontsize=12.5, fontweight="bold", color=C_SLATE)

    ax.text(1, r_hits + 0.18, f"{r_hits} / 45", ha="center", va="bottom", fontsize=34.0, fontweight="bold", color=C_TEAL)
    ax.text(1, r_hits + 0.04, "（4.4%）", ha="center", va="bottom", fontsize=12.5, fontweight="bold", color=C_SLATE)

    # 右の棒へのストーリー注記
    ax.annotate(
        "最後の 2 件（N=567, 856）は\nこの「無作為の枠」から生まれた",
        xy=(1.23, 1.35),
        xytext=(1.35, 1.85),
        ha="left",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color=C_NAVY,
        bbox={"boxstyle": "round,pad=0.48", "facecolor": "#ECF8F3", "edgecolor": C_TEAL, "linewidth": 1.6},
        arrowprops={"arrowstyle": "-|>", "color": C_TEAL, "lw": 2.0, "connectionstyle": "arc3,rad=-0.15"},
    )

    # 左上: 検定結果の短いバッジ
    ax.text(
        0.02,
        0.92,
        f"狙い撃ち仮説は棄却\nフィッシャー正確検定 p = {p_two:.3f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=11.0,
        fontweight="bold",
        color=C_CORAL,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#FFF5F0", "edgecolor": C_CORAL, "linewidth": 1.4},
    )

    ax.set_xlim(-0.52, 2.28)
    ax.set_ylim(0.0, 3.05)
    ax.set_xticks(xs)
    ax.set_xticklabels(["狙い撃ち\n（弱そうな 45 行）", "無作為\n（くじ引き 45 行）"], fontsize=13.0, fontweight="bold", color=C_NAVY)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_ylabel("公開記録を上回った件数", fontsize=12.0, color=C_NAVY)
    ax.tick_params(axis="y", labelsize=11.0, colors=C_SLATE)
    ax.grid(axis="y", color=C_GRID, linestyle="--", alpha=0.8, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(C_GRID)

    fig.text(
        0.06,
        0.03,
        "※ 出典: outputs/g5_round2_comparison.json（事前登録プロトコル付き）。疑問を実験で確かめると、外れても次の道が開ける。",
        fontsize=8.8,
        color=C_SLATE,
    )
    fig.subplots_adjust(left=0.09, right=0.95, top=0.78, bottom=0.16)
    out_path = FIG_DIR / "sns_03_hypothesis_failed.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return {"path": out_path.as_posix(), "sha256": sha256_file(out_path)}


def generate_sns_fig4() -> dict[str, Any]:
    """SNS ④: 「数値のミスは 0 件。でも、誤りは 8 回起きた」（超ミニマル対比カード）。"""
    fig, ax = plt.subplots(figsize=(12.0, 7.2), dpi=200)
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(
        4.0,
        91.5,
        "数値のミスは 0 件。でも、誤りは 8 回起きた。",
        fontsize=20.0,
        fontweight="bold",
        color=C_NAVY,
        va="center",
        ha="left",
    )
    ax.text(
        4.0,
        84.5,
        "計算は検証プログラムで守れた。危ないのは「文章・手順・人間側の判断」だった。",
        fontsize=11.5,
        color=C_SLATE,
        va="center",
        ha="left",
    )

    # 左ブロック: 巨大な「0 件」カード
    ax.add_patch(
        patches.FancyBboxPatch(
            (4.0, 18.0),
            35.0,
            58.0,
            boxstyle="round,pad=0.8,rounding_size=2.2",
            facecolor="#ECF8F3",
            edgecolor=C_TEAL,
            linewidth=2.4,
        )
    )
    ax.text(21.5, 67.5, "別 AI による独立検証", ha="center", va="center", fontsize=12.5, fontweight="bold", color=C_TEAL)
    ax.text(21.5, 49.0, "0 件", ha="center", va="center", fontsize=46.0, fontweight="bold", color=C_TEAL)
    ax.text(21.5, 34.5, "数値の食い違い", ha="center", va="center", fontsize=14.0, fontweight="bold", color=C_NAVY)
    ax.text(
        21.5,
        24.5,
        "135 ファイル＋投稿 26 行を\n誤差ゼロで全件確認済み",
        ha="center",
        va="center",
        fontsize=10.0,
        color=C_SLATE,
        linespacing=1.4,
    )

    # 右ブロック: 8 件の誤りの内訳（3 本の大きなバーカード）
    ax.text(44.0, 74.0, "一方で起きて、記録した誤り（全 8 件）", fontsize=13.0, fontweight="bold", color=C_NAVY, va="center")

    rows_err = [
        ("6 件", "AI（Gemini）側", "言い過ぎ・実装欠陥・名前ミス・停止違反・図の重なり", C_CORAL, "#FFF4EE", 6 / 8),
        ("1 件", "AI と人間の両方", "論文の上界の出典確認ミス", C_ORANGE, "#FFFBF0", 1 / 8),
        ("1 件", "監督側（人間＋助言 AI）", "実験後に成功定義を変更 → 独立検証が発見", C_PURPLE, "#FCF3F8", 1 / 8),
    ]

    ys_card = [54.0, 36.0, 18.0]
    card_h = 15.0
    for (cnt_s, who_s, desc_s, col, bg, frac), y0 in zip(rows_err, ys_card, strict=True):
        ax.add_patch(
            patches.FancyBboxPatch(
                (44.0, y0),
                52.0,
                card_h,
                boxstyle="round,pad=0.6,rounding_size=1.8",
                facecolor=bg,
                edgecolor=col,
                linewidth=2.0,
            )
        )
        # 左の大きな件数バッジ
        ax.add_patch(
            patches.FancyBboxPatch(
                (45.5, y0 + 2.5),
                11.0,
                card_h - 5.0,
                boxstyle="round,pad=0.3,rounding_size=1.2",
                facecolor=col,
                edgecolor="none",
            )
        )
        ax.text(51.0, y0 + card_h / 2, cnt_s, ha="center", va="center", fontsize=15.0, fontweight="bold", color="white")
        ax.text(59.0, y0 + card_h - 4.3, who_s, ha="left", va="center", fontsize=12.5, fontweight="bold", color=C_NAVY)
        ax.text(59.0, y0 + 4.3, desc_s, ha="left", va="center", fontsize=10.0, color=C_SLATE)
        # 右上に比率ミニバー
        bar_max = 12.0
        ax.add_patch(patches.Rectangle((82.0, y0 + card_h - 5.2), bar_max, 1.8, facecolor=C_GRID, edgecolor="none"))
        ax.add_patch(patches.Rectangle((82.0, y0 + card_h - 5.2), bar_max * frac, 1.8, facecolor=col, edgecolor="none"))

    # 下部 1 行メッセージ
    ax.text(
        50.0,
        8.0,
        "AI は手を貸してくれる。でも「疑って確かめる仕組み」は人間が持つ。",
        ha="center",
        va="center",
        fontsize=12.8,
        fontweight="bold",
        color=C_NAVY,
        bbox={"boxstyle": "round,pad=0.5", "facecolor": C_PANEL, "edgecolor": C_GRID, "linewidth": 1.2},
    )
    ax.text(
        4.0,
        1.8,
        "※ 出典: docs/related_work.md 第 3.3 節（誤り全 8 件・すべて修正済み）",
        ha="left",
        va="center",
        fontsize=8.5,
        color=C_SLATE,
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    out_path = FIG_DIR / "sns_04_errors_8.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return {"path": out_path.as_posix(), "sha256": sha256_file(out_path)}


def main() -> None:
    """SNS・note 向けミニマル版 4 種を一括生成する。"""
    verify_frozen_code_hashes()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    font_used = configure_japanese_font()

    m1 = generate_sns_fig1()
    m2 = generate_sns_fig2()
    m3 = generate_sns_fig3()
    m4 = generate_sns_fig4()

    manifest = {
        "gate": "SNS_MINIMAL_VISUALS_GENERATED",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "font_used": font_used,
        "third_party_or_submitted_coordinates_plotted": False,
        "sns_01": m1,
        "sns_02": m2,
        "sns_03": m3,
        "sns_04": m4,
    }
    man_path = OUTPUT_DIR / "sns_visuals_manifest.json"
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"SNS_VISUALS_DONE font={font_used}")
    print(f"  sns_01 gif : {m1['gif_path']} sha256={m1['gif_sha256']}")
    print(f"  sns_01 png : {m1['png_path']} sha256={m1['png_sha256']}")
    print(f"  sns_02 png : {m2['path']} sha256={m2['sha256']}")
    print(f"  sns_03 png : {m3['path']} sha256={m3['sha256']}")
    print(f"  sns_04 png : {m4['path']} sha256={m4['sha256']}")
    print(f"  manifest   : {man_path.as_posix()} sha256={sha256_file(man_path)}")


if __name__ == "__main__":
    main()
