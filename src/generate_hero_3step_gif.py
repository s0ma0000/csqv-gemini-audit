"""3 コマ横並び・最小限英語テキストの説明用アニメーション GIF を生成する。

構成（`outputs/figures/hero_3step_en.gif`）:
- 左（1. Grid）     : 4×4 格子（16 個、2.000）
- 中（2. +1 Circle）: 中央の隙間にオレンジの円を 1 個追加（17 個、2.000 → 2.052）
- 右（3. Optimize → Verified）: 全体が動いて大きさが変わり 2.052 → 2.099 に増加、
  形状確定後に重なりゼロ確認済み（0 overlap）を表示し 3 秒停止してループする。
- 他者座標および投稿済み 26 行の座標は一切使用しない（外部データ不要）。
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from PIL import Image

from src.exploratory_eval_ablation import verify_frozen_code_hashes
from src.generate_gemini_challenge_visuals import build_synthetic_toy_trajectory
from src.plot_feasibility import PLOT_FEASIBILITY_TOL, assert_feasible_for_plot

FIG_DIR = Path("outputs/figures")
OUT_GIF_PATH = FIG_DIR / "hero_3step_en.gif"

# 既存図と同一の Okabe-Ito 準拠配色
C_NAVY = "#182433"
C_SLATE = "#5B6B7C"
C_BG = "#FFFFFF"
C_PANEL_BG = "#FAFBFD"
C_GHOST_EDGE = "#DCE3EC"
C_GHOST_BG = "#F6F8FB"
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_CORAL = "#D55E00"
C_MUTED = "#B8C4D0"
C_LIGHT_TEAL = "#E3F6EE"


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 を返す。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _draw_packing(
    ax: Any,
    state: dict[str, Any],
    r_min_all: float,
    r_max_all: float,
    *,
    show_orange: bool,
    border_color: str = C_NAVY,
    border_lw: float = 2.6,
) -> None:
    """単位正方形 [-0.5, 0.5]^2 と円群を描画する。"""
    ax.set_xlim(-0.525, 0.525)
    ax.set_ylim(-0.525, 0.525)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.add_patch(
        patches.Rectangle(
            (-0.5, -0.5),
            1.0,
            1.0,
            linewidth=border_lw,
            edgecolor=border_color,
            facecolor=C_PANEL_BG,
            zorder=1,
        )
    )

    cmap = plt.get_cmap("YlGnBu")
    xs, ys, rs = state["xs"], state["ys"], state["rs"]
    assert_feasible_for_plot(
        xs, ys, rs, tol=PLOT_FEASIBILITY_TOL, label=f"hero_3step_en(n={int(state['n'])})"
    )
    for i in range(int(state["n"])):
        norm_r = (float(rs[i]) - r_min_all) / max(r_max_all - r_min_all, 1e-6)
        norm_r = min(max(norm_r, 0.0), 1.0)
        if show_orange and i == 16:
            fc, ec, lw = C_CORAL, "#8A2B00", 2.0
        else:
            fc, ec, lw = cmap(0.24 + 0.66 * norm_r), "#1C3550", 1.15
        ax.add_patch(
            patches.Circle(
                (float(xs[i]), float(ys[i])),
                float(rs[i]),
                facecolor=fc,
                edgecolor=ec,
                linewidth=lw,
                alpha=0.92,
                zorder=2,
            )
        )


def _draw_ghost_square(ax: Any) -> None:
    """未到達パネル用の薄いプレースホルダ枠を描画する。"""
    ax.set_xlim(-0.525, 0.525)
    ax.set_ylim(-0.525, 0.525)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(
        patches.Rectangle(
            (-0.5, -0.5),
            1.0,
            1.0,
            linewidth=2.0,
            edgecolor=C_GHOST_EDGE,
            facecolor=C_GHOST_BG,
            linestyle="--",
            zorder=1,
        )
    )


def _build_3step_timeline(raw_frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """3 コマ横並びの 15 コマ時系列（合計 8.45 秒、最後 3.00 秒停止）を返す。"""
    st1 = raw_frames[0]
    st2_final = raw_frames[3]
    st3_verified = raw_frames[-1]

    timeline: list[dict[str, Any]] = []

    # 1. Grid (16) のみ表示
    timeline.append(
        {
            "p1": st1,
            "p2": None,
            "p3": None,
            "active_panel": 1,
            "p3_verified": False,
            "duration_ms": 1000,
        }
    )

    # 2. +1 Circle (17): 中央のオレンジ円が膨らむ 3 コマ
    for idx, dur in ((1, 240), (2, 240), (3, 900)):
        timeline.append(
            {
                "p1": st1,
                "p2": raw_frames[idx],
                "p3": None,
                "active_panel": 2,
                "p3_verified": False,
                "duration_ms": dur,
            }
        )

    # 3a. Optimize 開始（パネル 2 と同じ 2.052 から動き出すことを明示）
    timeline.append(
        {
            "p1": st1,
            "p2": st2_final,
            "p3": st2_final,
            "active_panel": 3,
            "p3_verified": False,
            "duration_ms": 300,
        }
    )

    # 3b. Optimize 進行（raw_frames[5..12]: 2.057 → 2.099 へ単調上昇）
    for idx in range(5, 13):
        timeline.append(
            {
                "p1": st1,
                "p2": st2_final,
                "p3": raw_frames[idx],
                "active_panel": 3,
                "p3_verified": False,
                "duration_ms": 275,
            }
        )

    # 3c. 最終形状確定（Verified 表示直前、形状は最終コマと完全同一）
    timeline.append(
        {
            "p1": st1,
            "p2": st2_final,
            "p3": st3_verified,
            "active_panel": 3,
            "p3_verified": False,
            "duration_ms": 610,
        }
    )

    # 3d. 最終画面: Verified (0 overlap) — 3.00 秒停止
    timeline.append(
        {
            "p1": st1,
            "p2": st2_final,
            "p3": st3_verified,
            "active_panel": 3,
            "p3_verified": True,
            "duration_ms": 3000,
        }
    )

    return timeline


def _render_3step_frame(
    item: dict[str, Any],
    r_min_all: float,
    r_max_all: float,
) -> Image.Image:
    """1260×560 px のミニマル英語 3 コマフレームを描画する。"""
    plt.rcParams["font.family"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    width_px, height_px, dpi = 1260, 560, 120
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    fig.patch.set_facecolor(C_BG)

    active = int(item["active_panel"])
    p3_ver = bool(item["p3_verified"])

    # 最小限の英語見出し（4 語のみ）
    fig.text(
        0.5,
        0.925,
        "Maximize Sum of Radii",
        ha="center",
        va="center",
        fontsize=21.0,
        fontweight="bold",
        color=C_NAVY,
    )

    # 3 つの正方形パネル配置（等間隔・大きな円）
    sq_w = 0.258
    sq_h = sq_w * (width_px / height_px)  # exact square in figure coords
    sq_y = 0.205
    xs_left = [0.045, 0.371, 0.697]

    # パネル 1: 1. Grid (16)
    ax1 = fig.add_axes((xs_left[0], sq_y, sq_w, sq_h))
    _draw_packing(
        ax1,
        item["p1"],
        r_min_all,
        r_max_all,
        show_orange=False,
        border_color=C_NAVY if active == 1 else "#34465A",
        border_lw=2.8 if active == 1 else 2.2,
    )
    c1_x = xs_left[0] + sq_w / 2.0
    fig.text(
        c1_x,
        0.825,
        "1. Grid (16)",
        ha="center",
        va="center",
        fontsize=15.0,
        fontweight="bold",
        color=C_NAVY if active == 1 else C_SLATE,
    )
    fig.text(
        c1_x,
        0.130,
        f"{item['p1']['sum_r']:.3f}",
        ha="center",
        va="center",
        fontsize=24.0,
        fontweight="bold",
        color=C_SLATE,
    )

    # 矢印 1 → 2
    fig.text(
        0.337,
        sq_y + sq_h / 2.0,
        "→",
        ha="center",
        va="center",
        fontsize=28.0,
        fontweight="bold",
        color=C_CORAL if item["p2"] is not None else C_GHOST_EDGE,
    )

    # パネル 2: 2. +1 Circle (17)
    ax2 = fig.add_axes((xs_left[1], sq_y, sq_w, sq_h))
    c2_x = xs_left[1] + sq_w / 2.0
    if item["p2"] is None:
        _draw_ghost_square(ax2)
        fig.text(
            c2_x,
            0.825,
            "2. +1 Circle (17)",
            ha="center",
            va="center",
            fontsize=15.0,
            fontweight="bold",
            color=C_MUTED,
        )
    else:
        _draw_packing(
            ax2,
            item["p2"],
            r_min_all,
            r_max_all,
            show_orange=True,
            border_color=C_CORAL if active == 2 else "#34465A",
            border_lw=3.0 if active == 2 else 2.2,
        )
        fig.text(
            c2_x,
            0.825,
            "2. +1 Circle (17)",
            ha="center",
            va="center",
            fontsize=15.0,
            fontweight="bold",
            color=C_CORAL,
        )
        fig.text(
            c2_x,
            0.130,
            f"{item['p2']['sum_r']:.3f}",
            ha="center",
            va="center",
            fontsize=24.0,
            fontweight="bold",
            color=C_CORAL,
        )

    # 矢印 2 → 3
    arrow3_col = C_TEAL if p3_ver else (C_BLUE if item["p3"] is not None else C_GHOST_EDGE)
    fig.text(
        0.663,
        sq_y + sq_h / 2.0,
        "→",
        ha="center",
        va="center",
        fontsize=28.0,
        fontweight="bold",
        color=arrow3_col,
    )

    # パネル 3: 3. Optimize → 3. Verified
    ax3 = fig.add_axes((xs_left[2], sq_y, sq_w, sq_h))
    c3_x = xs_left[2] + sq_w / 2.0
    if item["p3"] is None:
        _draw_ghost_square(ax3)
        fig.text(
            c3_x,
            0.825,
            "3. Optimize",
            ha="center",
            va="center",
            fontsize=15.0,
            fontweight="bold",
            color=C_MUTED,
        )
    else:
        col3 = C_TEAL if p3_ver else C_BLUE
        lbl3 = "3. Verified" if p3_ver else "3. Optimize"
        _draw_packing(
            ax3,
            item["p3"],
            r_min_all,
            r_max_all,
            show_orange=True,
            border_color=col3,
            border_lw=3.2,
        )
        fig.text(
            c3_x,
            0.825,
            lbl3,
            ha="center",
            va="center",
            fontsize=15.0,
            fontweight="bold",
            color=col3,
        )
        fig.text(
            c3_x,
            0.130,
            f"{item['p3']['sum_r']:.3f}",
            ha="center",
            va="center",
            fontsize=24.0,
            fontweight="bold",
            color=col3,
        )
        if p3_ver:
            fig.text(
                c3_x,
                0.056,
                "0 overlap",
                ha="center",
                va="center",
                fontsize=12.0,
                fontweight="bold",
                color="white",
                bbox={
                    "boxstyle": "round,pad=0.30,rounding_size=0.35",
                    "facecolor": C_TEAL,
                    "edgecolor": "none",
                },
            )

    # 左下隅に小さく注記（英語・最小限）
    fig.text(
        0.045,
        0.042,
        "Toy example (not a submitted packing)",
        ha="left",
        va="center",
        fontsize=9.5,
        color=C_SLATE,
    )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=256)


def generate_hero_3step_gif(save_frames_dir: Path | None = None) -> dict[str, Any]:
    """最小限英語 3 コマアニメーション GIF を生成する。"""
    verify_frozen_code_hashes()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    raw_frames, meta = build_synthetic_toy_trajectory()
    timeline = _build_3step_timeline(raw_frames)

    r_min_all = min(float(np.min(fr["rs"])) for fr in raw_frames)
    r_max_all = max(float(np.max(fr["rs"])) for fr in raw_frames)

    pil_frames: list[Image.Image] = []
    durations: list[int] = []
    if save_frames_dir is not None:
        save_frames_dir.mkdir(parents=True, exist_ok=True)
        for old in save_frames_dir.glob("frame_*.png"):
            old.unlink()

    for idx, item in enumerate(timeline):
        img = _render_3step_frame(item, r_min_all, r_max_all)
        pil_frames.append(img)
        durations.append(int(item["duration_ms"]))
        if save_frames_dir is not None:
            img.convert("RGB").save(save_frames_dir / f"frame_{idx:02d}.png")

    pil_frames[0].save(
        OUT_GIF_PATH,
        save_all=True,
        append_images=pil_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )

    size_bytes = OUT_GIF_PATH.stat().st_size
    if size_bytes > 5 * 1024 * 1024:
        raise RuntimeError(f"hero_3step_en.gif が 5 MB を超過しました: {size_bytes} bytes")

    w, h = pil_frames[0].size
    total_ms = sum(durations)
    return {
        "path": OUT_GIF_PATH.as_posix(),
        "sha256": sha256_file(OUT_GIF_PATH),
        "width_px": w,
        "height_px": h,
        "n_frames": len(pil_frames),
        "total_duration_ms": total_ms,
        "total_duration_sec": round(total_ms / 1000.0, 3),
        "last_frame_duration_ms": durations[-1],
        "loop": 0,
        "file_size_bytes": size_bytes,
        "verified": meta["verified"],
    }


def main() -> None:
    """エントリポイント。"""
    res = generate_hero_3step_gif()
    print(
        f"HERO_3STEP_DONE path={res['path']} size={res['width_px']}x{res['height_px']} "
        f"frames={res['n_frames']} dur={res['total_duration_sec']:.2f}s "
        f"last={res['last_frame_duration_ms']}ms bytes={res['file_size_bytes']} "
        f"sha256={res['sha256']}"
    )


if __name__ == "__main__":
    main()
