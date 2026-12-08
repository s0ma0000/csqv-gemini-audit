"""note・GitHub README 冒頭用の「パッと見でわかる」説明用 GIF を生成する。

方針:
- 既存の `gc_01`・`sns_01` と同じ Okabe-Ito 準拠配色および `YlGnBu` グラデーションを使用する。
- 接触本数・3N・KKT・SLP などの専門用語は一切使わず、スマホでも読める大きな文字で構成する。
- 4×4 格子（16 個）→ オレンジの円を 1 個追加（17 個）→ 全体が動いて大きさが変わる →
  さらに調整して 2 つの方法で確認（「重なりゼロ・合格」）を、最終形状が確定してから
  確認表示が点くように描画し、「確認だけで形が変わった」誤解を防ぐ。
- 他者座標および投稿済み 26 行の座標は一切使用せず、外部データなしで再現可能とする。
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
from src.generate_gemini_challenge_visuals import (
    build_synthetic_toy_trajectory,
    configure_japanese_font,
)
from src.plot_feasibility import PLOT_FEASIBILITY_TOL, assert_feasible_for_plot

FIG_DIR = Path("outputs/figures")
HERO_GIF_PATH = FIG_DIR / "hero_toy_demo.gif"

# 既存図（sns_* / gc_*）と共通の配色
C_NAVY = "#182433"
C_SLATE = "#5B6B7C"
C_BG = "#FFFFFF"
C_PANEL = "#F2F5F9"
C_GRID = "#D5DEE8"
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_CORAL = "#D55E00"
C_MUTED = "#B0BDCB"
C_LIGHT_TEAL = "#E3F6EE"
C_LIGHT_BLUE = "#E5F2FB"
C_LIGHT_CORAL = "#FCECE2"
C_LIGHT_SLATE = "#ECF1F6"


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 を返す。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _select_hero_timeline(
    raw_frames: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """生軌跡から、ちらつき・形状ジャンプのない 14 コマ時系列を組み立てる。

    構成（合計 8.57 秒、最終フレーム 3.00 秒停止）:
    - [0]     : 4×4 に並べる（16 個、2.000）                     1100 ms
    - [1..3]  : オレンジの円を 1 個足す（17 個、2.018→2.052）     250, 250, 950 ms
    - [4..11] : 全体が動いて大きさが変わる（2.057→2.099、単調増） 各 290 ms × 8 = 2320 ms
    - [12]    : さらに調整して、2 つの方法で確認（最終形状固定）    700 ms
    - [13]    : 最終画面「重なりゼロ・合格」（[12] と同一形状）    3000 ms
    """
    final_verified = raw_frames[-1]
    timeline: list[dict[str, Any]] = []

    # 1. 4×4 に並べる
    timeline.append(
        {
            "state": raw_frames[0],
            "stage": 1,
            "duration_ms": 1100,
            "show_orange": False,
            "status_mode": "legend",
        }
    )

    # 2. オレンジの円を 1 個足す（中央に膨らむ 3 コマ）
    for idx, dur in ((1, 250), (2, 250), (3, 950)):
        timeline.append(
            {
                "state": raw_frames[idx],
                "stage": 2,
                "duration_ms": dur,
                "show_orange": True,
                "status_mode": "legend",
            }
        )

    # 3. 全体が動いて大きさが変わる（raw_frames[5..12]: 2.057 → 2.099 へ単調上昇）
    for idx in range(5, 13):
        timeline.append(
            {
                "state": raw_frames[idx],
                "stage": 3,
                "duration_ms": 290,
                "show_orange": True,
                "status_mode": "legend",
            }
        )

    # 4a. さらに調整して、2 つの方法で確認（確認前に最終形状を完全に固定して表示）
    timeline.append(
        {
            "state": final_verified,
            "stage": 4,
            "duration_ms": 700,
            "show_orange": True,
            "status_mode": "checking",
        }
    )

    # 4b. 最終画面: 重なりゼロ・合格（4a と完全に同じ形状で 3.0 秒停止）
    timeline.append(
        {
            "state": final_verified,
            "stage": 4,
            "duration_ms": 3000,
            "show_orange": True,
            "status_mode": "passed",
        }
    )

    return timeline


def _render_hero_frame(
    item: dict[str, Any],
    sum_start: float,
    sum_end: float,
    r_min_all: float,
    r_max_all: float,
    small_blue_norm: float,
) -> Image.Image:
    """960×700 px の 1 フレームをスマホ可読レイアウトで描画する。"""
    st = item["state"]
    stage: int = item["stage"]
    show_orange: bool = item["show_orange"]
    status_mode: str = item["status_mode"]

    stage_colors = {
        1: C_SLATE,
        2: C_CORAL,
        3: C_BLUE,
        4: C_TEAL if status_mode == "passed" else C_BLUE,
    }
    accent = stage_colors[stage]

    width_px, height_px, dpi = 960, 700, 120
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    fig.patch.set_facecolor(C_BG)

    # ---- 上部ヘッダー: 大きく「半径の合計」と 2.000 → 2.099 の推移ゲージ ----
    top_rect = (0.035, 0.785, 0.93, 0.185)
    top_aspect = (top_rect[2] * width_px) / (top_rect[3] * height_px)
    ax_top = fig.add_axes(top_rect)
    ax_top.set_xlim(0, 1)
    ax_top.set_ylim(0, 1)
    ax_top.axis("off")

    ax_top.add_patch(
        patches.FancyBboxPatch(
            (0.003, 0.04),
            0.994,
            0.92,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            mutation_aspect=top_aspect,
            facecolor=C_PANEL,
            edgecolor=C_GRID,
            linewidth=1.5,
        )
    )

    # 左側: 大きく「半径の合計」と現在値
    ax_top.text(
        0.032,
        0.68,
        "半径の合計",
        fontsize=17.5,
        fontweight="bold",
        color=C_NAVY,
        va="center",
        ha="left",
    )
    ax_top.text(
        0.032,
        0.28,
        "大きいほどよい",
        fontsize=11.0,
        color=C_SLATE,
        va="center",
        ha="left",
    )

    cur_sum = float(st["sum_r"])
    ax_top.text(
        0.222,
        0.50,
        f"{cur_sum:.3f}",
        fontsize=38.0,
        fontweight="bold",
        color=accent,
        va="center",
        ha="left",
        family="DejaVu Sans",
    )

    # 右側: 2.000 → 2.099 の進捗バーと増分表示
    bar_x0, bar_w = 0.505, 0.458
    bar_y, bar_h = 0.28, 0.24
    ax_top.text(
        bar_x0,
        0.73,
        "2.000",
        fontsize=12.5,
        fontweight="bold",
        color=C_SLATE,
        va="center",
        ha="left",
        family="DejaVu Sans",
    )
    ax_top.text(
        bar_x0 + 0.095,
        0.73,
        "→",
        fontsize=13.5,
        fontweight="bold",
        color=C_SLATE,
        va="center",
        ha="left",
    )
    ax_top.text(
        bar_x0 + 0.132,
        0.73,
        f"{sum_end:.3f}",
        fontsize=12.5,
        fontweight="bold",
        color=C_TEAL if status_mode == "passed" else C_NAVY,
        va="center",
        ha="left",
        family="DejaVu Sans",
    )

    gain = cur_sum - sum_start
    if gain > 0.0005:
        gain_txt = f"+{gain:.3f}"
        gain_col = accent
    else:
        gain_txt = "スタート"
        gain_col = C_SLATE
    ax_top.text(
        bar_x0 + bar_w,
        0.73,
        gain_txt,
        fontsize=14.0,
        fontweight="bold",
        color=gain_col,
        va="center",
        ha="right",
    )

    # 進捗バー（mutation_aspect を正しく設定し、0% 時は空トラックにして潰れを防ぐ）
    bar_r = 0.012
    ax_top.add_patch(
        patches.FancyBboxPatch(
            (bar_x0, bar_y),
            bar_w,
            bar_h,
            boxstyle=f"round,pad=0.0,rounding_size={bar_r}",
            mutation_aspect=top_aspect,
            facecolor="#DCE4EE",
            edgecolor="none",
        )
    )
    frac = min(max((cur_sum - sum_start) / max(sum_end - sum_start, 1e-6), 0.0), 1.0)
    if frac > 0.0:
        fill_w = max(bar_w * frac, bar_r * 2.2)
        ax_top.add_patch(
            patches.FancyBboxPatch(
                (bar_x0, bar_y),
                fill_w,
                bar_h,
                boxstyle=f"round,pad=0.0,rounding_size={bar_r}",
                mutation_aspect=top_aspect,
                facecolor=accent,
                edgecolor="none",
            )
        )

    # ---- 左側メイン: 単位正方形と円配置（大きく表示、接触線なしでちらつきゼロ） ----
    ax_sq = fig.add_axes((0.035, 0.085, 0.50, 0.67))
    ax_sq.set_xlim(-0.525, 0.525)
    ax_sq.set_ylim(-0.525, 0.525)
    ax_sq.set_aspect("equal")
    ax_sq.axis("off")

    ax_sq.add_patch(
        patches.Rectangle(
            (-0.5, -0.5),
            1.0,
            1.0,
            linewidth=2.8,
            edgecolor=C_NAVY,
            facecolor="#FAFBFD",
            zorder=1,
        )
    )

    cmap = plt.get_cmap("YlGnBu")
    xs, ys, rs = st["xs"], st["ys"], st["rs"]
    assert_feasible_for_plot(
        xs, ys, rs, tol=PLOT_FEASIBILITY_TOL, label=f"hero_toy_demo(stage={stage})"
    )
    n_circles = int(st["n"])
    for i in range(n_circles):
        norm_r = (float(rs[i]) - r_min_all) / max(r_max_all - r_min_all, 1e-6)
        norm_r = min(max(norm_r, 0.0), 1.0)
        if show_orange and i == 16:
            fc, ec, lw = C_CORAL, "#8A2B00", 2.1
        else:
            fc, ec, lw = cmap(0.24 + 0.66 * norm_r), "#1C3550", 1.25
        ax_sq.add_patch(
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

    # ---- 右側: 4 ステップ進行表示 ＋ 下部ステータス／凡例カード ----
    side_rect = (0.555, 0.085, 0.41, 0.67)
    side_aspect = (side_rect[2] * width_px) / (side_rect[3] * height_px)
    ax_side = fig.add_axes(side_rect)
    ax_side.set_xlim(0, 1)
    ax_side.set_ylim(0, 1)
    ax_side.axis("off")

    steps_spec = [
        (1, "1", "4×4 に並べる", C_SLATE, C_LIGHT_SLATE),
        (2, "2", "オレンジの円を 1 個足す", C_CORAL, C_LIGHT_CORAL),
        (3, "3", "全体が動いて\n大きさが変わる", C_BLUE, C_LIGHT_BLUE),
        (4, "4", "さらに調整して、\n2 つの方法で確認", C_TEAL, C_LIGHT_TEAL),
    ]
    row_boxes = [
        (0.845, 0.135),
        (0.685, 0.135),
        (0.495, 0.165),
        (0.305, 0.165),
    ]

    for (st_num, num_txt, label_txt, col_active, bg_active), (y0, h) in zip(
        steps_spec, row_boxes, strict=True
    ):
        is_active = stage == st_num
        is_done = stage > st_num
        if is_active:
            box_fc = bg_active
            box_ec = col_active
            box_lw = 2.2
            txt_col = C_NAVY
            badge_fc = col_active
            badge_tc = "white"
        elif is_done:
            box_fc = "#F7F9FC"
            box_ec = C_GRID
            box_lw = 1.2
            txt_col = C_SLATE
            badge_fc = C_MUTED
            badge_tc = "white"
        else:
            box_fc = "#FFFFFF"
            box_ec = "#E4EBF2"
            box_lw = 1.0
            txt_col = "#97A5B3"
            badge_fc = "#E4EBF2"
            badge_tc = "#8A98A6"

        ax_side.add_patch(
            patches.FancyBboxPatch(
                (0.01, y0),
                0.98,
                h,
                boxstyle="round,pad=0.0,rounding_size=0.032",
                mutation_aspect=side_aspect,
                facecolor=box_fc,
                edgecolor=box_ec,
                linewidth=box_lw,
            )
        )
        yc = y0 + h / 2.0
        # 番号バッジ（ほぼ正円）
        bw = 0.092
        bh = bw * side_aspect
        ax_side.add_patch(
            patches.FancyBboxPatch(
                (0.045, yc - bh / 2.0),
                bw,
                bh,
                boxstyle="round,pad=0.0,rounding_size=0.042",
                mutation_aspect=side_aspect,
                facecolor=badge_fc,
                edgecolor="none",
            )
        )
        ax_side.text(
            0.045 + bw / 2.0,
            yc,
            num_txt,
            fontsize=13.5,
            fontweight="bold",
            color=badge_tc,
            va="center",
            ha="center",
            family="DejaVu Sans",
        )
        ax_side.text(
            0.175,
            yc,
            label_txt,
            fontsize=14.0 if "\n" not in label_txt else 13.5,
            fontweight="bold" if is_active else "normal",
            color=txt_col,
            va="center",
            ha="left",
            linespacing=1.28,
        )

    # 下部カード: 凡例（段階 1〜3）→ 確認中（段階 4a）→ 重なりゼロ・合格（段階 4b・最終画面）
    card_y, card_h = 0.01, 0.255
    if status_mode == "passed":
        ax_side.add_patch(
            patches.FancyBboxPatch(
                (0.01, card_y),
                0.98,
                card_h,
                boxstyle="round,pad=0.0,rounding_size=0.036",
                mutation_aspect=side_aspect,
                facecolor=C_TEAL,
                edgecolor="none",
            )
        )
        ax_side.text(
            0.50,
            card_y + card_h * 0.63,
            "重なりゼロ・合格",
            fontsize=21.0,
            fontweight="bold",
            color="white",
            va="center",
            ha="center",
        )
        ax_side.text(
            0.50,
            card_y + card_h * 0.25,
            "2 つの方法で一致を確認",
            fontsize=12.5,
            fontweight="bold",
            color="#E8FFF6",
            va="center",
            ha="center",
        )
    elif status_mode == "checking":
        ax_side.add_patch(
            patches.FancyBboxPatch(
                (0.01, card_y),
                0.98,
                card_h,
                boxstyle="round,pad=0.0,rounding_size=0.036",
                mutation_aspect=side_aspect,
                facecolor=C_LIGHT_BLUE,
                edgecolor=C_BLUE,
                linewidth=2.0,
            )
        )
        ax_side.text(
            0.50,
            card_y + card_h * 0.62,
            "調整完了・確認中...",
            fontsize=17.5,
            fontweight="bold",
            color=C_BLUE,
            va="center",
            ha="center",
        )
        ax_side.text(
            0.50,
            card_y + card_h * 0.25,
            "重なりがないか 2 つの方法で検査",
            fontsize=11.5,
            color=C_NAVY,
            va="center",
            ha="center",
        )
    else:
        ax_side.add_patch(
            patches.FancyBboxPatch(
                (0.01, card_y),
                0.98,
                card_h,
                boxstyle="round,pad=0.0,rounding_size=0.036",
                mutation_aspect=side_aspect,
                facecolor=C_PANEL,
                edgecolor=C_GRID,
                linewidth=1.2,
            )
        )
        legend_rows = [
            (cmap(0.86), "#1C3550", "濃い青 ＝ 大きい円", 0.77),
            (cmap(0.24 + 0.66 * small_blue_norm), "#1C3550", "水色 ＝ 小さい円", 0.50),
            (C_CORAL, "#8A2B00", "オレンジ ＝ 足した円", 0.23),
        ]
        sw_w = 0.068
        sw_h = sw_w * side_aspect
        for fc, ec, lbl, rel_y in legend_rows:
            cy_leg = card_y + card_h * rel_y
            ax_side.add_patch(
                patches.Ellipse(
                    (0.11, cy_leg),
                    width=sw_w,
                    height=sw_h,
                    facecolor=fc,
                    edgecolor=ec,
                    linewidth=1.3,
                )
            )
            ax_side.text(
                0.185,
                cy_leg,
                lbl,
                fontsize=12.5,
                fontweight="bold",
                color=C_NAVY,
                va="center",
                ha="left",
            )

    # ---- 右下隅に小さく注記 ----
    fig.text(
        0.965,
        0.032,
        "説明用の例（提出した配置ではありません）",
        ha="right",
        va="center",
        fontsize=10.0,
        color=C_SLATE,
    )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=256)


def generate_hero_gif(save_frames_dir: Path | None = None) -> dict[str, Any]:
    """note・README 冒頭用の hero_toy_demo.gif を生成し仕様辞書を返す。"""
    verify_frozen_code_hashes()
    font_name = configure_japanese_font()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    raw_frames, meta = build_synthetic_toy_trajectory()
    timeline = _select_hero_timeline(raw_frames)

    r_min_all = min(float(np.min(fr["rs"])) for fr in raw_frames)
    r_max_all = max(float(np.max(fr["rs"])) for fr in raw_frames)
    sum_start = float(raw_frames[0]["sum_r"])
    sum_end = float(raw_frames[-1]["sum_r"])

    # 最終配置における青い円のうち最小半径の正規化位置（凡例の「水色」色見本に一致させる）
    final_blue_rs = np.asarray(raw_frames[-1]["rs"][:16], dtype=np.float64)
    small_blue_norm = float(
        (float(np.min(final_blue_rs)) - r_min_all) / max(r_max_all - r_min_all, 1e-6)
    )

    pil_frames: list[Image.Image] = []
    durations: list[int] = []
    if save_frames_dir is not None:
        save_frames_dir.mkdir(parents=True, exist_ok=True)
        for old in save_frames_dir.glob("frame_*.png"):
            old.unlink()

    for idx, item in enumerate(timeline):
        img = _render_hero_frame(
            item, sum_start, sum_end, r_min_all, r_max_all, small_blue_norm
        )
        pil_frames.append(img)
        durations.append(int(item["duration_ms"]))
        if save_frames_dir is not None:
            img.convert("RGB").save(save_frames_dir / f"frame_{idx:02d}.png")

    pil_frames[0].save(
        HERO_GIF_PATH,
        save_all=True,
        append_images=pil_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )

    size_bytes = HERO_GIF_PATH.stat().st_size
    if size_bytes > 5 * 1024 * 1024:
        raise RuntimeError(f"hero_toy_demo.gif が 5 MB を超過しました: {size_bytes} bytes")

    w, h = pil_frames[0].size
    total_ms = sum(durations)
    return {
        "path": HERO_GIF_PATH.as_posix(),
        "sha256": sha256_file(HERO_GIF_PATH),
        "font": font_name,
        "width_px": w,
        "height_px": h,
        "n_frames": len(pil_frames),
        "total_duration_ms": total_ms,
        "total_duration_sec": round(total_ms / 1000.0, 3),
        "last_frame_duration_ms": durations[-1],
        "loop": 0,
        "file_size_bytes": size_bytes,
        "sum_start": sum_start,
        "sum_end": sum_end,
        "verified": meta["verified"],
    }


def main() -> None:
    """エントリポイント。"""
    res = generate_hero_gif()
    print(
        f"HERO_GIF_DONE path={res['path']} size={res['width_px']}x{res['height_px']} "
        f"frames={res['n_frames']} dur={res['total_duration_sec']:.2f}s "
        f"last={res['last_frame_duration_ms']}ms bytes={res['file_size_bytes']} "
        f"sha256={res['sha256']}"
    )


if __name__ == "__main__":
    main()
