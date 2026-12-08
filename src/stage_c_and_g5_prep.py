"""定数項 b・R(N) 分析、S(N) < sqrt(N/(2*sqrt(3))) 全行検証、および G5 段階 A〜C 候補選定。

出力（すべて座標データ・原表全体を含まない集計・図・候補キュー）:
- outputs/stage_c_rn_analysis.json
- outputs/stage_c_rn_band_summary.csv
- outputs/g5_target_queue.json
- outputs/figures/rn_overview_and_distribution.png
- outputs/figures/rn_layer_oscillations.png
- outputs/figures/rn_vs_hillenbrand_gain.png
- data/interim/g5_stage_a_target_table.csv (.gitignore 対象)
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import tarfile
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

import matplotlib
import mpmath
import numpy as np
import polars as pl
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.arm0_solver import enumerate_apollonian_voids
from src.exploratory_eval_ablation import verify_frozen_code_hashes
from src.prepare_packomania_submission_12d import (
    INDEP_VERIFIED_8,
    PENDING_VERIFY_3,
)
from src.verifier_fractions import parse_packomania_txt

OUTPUT_DIR = Path("outputs")
FIG_DIR = OUTPUT_DIR / "figures"
INTERIM_DIR = Path("data/interim")
RAW_TAR = Path("data/raw/csqv_coords.tar.gz")
HILLENBRAND_CSV = INTERIM_DIR / "hillenbrand_results_2026-12-01.csv"

CURRENT_11_NS: frozenset[int] = frozenset(
    [n for n, _, _ in INDEP_VERIFIED_8] + [n for n, _, _ in PENDING_VERIFY_3]
)

N_BANDS: tuple[tuple[str, int, int], ...] = (
    ("1-50", 1, 50),
    ("51-100", 51, 100),
    ("101-250", 101, 250),
    ("251-500", 251, 500),
    ("501-1000", 501, 1000),
    ("1001-1500", 1001, 1500),
    ("1501-2000", 1501, 2000),
    ("2001-3000", 2001, 3000),
    ("3001-5000", 3001, 5000),
    ("5001-10002", 5001, 10002),
)


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 を返す。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configure_japanese_font() -> str:
    """macOS の日本語対応フォントを matplotlib に設定し、採用フォント名を返す。"""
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


def exact_upper_bound_mpf(n: int) -> mpmath.mpf:
    """高精度 60 桁で sqrt(N / (2 * sqrt(3))) を返す。"""
    with mpmath.workdps(60):
        return mpmath.sqrt(mpmath.mpf(n) / (2 * mpmath.sqrt(3)))


def summarize_array(vals: np.ndarray) -> dict[str, float | int]:
    """配列の要約統計量を返す。"""
    if vals.size == 0:
        return {"count": 0}
    return {
        "count": int(vals.size),
        "min": float(np.min(vals)),
        "q05": float(np.quantile(vals, 0.05)),
        "q25": float(np.quantile(vals, 0.25)),
        "median": float(np.median(vals)),
        "mean": float(np.mean(vals)),
        "q75": float(np.quantile(vals, 0.75)),
        "q95": float(np.quantile(vals, 0.95)),
        "max": float(np.max(vals)),
        "std": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
    }


def scan_stage_b_bounds(
    packo_map: dict[int, tuple[Fraction, str]],
    target_map: dict[int, Fraction],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """段階 B: 公式 tar.gz から (B-1) 円を除く下限 と (B-2) 円を足す下限 で確実改善行を検出する。"""
    drop_hits: list[dict[str, Any]] = []
    add_candidates_to_check: list[int] = []
    monotone_vs_target_hits: list[int] = []

    # (B-2) の一次スクリーニング: N in [3, 2000] で S_target(N) - S_Packo(N-1) < 0.28 / sqrt(N)
    # および全 N <= 10000 で S_Packo(N-1) >= S_target(N)
    for n, tgt_frac in sorted(target_map.items()):
        if (n - 1) in packo_map:
            p_prev_frac = packo_map[n - 1][0]
            if p_prev_frac >= tgt_frac:
                monotone_vs_target_hits.append(n)
                add_candidates_to_check.append(n)
            elif 3 <= n <= 2000:
                gap_needed = float(tgt_frac - p_prev_frac)
                if gap_needed < 0.28 / math.sqrt(n):
                    add_candidates_to_check.append(n)

    needed_prev_ns = {n - 1 for n in add_candidates_to_check}
    prev_coords_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    scanned_tar_files = 0

    with tarfile.open(RAW_TAR, "r:gz") as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith(".txt"):
                continue
            stem = Path(member.name).stem
            if not stem.startswith("csqv"):
                continue
            try:
                m_n = int(stem[4:])
            except ValueError:
                continue
            scanned_tar_files += 1
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            raw_text = fobj.read().decode("ascii", errors="replace")

            # (B-1) m_n = N + 1 として、最小円を除いた下限が target(N) + 1e-9 を超えるか検査
            n_drop = m_n - 1
            check_drop = n_drop >= 1 and n_drop in target_map
            need_prev = m_n in needed_prev_ns
            if not check_drop and not need_prev:
                continue

            circles = parse_packomania_txt(raw_text)
            if len(circles) != m_n:
                continue

            if check_drop:
                rs_f = [float(c[2]) for c in circles]
                min_idx = int(np.argmin(rs_f))
                # 厳密有理数で (N+1 円の厳密和 - 最小円半径) を計算
                r_min_frac = Fraction(circles[min_idx][2])
                sum_all_frac = sum((Fraction(c[2]) for c in circles), Fraction(0))
                drop_lb_frac = sum_all_frac - r_min_frac
                tgt_frac = target_map[n_drop]
                margin = float(drop_lb_frac - tgt_frac)
                if margin > 1e-9:
                    drop_hits.append(
                        {
                            "n": n_drop,
                            "mode": "from_n_plus_1_drop_min",
                            "source_n": m_n,
                            "drop_lb_sum": f"{float(drop_lb_frac):.12f}",
                            "target_sum": f"{float(tgt_frac):.12f}",
                            "guaranteed_margin": margin,
                            "r_min_dropped": circles[min_idx][2],
                            "in_current_11": n_drop in CURRENT_11_NS,
                        }
                    )

            if need_prev:
                xs = np.array([float(c[0]) for c in circles], dtype=np.float64)
                ys = np.array([float(c[1]) for c in circles], dtype=np.float64)
                rs = np.array([float(c[2]) for c in circles], dtype=np.float64)
                prev_coords_cache[m_n] = (xs, ys, rs)

    # (B-2) アポロニウス最大空隙円による静的挿入下限
    add_hits: list[dict[str, Any]] = []
    add_checked_count = 0
    for n in sorted(add_candidates_to_check):
        if (n - 1) not in prev_coords_cache:
            continue
        add_checked_count += 1
        xs, ys, rs = prev_coords_cache[n - 1]
        voids = enumerate_apollonian_voids(xs, ys, rs, feas_tol=1e-10)
        if not voids:
            continue
        r_gap = float(voids[0].r)
        p_prev_val = float(packo_map[n - 1][0])
        tgt_val = float(target_map[n])
        est_lb = p_prev_val + r_gap
        margin = est_lb - tgt_val
        if margin > 1e-9:
            add_hits.append(
                {
                    "n": n,
                    "mode": "from_n_minus_1",
                    "source_n": n - 1,
                    "r_gap_est": r_gap,
                    "add_lb_sum_est": f"{est_lb:.12f}",
                    "target_sum": f"{tgt_val:.12f}",
                    "guaranteed_margin_est": margin,
                    "monotone_violation_vs_target": n in monotone_vs_target_hits,
                    "in_current_11": n in CURRENT_11_NS,
                }
            )

    drop_hits.sort(key=lambda d: d["guaranteed_margin"], reverse=True)
    add_hits.sort(key=lambda d: d["guaranteed_margin_est"], reverse=True)
    meta = {
        "scanned_tar_files": scanned_tar_files,
        "monotone_violation_vs_target_count": len(monotone_vs_target_hits),
        "monotone_violation_vs_target_ns": monotone_vs_target_hits,
        "drop1_guaranteed_hit_count": len(drop_hits),
        "add1_screened_count": add_checked_count,
        "add1_guaranteed_hit_count": len(add_hits),
    }
    return drop_hits, add_hits, meta


def make_figures(
    n_packo: np.ndarray,
    r_packo: np.ndarray,
    n_hill: np.ndarray,
    r_hill: np.ndarray,
    n_front: np.ndarray,
    r_front: np.ndarray,
    band_rows: list[dict[str, Any]],
    overlap_r_packo: np.ndarray,
    overlap_gain: np.ndarray,
    overlap_n: np.ndarray,
    corr_summary: dict[str, Any],
    stage_c_top_ns: list[int],
    font_name: str,
) -> dict[str, str]:
    """3 枚の分析図を outputs/figures/ に生成し、SHA-256 を返す。"""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # Okabe-Ito colorblind-friendly palette
    c_blue = "#0072B2"
    c_orange = "#D55E00"
    c_green = "#009E73"
    c_purple = "#CC79A7"
    c_gray = "#666666"

    fig_hashes: dict[str, str] = {}

    # ------------------------------------------------------------------
    # 図 1: R(N) 全域プロット + 分布 + N 帯域別 b 推定値
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=180)

    ax = axes[0]
    ax.scatter(
        n_packo, r_packo, s=4, alpha=0.45, color=c_blue, label=f"Packomania 公式 (n={len(n_packo)})"
    )
    ax.scatter(
        n_hill, r_hill, s=4, alpha=0.45, color=c_orange, label=f"Hillenbrand 12/1 (n={len(n_hill)})"
    )
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, label="理論上界 R(N) = 0")
    ax.set_title("R(N) = S(N) − √(N/(2√3)) の推移（全範囲）")
    ax.set_xlabel("円の個数 N")
    ax.set_ylabel("ずれ R(N)（無次元・単位正方形）")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[1]
    bins = np.linspace(
        min(float(np.quantile(r_packo, 0.005)), float(np.quantile(r_front, 0.005))),
        0.0,
        45,
    )
    ax.hist(r_packo, bins=bins, alpha=0.55, color=c_blue, density=True, label="Packomania 公式")
    ax.hist(r_front, bins=bins, alpha=0.55, color=c_green, density=True, label="統合フロンティア max(P, H)")
    ax.axvline(float(np.median(r_packo)), color=c_blue, linestyle=":", linewidth=1.3)
    ax.axvline(float(np.median(r_front)), color=c_green, linestyle="-.", linewidth=1.3)
    ax.set_title("R(N) の分布（下位 0.5% 端を除く）")
    ax.set_xlabel("ずれ R(N)")
    ax.set_ylabel("確率密度")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[2]
    labels = [b["band"] for b in band_rows]
    x_pos = np.arange(len(labels))
    med_p = [b["packo_median"] for b in band_rows]
    q25_p = [b["packo_q25"] for b in band_rows]
    q75_p = [b["packo_q75"] for b in band_rows]
    med_f = [b["frontier_median"] for b in band_rows]
    q25_f = [b["frontier_q25"] for b in band_rows]
    q75_f = [b["frontier_q75"] for b in band_rows]

    ax.errorbar(
        x_pos - 0.12,
        med_p,
        yerr=[np.array(med_p) - np.array(q25_p), np.array(q75_p) - np.array(med_p)],
        fmt="o-",
        color=c_blue,
        capsize=3,
        linewidth=1.2,
        markersize=4,
        label="公式 中央値 (IQR)",
    )
    ax.errorbar(
        x_pos + 0.12,
        med_f,
        yerr=[np.array(med_f) - np.array(q25_f), np.array(q75_f) - np.array(med_f)],
        fmt="s-",
        color=c_green,
        capsize=3,
        linewidth=1.2,
        markersize=4,
        label="統合フロンティア 中央値 (IQR)",
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    ax.set_title("N の範囲ごとの定数項 b 推定値（中央値と四分位範囲）")
    ax.set_xlabel("N の範囲")
    ax.set_ylabel("推定値 b = median R(N)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.suptitle(
        f"Packomania csqv (2026-11-17) vs Hillenbrand (2026-12-01): 理論曲線 S(N) ≈ √(N/(2√3)) + b の残差分析 [font: {font_name}]",
        fontsize=11,
        y=1.01,
    )
    fig.tight_layout()
    p1 = FIG_DIR / "rn_overview_and_distribution.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    fig_hashes[p1.as_posix()] = sha256_file(p1)

    # ------------------------------------------------------------------
    # 図 2: 層が切り替わる付近の振動（横軸 sqrt(N) で 3 帯域を拡大表示）
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(3, 1, figsize=(13.5, 10.5), dpi=180)
    zoom_specs = [
        ("層切替振動（拡大 1: N = 1〜500, √N = 1〜22.4）", 1, 500),
        ("層切替振動（拡大 2: N = 500〜1500, √N = 22.4〜38.7；探索重点帯域）", 500, 1500),
        ("層切替振動（拡大 3: N = 1500〜5000, √N = 38.7〜70.7）", 1500, 5000),
    ]
    top_set = set(stage_c_top_ns[:30])
    for ax, (title, lo, hi) in zip(axes, zoom_specs, strict=True):
        mp = (n_packo >= lo) & (n_packo <= hi)
        mf = (n_front >= lo) & (n_front <= hi)
        ax.plot(
            np.sqrt(n_packo[mp]),
            r_packo[mp],
            linewidth=0.8,
            alpha=0.55,
            color=c_blue,
            label="Packomania 公式",
        )
        ax.plot(
            np.sqrt(n_front[mf]),
            r_front[mf],
            linewidth=1.1,
            alpha=0.88,
            color=c_green,
            label="統合フロンティア max(P, H)",
        )
        # 平方数 k^2（正方格子の層切替目安）に薄い縦線
        k_lo = max(2, math.ceil(math.sqrt(lo)))
        k_hi = math.floor(math.sqrt(hi))
        for k in range(k_lo, k_hi + 1):
            ax.axvline(float(k), color=c_gray, linestyle=":", linewidth=0.55, alpha=0.45)

        # 探索上位候補（N in top_set）を強調
        m_top = mf & np.isin(n_front, list(top_set))
        if np.any(m_top):
            ax.scatter(
                np.sqrt(n_front[m_top]),
                r_front[m_top],
                s=22,
                color=c_orange,
                zorder=5,
                label="段階 C 下側外れ値 上位候補",
            )
        # 現行 11 行もマーク
        m_11 = mf & np.isin(n_front, list(CURRENT_11_NS))
        if np.any(m_11):
            ax.scatter(
                np.sqrt(n_front[m_11]),
                r_front[m_11],
                s=30,
                marker="^",
                color=c_purple,
                zorder=6,
                label="現行 11 行（研磨対象）",
            )

        ax.set_title(title)
        ax.set_xlabel("√N（縦点線は平方数 N = k² の位置）")
        ax.set_ylabel("ずれ R(N)")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, loc="lower right", ncol=2)

    fig.suptitle(
        "R(N) = S(N) − √(N/(2√3)) に現れる √N 周期の層切替振動と下側外れ値候補",
        fontsize=11.5,
        y=1.005,
    )
    fig.tight_layout()
    p2 = FIG_DIR / "rn_layer_oscillations.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    fig_hashes[p2.as_posix()] = sha256_file(p2)

    # ------------------------------------------------------------------
    # 図 3: 事後探索的分析 — 公式 R(N) vs Hillenbrand 改善幅
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=180)

    ax = axes[0]
    sc = ax.scatter(
        overlap_r_packo,
        overlap_gain,
        c=overlap_n,
        cmap="viridis",
        s=6,
        alpha=0.45,
    )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("円の個数 N")
    ax.set_yscale("symlog", linthresh=1e-5)
    ov = corr_summary["overlap_only"]
    ax.set_title(
        f"【事後探索】公式 R(N) vs Hillenbrand 改善幅 (重複 n={ov['n']})\n"
        f"Spearman ρ = {ov['spearman_rho']:+.4f} (p={ov['spearman_p']:.2e}), "
        f"Kendall τ = {ov['kendall_tau']:+.4f}"
    )
    ax.set_xlabel("公式 Packomania のずれ R_official(N)")
    ax.set_ylabel("Hillenbrand 改善幅 ΔS = S_Hill − S_official (symlog)")
    ax.grid(alpha=0.25)

    ax = axes[1]
    strat = corr_summary["stratified_by_band"]
    s_labels = [s["band"] for s in strat]
    s_rhos = [s["spearman_rho"] for s in strat]
    y_pos = np.arange(len(s_labels))
    bar_colors = [c_blue if v < 0 else c_orange for v in s_rhos]
    ax.barh(y_pos, s_rhos, color=bar_colors, alpha=0.8)
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{s['band']} (n={s['n']})" for s in strat], fontsize=8.5)
    ax.set_xlabel("Spearman 順位相関係数 ρ（負ほど R(N) が小さい行の改善幅が大きい）")
    ax.set_title("N 帯域別の層別 Spearman 相関（N による交絡の確認）")
    ax.set_xlim(-1.0, 1.0)
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "事後の探索的分析: 公式記録で R(N) が小さい行ほど Hillenbrand 12/1 公開版の改善幅が大きいか",
        fontsize=11,
        y=1.01,
    )
    fig.tight_layout()
    p3 = FIG_DIR / "rn_vs_hillenbrand_gain.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    fig_hashes[p3.as_posix()] = sha256_file(p3)

    return fig_hashes


def main() -> None:
    """全行上界検証・R(N) & b 分析・相関・G5 段階 A〜C・作図を一括実行する。"""
    verify_frozen_code_hashes()
    font_name = configure_japanese_font()

    # 1. 公式 5,112 行読込
    audit_df = pl.read_csv(
        OUTPUT_DIR / "audit_csqv_table.csv",
        schema_overrides={
            "sum_radii_html_str": pl.String,
            "sum_radii_txt_str": pl.String,
        },
    )
    packo_map: dict[int, tuple[Fraction, str]] = {}
    packo_txt_map: dict[int, Fraction] = {}
    for row in audit_df.select(["n", "sum_radii_html_str", "sum_radii_txt_str"]).iter_rows():
        n = int(row[0])
        html_s = str(row[1]).strip()
        txt_s = str(row[2]).strip()
        packo_map[n] = (Fraction(html_s), html_s)
        packo_txt_map[n] = Fraction(txt_s)

    # 2. Hillenbrand 5,029 行読込
    hill_map: dict[int, tuple[Fraction, str]] = {}
    with HILLENBRAND_CSV.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            n = int(row["N"])
            hill_map[n] = (Fraction(row["radius_sum_exact"]), row["radius_sum_12dp"].strip())

    all_ns = sorted(set(packo_map.keys()) | set(hill_map.keys()))

    # 3. 高精度 60 桁で S(N) < sqrt(N / (2*sqrt(3))) を全行検証
    packo_violations: list[dict[str, Any]] = []
    hill_violations: list[dict[str, Any]] = []
    min_margin_packo = (mpmath.mpf("inf"), -1)
    min_margin_hill = (mpmath.mpf("inf"), -1)

    ub_float: dict[int, float] = {}
    r_packo_map: dict[int, float] = {}
    r_hill_map: dict[int, float] = {}
    target_map: dict[int, Fraction] = {}
    target_owner_map: dict[int, str] = {}
    r_front_map: dict[int, float] = {}

    with mpmath.workdps(60):
        c_denom = 2 * mpmath.sqrt(3)
        for n in all_ns:
            ub = mpmath.sqrt(mpmath.mpf(n) / c_denom)
            ub_float[n] = float(ub)

            if n in packo_map:
                pf_html, ps_html = packo_map[n]
                pf_txt = packo_txt_map[n]
                p_mp = mpmath.mpf(pf_html.numerator) / mpmath.mpf(pf_html.denominator)
                p_txt_mp = mpmath.mpf(pf_txt.numerator) / mpmath.mpf(pf_txt.denominator)
                margin_h = ub - p_mp
                margin_t = ub - p_txt_mp
                if margin_h <= 0 or margin_t <= 0:
                    packo_violations.append({"n": n, "html": ps_html, "margin": float(margin_h)})
                if margin_h < min_margin_packo[0]:
                    min_margin_packo = (margin_h, n)
                r_packo_map[n] = float(p_mp - ub)

            if n in hill_map:
                hf, hs = hill_map[n]
                h_mp = mpmath.mpf(hf.numerator) / mpmath.mpf(hf.denominator)
                margin_hill = ub - h_mp
                if margin_hill <= 0:
                    hill_violations.append({"n": n, "hill_12d": hs, "margin": float(margin_hill)})
                if margin_hill < min_margin_hill[0]:
                    min_margin_hill = (margin_hill, n)
                r_hill_map[n] = float(h_mp - ub)

            # 段階 A: 超えるべき値 = max(Packomania, Hillenbrand)
            if n in packo_map and n in hill_map:
                if hill_map[n][0] > packo_map[n][0]:
                    target_map[n] = hill_map[n][0]
                    target_owner_map[n] = "Hillenbrand_2026-12-01"
                    r_front_map[n] = r_hill_map[n]
                else:
                    target_map[n] = packo_map[n][0]
                    target_owner_map[n] = "Packomania_2026-11-17"
                    r_front_map[n] = r_packo_map[n]
            elif n in packo_map:
                target_map[n] = packo_map[n][0]
                target_owner_map[n] = "Packomania_2026-11-17"
                r_front_map[n] = r_packo_map[n]
            else:
                target_map[n] = hill_map[n][0]
                target_owner_map[n] = "Hillenbrand_2026-12-01_only"
                r_front_map[n] = r_hill_map[n]

    # 段階 A テーブルを .gitignore 対象 data/interim/ へ保存（原表の公開領域再掲を避ける）
    stage_a_path = INTERIM_DIR / "g5_stage_a_target_table.csv"
    with stage_a_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "n",
                "packo_12d",
                "hill_12d",
                "target_12d",
                "target_owner",
                "hill_minus_packo",
                "r_packo",
                "r_hill",
                "r_frontier",
                "in_current_11",
            ]
        )
        for n in all_ns:
            p_s = packo_map[n][1] if n in packo_map else ""
            h_s = hill_map[n][1] if n in hill_map else ""
            t_f = target_map[n]
            gain_s = (
                f"{float(hill_map[n][0] - packo_map[n][0]):.12f}"
                if (n in packo_map and n in hill_map)
                else ""
            )
            w.writerow(
                [
                    n,
                    p_s,
                    h_s,
                    f"{float(t_f):.12f}",
                    target_owner_map[n],
                    gain_s,
                    f"{r_packo_map[n]:.12f}" if n in r_packo_map else "",
                    f"{r_hill_map[n]:.12f}" if n in r_hill_map else "",
                    f"{r_front_map[n]:.12f}",
                    n in CURRENT_11_NS,
                ]
            )

    # 4. N 帯域別 b 推定値
    n_packo = np.array(sorted(r_packo_map.keys()), dtype=np.int64)
    r_packo = np.array([r_packo_map[int(n)] for n in n_packo], dtype=np.float64)
    n_hill = np.array(sorted(r_hill_map.keys()), dtype=np.int64)
    r_hill = np.array([r_hill_map[int(n)] for n in n_hill], dtype=np.float64)
    n_front = np.array(all_ns, dtype=np.int64)
    r_front = np.array([r_front_map[int(n)] for n in n_front], dtype=np.float64)

    band_rows: list[dict[str, Any]] = []
    for label, lo, hi in N_BANDS:
        vp = r_packo[(n_packo >= lo) & (n_packo <= hi)]
        vh = r_hill[(n_hill >= lo) & (n_hill <= hi)]
        vf = r_front[(n_front >= lo) & (n_front <= hi)]
        sp = summarize_array(vp)
        sh = summarize_array(vh)
        sf = summarize_array(vf)
        band_rows.append(
            {
                "band": label,
                "n_lo": lo,
                "n_hi": hi,
                "packo_count": sp["count"],
                "packo_median": sp.get("median"),
                "packo_mean": sp.get("mean"),
                "packo_q25": sp.get("q25"),
                "packo_q75": sp.get("q75"),
                "packo_min": sp.get("min"),
                "hill_count": sh["count"],
                "hill_median": sh.get("median"),
                "hill_mean": sh.get("mean"),
                "hill_q25": sh.get("q25"),
                "hill_q75": sh.get("q75"),
                "frontier_count": sf["count"],
                "frontier_median": sf.get("median"),
                "frontier_mean": sf.get("mean"),
                "frontier_q25": sf.get("q25"),
                "frontier_q75": sf.get("q75"),
                "frontier_min": sf.get("min"),
            }
        )

    band_csv = OUTPUT_DIR / "stage_c_rn_band_summary.csv"
    with band_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(band_rows[0].keys()))
        writer.writeheader()
        writer.writerows(band_rows)

    # 5. 事後探索的分析: 公式 R(N) vs Hillenbrand 改善幅の順位相関
    overlap_ns = sorted(set(packo_map.keys()) & set(hill_map.keys()))
    ov_n = np.array(overlap_ns, dtype=np.int64)
    ov_r = np.array([r_packo_map[n] for n in overlap_ns], dtype=np.float64)
    ov_gain = np.array(
        [float(hill_map[n][0] - packo_map[n][0]) for n in overlap_ns], dtype=np.float64
    )
    sp_ov = stats.spearmanr(ov_r, ov_gain)
    kt_ov = stats.kendalltau(ov_r, ov_gain)

    all_p_gain = np.array(
        [
            max(0.0, float(hill_map[int(n)][0] - packo_map[int(n)][0]))
            if int(n) in hill_map
            else 0.0
            for n in n_packo
        ],
        dtype=np.float64,
    )
    sp_all = stats.spearmanr(r_packo, all_p_gain)
    kt_all = stats.kendalltau(r_packo, all_p_gain)

    strat_corr: list[dict[str, Any]] = []
    for label, lo, hi in (
        ("101-500", 101, 500),
        ("501-1000", 501, 1000),
        ("1001-1500", 1001, 1500),
        ("1501-2000", 1501, 2000),
        ("2001-3000", 2001, 3000),
        ("3001-5000", 3001, 5000),
        ("5001-10000", 5001, 10000),
    ):
        m = (ov_n >= lo) & (ov_n <= hi)
        if int(np.sum(m)) >= 5:
            sr = stats.spearmanr(ov_r[m], ov_gain[m])
            kr = stats.kendalltau(ov_r[m], ov_gain[m])
            strat_corr.append(
                {
                    "band": label,
                    "n": int(np.sum(m)),
                    "spearman_rho": float(sr.statistic),
                    "spearman_p": float(sr.pvalue),
                    "kendall_tau": float(kr.statistic),
                    "kendall_p": float(kr.pvalue),
                }
            )

    corr_summary = {
        "analysis_type": "事後の探索的分析（post-hoc exploratory analysis; 主判定には混ぜない）",
        "overlap_only": {
            "n": len(overlap_ns),
            "spearman_rho": float(sp_ov.statistic),
            "spearman_p": float(sp_ov.pvalue),
            "kendall_tau": float(kt_ov.statistic),
            "kendall_p": float(kt_ov.pvalue),
            "gain_positive_count": int(np.sum(ov_gain > 0)),
        },
        "all_5112_official_missing_as_zero": {
            "n": len(n_packo),
            "spearman_rho": float(sp_all.statistic),
            "spearman_p": float(sp_all.pvalue),
            "kendall_tau": float(kt_all.statistic),
            "kendall_p": float(kt_all.pvalue),
        },
        "stratified_by_band": strat_corr,
    }

    # 6. 段階 B: 円を除く・足す下限による確実改善行の探索
    drop_hits, add_hits, stage_b_meta = scan_stage_b_bounds(packo_map, target_map)

    # 7. 段階 C: R(N) 下側外れ値による探索対象選定（N in [50, 1500] かつ現行 11 行除外）
    # 局所中央値（N の前後 ±25 行のフロンティア中央値）からの下側乖離と、公式配置からの到達性を算出
    front_idx = {int(n): i for i, n in enumerate(n_front)}
    stage_c_pool: list[dict[str, Any]] = []
    for n in range(50, 1501):
        if n in CURRENT_11_NS or n not in packo_map or n not in r_front_map:
            continue
        idx = front_idx[n]
        lo_i = max(0, idx - 25)
        hi_i = min(len(r_front), idx + 26)
        local_med = float(np.median(r_front[lo_i:hi_i]))
        r_f = r_front_map[n]
        local_dip = r_f - local_med
        hill_lead = (
            max(0.0, float(hill_map[n][0] - packo_map[n][0])) if n in hill_map else 0.0
        )
        # 到達容易性: Hillenbrand がリードしていない行またはリードが小さい行 (< 0.001)
        reachable_from_packo = hill_lead < 0.001
        stage_c_pool.append(
            {
                "n": n,
                "r_frontier": r_f,
                "local_median_b": local_med,
                "local_dip": local_dip,
                "packo_12d": packo_map[n][1],
                "target_12d": f"{float(target_map[n]):.12f}",
                "target_owner": target_owner_map[n],
                "hill_lead_over_packo": hill_lead,
                "reachable_from_packo": reachable_from_packo,
            }
        )

    # 2 種類の順位:
    # (a) 全体で R(N) が下側に最も外れた上位 50 行（局所 dip 順・絶対 R 順）
    # (b) 公式配置から直接到達しやすい（hill_lead < 0.001）中で R(N) が下側の優先探索キュー
    by_abs_r = sorted(stage_c_pool, key=lambda d: d["r_frontier"])
    by_local_dip = sorted(stage_c_pool, key=lambda d: d["local_dip"])
    reachable_by_abs_r = [d for d in by_abs_r if d["reachable_from_packo"]]
    reachable_by_dip = [d for d in by_local_dip if d["reachable_from_packo"]]

    # G5 60 秒スクリーニング用統合キュー作成（重複排除・最大 120 行）
    queue_entries: list[dict[str, Any]] = []
    seen_ns: set[int] = set(CURRENT_11_NS)

    # Priority 1: Stage B 確実改善行（drop-1, add-1）
    for item in drop_hits:
        n = int(item["n"])
        if n not in seen_ns and n <= 1600:
            seen_ns.add(n)
            queue_entries.append(
                {
                    "priority": "B1_drop1_guaranteed",
                    "n": n,
                    "start_mode": "from_n_plus_1_drop_min",
                    "r_frontier": r_front_map[n],
                    "hill_lead_over_packo": (
                        max(0.0, float(hill_map[n][0] - packo_map[n][0]))
                        if (n in hill_map and n in packo_map)
                        else 0.0
                    ),
                    "target_12d": item["target_sum"],
                    "guaranteed_margin": item["guaranteed_margin"],
                }
            )
    for item in add_hits:
        n = int(item["n"])
        if n not in seen_ns and n <= 1600:
            seen_ns.add(n)
            queue_entries.append(
                {
                    "priority": "B2_add1_guaranteed",
                    "n": n,
                    "start_mode": "from_n_minus_1",
                    "r_frontier": r_front_map[n],
                    "hill_lead_over_packo": (
                        max(0.0, float(hill_map[n][0] - packo_map[n][0]))
                        if (n in hill_map and n in packo_map)
                        else 0.0
                    ),
                    "target_12d": item["target_sum"],
                    "guaranteed_margin": item["guaranteed_margin_est"],
                }
            )

    # Priority 2: Stage C 公式から到達しやすい下側外れ値（Packomania がフロンティアまたは差 < 0.001）
    # 絶対 R 下位と局所 dip 下位を交互に採用（N <= 1500）
    interleaved: list[tuple[str, dict[str, Any]]] = []
    max_len = max(len(reachable_by_abs_r), len(reachable_by_dip))
    for i in range(min(max_len, 100)):
        if i < len(reachable_by_abs_r):
            interleaved.append(("C1_reachable_low_R", reachable_by_abs_r[i]))
        if i < len(reachable_by_dip):
            interleaved.append(("C2_reachable_local_dip", reachable_by_dip[i]))
    for prio, item in interleaved:
        n = int(item["n"])
        if n in seen_ns:
            continue
        seen_ns.add(n)
        queue_entries.append(
            {
                "priority": prio,
                "n": n,
                "start_mode": "from_n",
                "r_frontier": item["r_frontier"],
                "local_dip": item["local_dip"],
                "hill_lead_over_packo": item["hill_lead_over_packo"],
                "target_12d": item["target_12d"],
                "target_owner": item["target_owner"],
            }
        )
        if len(queue_entries) >= 120:
            break

    # 8. 図の生成
    fig_hashes = make_figures(
        n_packo=n_packo,
        r_packo=r_packo,
        n_hill=n_hill,
        r_hill=r_hill,
        n_front=n_front,
        r_front=r_front,
        band_rows=band_rows,
        overlap_r_packo=ov_r,
        overlap_gain=ov_gain,
        overlap_n=ov_n,
        corr_summary=corr_summary,
        stage_c_top_ns=[int(d["n"]) for d in reachable_by_abs_r[:30]],
        font_name=font_name,
    )

    # 9. 結果 JSON 書き出し
    analysis_payload = {
        "gate": "STAGE_C_RN_AND_UPPER_BOUND_ANALYSIS",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "theory_curve": "S(N) ≈ sqrt(N / (2 * sqrt(3))) + b",
        "leading_coeff_sqrt_1_over_2sqrt3": float(1.0 / math.sqrt(2.0 * math.sqrt(3.0))),
        "upper_bound_check_60d": {
            "packomania_total_rows": len(packo_map),
            "packomania_violations_count": len(packo_violations),
            "packomania_min_margin": float(min_margin_packo[0]),
            "packomania_closest_n": int(min_margin_packo[1]),
            "hillenbrand_total_rows": len(hill_map),
            "hillenbrand_violations_count": len(hill_violations),
            "hillenbrand_min_margin": float(min_margin_hill[0]),
            "hillenbrand_closest_n": int(min_margin_hill[1]),
        },
        "overall_rn_summary": {
            "packomania": summarize_array(r_packo),
            "hillenbrand": summarize_array(r_hill),
            "combined_frontier": summarize_array(r_front),
        },
        "band_summary": band_rows,
        "posthoc_rank_correlation_official_rn_vs_hillenbrand_gain": corr_summary,
        "stage_b_summary": stage_b_meta,
        "stage_b_drop1_hits": drop_hits[:30],
        "stage_b_add1_hits": add_hits[:30],
        "stage_c_top20_all_by_abs_r_50_1500": by_abs_r[:20],
        "stage_c_top20_reachable_by_abs_r_50_1500": reachable_by_abs_r[:20],
        "stage_c_top20_reachable_by_local_dip_50_1500": reachable_by_dip[:20],
        "figures_sha256": fig_hashes,
        "font_used": font_name,
    }
    analysis_path = OUTPUT_DIR / "stage_c_rn_analysis.json"
    analysis_path.write_text(
        json.dumps(analysis_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    queue_payload = {
        "gate": "G5_TARGET_QUEUE",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "total_queued": len(queue_entries),
        "stage_b_count": sum(1 for q in queue_entries if q["priority"].startswith("B")),
        "stage_c_count": sum(1 for q in queue_entries if q["priority"].startswith("C")),
        "excluded_current_11": sorted(CURRENT_11_NS),
        "entries": queue_entries,
    }
    queue_path = OUTPUT_DIR / "g5_target_queue.json"
    queue_path.write_text(
        json.dumps(queue_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("=== UPPER BOUND S(N) < sqrt(N/(2*sqrt(3))) ===")
    print(
        f"Packomania ({len(packo_map)} rows): violations={len(packo_violations)}, "
        f"min_margin={float(min_margin_packo[0]):.9f} at N={min_margin_packo[1]}"
    )
    print(
        f"Hillenbrand ({len(hill_map)} rows): violations={len(hill_violations)}, "
        f"min_margin={float(min_margin_hill[0]):.9f} at N={min_margin_hill[1]}"
    )
    print("\n=== POST-HOC CORRELATION (Official R(N) vs Hillenbrand Gain) ===")
    print(
        f"Overlap (n={len(overlap_ns)}): Spearman rho={float(sp_ov.statistic):+.4f} "
        f"(p={float(sp_ov.pvalue):.3e}), Kendall tau={float(kt_ov.statistic):+.4f}"
    )
    print(
        f"All 5112 (missing=0): Spearman rho={float(sp_all.statistic):+.4f} "
        f"(p={float(sp_all.pvalue):.3e})"
    )
    print("\n=== STAGE B GUARANTEED HITS ===")
    print(
        f"monotone_vs_target={len(stage_b_meta['monotone_violation_vs_target_ns'])}, "
        f"drop1_hits={len(drop_hits)}, add1_hits={len(add_hits)} "
        f"(add1_screened={stage_b_meta['add1_screened_count']})"
    )
    if drop_hits:
        print("Top drop1 hits:", [(d["n"], round(d["guaranteed_margin"], 6)) for d in drop_hits[:10]])
    if add_hits:
        print("Top add1 hits:", [(d["n"], round(d["guaranteed_margin_est"], 6)) for d in add_hits[:10]])
    print("\n=== G5 TARGET QUEUE ===")
    print(
        f"Queued {len(queue_entries)} targets (B={queue_payload['stage_b_count']}, "
        f"C={queue_payload['stage_c_count']})"
    )
    print(
        "Top 15 queue:",
        [(q["n"], q["priority"], round(q["r_frontier"], 4), round(q["hill_lead_over_packo"], 6)) for q in queue_entries[:15]],
    )
    print("\n=== OUTPUT SHA256 ===")
    for p in (analysis_path, band_csv, queue_path):
        print(f"{sha256_file(p)}  {p.as_posix()}")
    for k, v in fig_hashes.items():
        print(f"{v}  {k}")


if __name__ == "__main__":
    main()
