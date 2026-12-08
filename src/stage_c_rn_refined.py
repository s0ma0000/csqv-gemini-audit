"""R(N) 成果物の精緻化（項目 4）および G5 第 2 ラウンド比較実験プロトコル生成（項目 3 事前準備）。

実施内容:
1. N 帯域別 b = median R(N) の誤差棒を「移動ブロック・ブートストラップ 95% 信頼区間」に更新
   （各帯域の振動 1 周期 2.15*sqrt(N_mid) に基づくブロック長 L、B=2000 反復）。
2. R_frontier(sqrt(N)) の Lomb-Scargle スペクトルを解析し、有意な周期
   （P1 ≈ 1.075 ≈ (4/3)^(1/4), P2 ≈ 0.931 ≈ (3/4)^(1/4) と高調波）を検出・図示。
   平方数 N=k^2 の縦線を削除し、滑らか成分＋周期高調波モデルの当てはめ曲線を重ねる。
3. 公式 R(N) vs Hillenbrand 改善幅の順位相関に、数学的結合・平均への回帰の機械的基準
   （解析値 -σ_P/sqrt(σ_P^2+σ_H^2)、1000 回順列帰無ベースライン ρ_mech_perm、
   および結合のない純相関 ρ(R_official, R_Hill)）を併記。
4. 第 2 ラウンド（N=501..1500 の未試行行から狙い撃ち群 45 行 vs 無作為群 45 行、
   交互順・60 秒・フィッシャー正確検定）の厳密プロトコルを outputs/g5_round2_protocol.json に生成。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

import matplotlib
import mpmath
import numpy as np
import polars as pl
from scipy import signal, stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.exploratory_eval_ablation import verify_frozen_code_hashes
from src.exploratory_record_search import EXPECTED_10_ROWS
from src.kkt_diagnostics import DEV_ROWS, EVAL_ROWS

OUTPUT_DIR = Path("outputs")
FIG_DIR = OUTPUT_DIR / "figures"
INTERIM_DIR = Path("data/interim")
HILLENBRAND_CSV = INTERIM_DIR / "hillenbrand_results_2026-12-01.csv"

G2_ROWS: tuple[int, ...] = (501, 546, 603)
ROUND2_SEED = 20261206
ROUND2_ARM_SIZE = 45
BOOTSTRAP_B = 2000
PERM_B = 1000
HARMONIC_PERIODS: tuple[float, float] = (1.075, 0.931)
HARMONIC_ORDERS: tuple[int, ...] = (1, 2, 3)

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


def moving_block_bootstrap_median_ci(
    vals: np.ndarray,
    block_len: int,
    n_boot: int = BOOTSTRAP_B,
    seed: int = ROUND2_SEED,
) -> dict[str, float | int]:
    """時系列・空間的自己相関を考慮した移動ブロック・ブートストラップで中央値の 95% CI を算出する。"""
    m = len(vals)
    if m == 0:
        return {"count": 0}
    med = float(np.median(vals))
    if m < 4:
        return {
            "count": m,
            "median": med,
            "block_len": 1,
            "ci95_lo": float(np.min(vals)),
            "ci95_hi": float(np.max(vals)),
            "boot_se": 0.0,
        }
    blk = max(1, min(block_len, max(1, m // 3)))
    max_start = m - blk + 1
    n_blocks = math.ceil(m / blk)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, max_start, size=(n_boot, n_blocks))
    offsets = np.arange(blk)[None, None, :]
    idx = (starts[:, :, None] + offsets).reshape(n_boot, n_blocks * blk)[:, :m]
    boot_meds = np.median(vals[idx], axis=1)
    lo, hi = np.quantile(boot_meds, [0.025, 0.975])
    return {
        "count": m,
        "median": med,
        "block_len": int(blk),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "boot_se": float(np.std(boot_meds, ddof=1)),
    }


def fit_smooth_and_harmonic_model(
    u: np.ndarray,
    y: np.ndarray,
    periods: tuple[float, ...] = HARMONIC_PERIODS,
    orders: tuple[int, ...] = HARMONIC_ORDERS,
) -> dict[str, Any]:
    """u = sqrt(N) 上で、滑らか成分（2 次多項式）＋指定周期と高調波の OLS 当てはめを行う。"""
    u_mean = float(np.mean(u))
    u_std = float(np.std(u)) if float(np.std(u)) > 0 else 1.0
    u_norm = (u - u_mean) / u_std

    cols: list[np.ndarray] = [np.ones_like(u), u_norm, u_norm**2]
    term_names: list[str] = ["const", "u_norm", "u_norm^2"]
    for p in periods:
        for k in orders:
            w = 2.0 * math.pi * k / p
            cols.append(np.cos(w * u))
            cols.append(np.sin(w * u))
            term_names.append(f"cos(2pi*{k}u/{p})")
            term_names.append(f"sin(2pi*{k}u/{p})")

    design = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)

    y_smooth = design[:, :3] @ beta[:3]
    y_periodic = design[:, 3:] @ beta[3:]
    y_hat = y_smooth + y_periodic
    resid = y - y_hat

    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    ss_smooth = float(np.sum((y - y_smooth) ** 2))
    ss_res = float(np.sum(resid**2))
    r2_total = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    r2_periodic_given_smooth = 1.0 - ss_res / ss_smooth if ss_smooth > 0 else 0.0

    # 各高調波の振幅を記録
    harmonics_amp: list[dict[str, float | int]] = []
    pos = 3
    for p in periods:
        for k in orders:
            a_c = float(beta[pos])
            b_s = float(beta[pos + 1])
            pos += 2
            harmonics_amp.append(
                {
                    "base_period": p,
                    "order": k,
                    "effective_period": p / k,
                    "amplitude": math.hypot(a_c, b_s),
                }
            )

    return {
        "y_smooth": y_smooth,
        "y_periodic": y_periodic,
        "y_hat": y_hat,
        "resid": resid,
        "beta": [float(v) for v in beta],
        "term_names": term_names,
        "r2_total": r2_total,
        "r2_periodic_given_smooth": r2_periodic_given_smooth,
        "resid_std": float(np.std(resid, ddof=1)),
        "harmonics_amplitudes": harmonics_amp,
    }


def compute_periodogram_with_threshold(
    u: np.ndarray,
    y_detrended: np.ndarray,
    n_perm: int = 300,
    seed: int = ROUND2_SEED,
) -> dict[str, Any]:
    """Lomb-Scargle ペリオドグラムと順列 99.9% 有意水準・上位ピークを算出する。"""
    freqs = np.linspace(0.20, 3.60, 2400)
    ang_freqs = 2.0 * math.pi * freqs
    y0 = y_detrended - np.mean(y_detrended)
    pgram = signal.lombscargle(u, y0, ang_freqs, normalize=True)

    # 順列帰無分布での最大パワー 99.9% 点（多重検定補正済み）
    rng = np.random.default_rng(seed)
    max_null = np.empty(n_perm, dtype=np.float64)
    for b in range(n_perm):
        yp = rng.permutation(y0)
        max_null[b] = float(np.max(signal.lombscargle(u, yp, ang_freqs, normalize=True)))
    thresh_999 = float(np.quantile(max_null, 0.999))
    thresh_99 = float(np.quantile(max_null, 0.99))

    peak_idx, _ = signal.find_peaks(pgram, height=thresh_99, distance=18)
    peaks = sorted(
        [
            {
                "freq_per_sqrt_n": float(freqs[i]),
                "period_in_sqrt_n": float(1.0 / freqs[i]),
                "normalized_power": float(pgram[i]),
                "exceeds_perm_999": bool(pgram[i] > thresh_999),
            }
            for i in peak_idx
        ],
        key=lambda d: d["normalized_power"],
        reverse=True,
    )
    return {
        "freqs": freqs,
        "pgram": pgram,
        "thresh_99": thresh_99,
        "thresh_999": thresh_999,
        "top_peaks": peaks[:12],
    }


def compute_correlation_with_mechanical_baseline(
    r_off: np.ndarray,
    r_hill: np.ndarray,
    n_perm: int = PERM_B,
    seed: int = ROUND2_SEED,
) -> dict[str, float | int]:
    """観測相関と、数学的結合・平均への回帰による機械的基準および結合のない純相関を算出する。"""
    gain = r_hill - r_off
    sp_obs = stats.spearmanr(r_off, gain)
    kt_obs = stats.kendalltau(r_off, gain)
    pr_obs = stats.pearsonr(r_off, gain)

    # 結合のない純相関: R_official と R_Hill そのものの相関
    sp_decoupled = stats.spearmanr(r_off, r_hill)
    pr_decoupled = stats.pearsonr(r_off, r_hill)

    # 解析的な機械的基準（X=R_off と Z=R_Hill が独立なときの Corr(X, Z-X)）
    sig_p = float(np.std(r_off, ddof=1))
    sig_h = float(np.std(r_hill, ddof=1))
    r_mech_analytic = (
        -sig_p / math.sqrt(sig_p**2 + sig_h**2) if (sig_p > 0 or sig_h > 0) else 0.0
    )

    # 順列帰無分布での機械的基準 Spearman ρ(R_off, perm(R_Hill) - R_off)
    rng = np.random.default_rng(seed)
    perm_rhos = np.empty(n_perm, dtype=np.float64)
    for b in range(n_perm):
        rh_p = rng.permutation(r_hill)
        perm_rhos[b] = float(stats.spearmanr(r_off, rh_p - r_off).statistic)

    return {
        "n": len(r_off),
        "spearman_obs": float(sp_obs.statistic),
        "spearman_obs_p": float(sp_obs.pvalue),
        "kendall_obs": float(kt_obs.statistic),
        "pearson_obs": float(pr_obs.statistic),
        "sigma_official": sig_p,
        "sigma_hillenbrand": sig_h,
        "variance_ratio_sigmaH_over_sigmaP": sig_h / sig_p if sig_p > 0 else 0.0,
        "pearson_mechanical_independent_baseline": r_mech_analytic,
        "spearman_mechanical_perm_mean": float(np.mean(perm_rhos)),
        "spearman_mechanical_perm_ci95_lo": float(np.quantile(perm_rhos, 0.025)),
        "spearman_mechanical_perm_ci95_hi": float(np.quantile(perm_rhos, 0.975)),
        "spearman_obs_minus_mech": float(sp_obs.statistic) - float(np.mean(perm_rhos)),
        "decoupled_spearman_r_off_vs_r_hill": float(sp_decoupled.statistic),
        "decoupled_spearman_p": float(sp_decoupled.pvalue),
        "decoupled_pearson_r_off_vs_r_hill": float(pr_decoupled.statistic),
    }


def main() -> None:
    """R(N) 精緻化・図 3 枚再生成・第 2 ラウンド比較プロトコル JSON 生成を実行する。"""
    parser = argparse.ArgumentParser(description="R(N) 精緻化と図生成")
    parser.add_argument(
        "--skip-protocol",
        action="store_true",
        help="既存の outputs/g5_round2_protocol.json を上書きしない",
    )
    args = parser.parse_args()
    verify_frozen_code_hashes()
    font_name = configure_japanese_font()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 公式 5,112 行 & Hillenbrand 5,029 行の読込
    audit_df = pl.read_csv(
        OUTPUT_DIR / "audit_csqv_table.csv",
        schema_overrides={"sum_radii_html_str": pl.String, "sum_radii_txt_str": pl.String},
    )
    packo_map: dict[int, tuple[Fraction, str]] = {}
    packo_txt_map: dict[int, Fraction] = {}
    for row in audit_df.select(["n", "sum_radii_html_str", "sum_radii_txt_str"]).iter_rows():
        n = int(row[0])
        packo_map[n] = (Fraction(str(row[1]).strip()), str(row[1]).strip())
        packo_txt_map[n] = Fraction(str(row[2]).strip())

    hill_map: dict[int, tuple[Fraction, str]] = {}
    with HILLENBRAND_CSV.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            hill_map[int(row["N"])] = (
                Fraction(row["radius_sum_exact"]),
                row["radius_sum_12dp"].strip(),
            )

    all_ns = sorted(set(packo_map.keys()) | set(hill_map.keys()))

    # 2. 60 桁高精度で S(N) < sqrt(N/(2*sqrt(3))) 検証 & R(N) 算出
    packo_viol = 0
    hill_viol = 0
    min_m_p = (mpmath.mpf("inf"), -1)
    min_m_h = (mpmath.mpf("inf"), -1)
    r_packo_map: dict[int, float] = {}
    r_hill_map: dict[int, float] = {}
    r_front_map: dict[int, float] = {}
    target_map: dict[int, Fraction] = {}

    with mpmath.workdps(60):
        denom = 2 * mpmath.sqrt(3)
        for n in all_ns:
            ub = mpmath.sqrt(mpmath.mpf(n) / denom)
            if n in packo_map:
                pf = packo_map[n][0]
                pt = packo_txt_map[n]
                p_mp = mpmath.mpf(pf.numerator) / mpmath.mpf(pf.denominator)
                pt_mp = mpmath.mpf(pt.numerator) / mpmath.mpf(pt.denominator)
                if ub - p_mp <= 0 or ub - pt_mp <= 0:
                    packo_viol += 1
                if ub - p_mp < min_m_p[0]:
                    min_m_p = (ub - p_mp, n)
                r_packo_map[n] = float(p_mp - ub)
            if n in hill_map:
                hf = hill_map[n][0]
                h_mp = mpmath.mpf(hf.numerator) / mpmath.mpf(hf.denominator)
                if ub - h_mp <= 0:
                    hill_viol += 1
                if ub - h_mp < min_m_h[0]:
                    min_m_h = (ub - h_mp, n)
                r_hill_map[n] = float(h_mp - ub)

            if n in packo_map and n in hill_map:
                if hill_map[n][0] > packo_map[n][0]:
                    target_map[n] = hill_map[n][0]
                    r_front_map[n] = r_hill_map[n]
                else:
                    target_map[n] = packo_map[n][0]
                    r_front_map[n] = r_packo_map[n]
            elif n in packo_map:
                target_map[n] = packo_map[n][0]
                r_front_map[n] = r_packo_map[n]
            else:
                target_map[n] = hill_map[n][0]
                r_front_map[n] = r_hill_map[n]

    n_packo = np.array(sorted(r_packo_map.keys()), dtype=np.int64)
    r_packo = np.array([r_packo_map[int(n)] for n in n_packo], dtype=np.float64)
    n_hill = np.array(sorted(r_hill_map.keys()), dtype=np.int64)
    r_hill = np.array([r_hill_map[int(n)] for n in n_hill], dtype=np.float64)
    n_front = np.array(all_ns, dtype=np.int64)
    r_front = np.array([r_front_map[int(n)] for n in n_front], dtype=np.float64)

    # 3. N 帯域別 b 推定値（移動ブロック・ブートストラップ 95% CI 付き）
    band_rows: list[dict[str, Any]] = []
    for idx_b, (label, lo, hi) in enumerate(N_BANDS):
        vp = r_packo[(n_packo >= lo) & (n_packo <= hi)]
        vf = r_front[(n_front >= lo) & (n_front <= hi)]
        vh = r_hill[(n_hill >= lo) & (n_hill <= hi)]
        n_mid = 0.5 * (lo + hi)
        blk_target = max(8, round(2.15 * math.sqrt(n_mid)))
        bp = moving_block_bootstrap_median_ci(vp, block_len=blk_target, seed=ROUND2_SEED + idx_b)
        bf = moving_block_bootstrap_median_ci(
            vf, block_len=blk_target, seed=ROUND2_SEED + 100 + idx_b
        )
        band_rows.append(
            {
                "band": label,
                "n_lo": lo,
                "n_hi": hi,
                "packo_count": bp["count"],
                "packo_median": bp.get("median"),
                "packo_block_len": bp.get("block_len"),
                "packo_boot_ci95_lo": bp.get("ci95_lo"),
                "packo_boot_ci95_hi": bp.get("ci95_hi"),
                "packo_q25": float(np.quantile(vp, 0.25)) if vp.size else None,
                "packo_q75": float(np.quantile(vp, 0.75)) if vp.size else None,
                "hill_count": int(vh.size),
                "hill_median": float(np.median(vh)) if vh.size else None,
                "frontier_count": bf["count"],
                "frontier_median": bf.get("median"),
                "frontier_block_len": bf.get("block_len"),
                "frontier_boot_ci95_lo": bf.get("ci95_lo"),
                "frontier_boot_ci95_hi": bf.get("ci95_hi"),
                "frontier_q25": float(np.quantile(vf, 0.25)) if vf.size else None,
                "frontier_q75": float(np.quantile(vf, 0.75)) if vf.size else None,
            }
        )

    band_csv = OUTPUT_DIR / "stage_c_rn_band_summary.csv"
    with band_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(band_rows[0].keys()))
        w.writeheader()
        w.writerows(band_rows)

    # 4. スペクトル解析（N=50..5000 連続区間）と滑らか＋周期高調波モデル
    m_spec = (n_front >= 50) & (n_front <= 5000)
    u_spec = np.sqrt(n_front[m_spec].astype(np.float64))
    y_spec = r_front[m_spec]
    # 滑らかな 2 次トレンドを除去してペリオドグラム算出
    p_coeff = np.polyfit(u_spec, y_spec, deg=2)
    y_detrend = y_spec - np.polyval(p_coeff, u_spec)
    spec_info = compute_periodogram_with_threshold(u_spec, y_detrend, n_perm=300, seed=ROUND2_SEED)

    # 全域 N=50..5000 の当てはめ（図示用）および N=501..1500 の当てはめ（第 2 ラウンド選定用）
    fit_full = fit_smooth_and_harmonic_model(u_spec, y_spec)
    n_501_1500 = np.arange(501, 1501, dtype=np.int64)
    u_501_1500 = np.sqrt(n_501_1500.astype(np.float64))
    y_501_1500 = np.array([r_front_map[int(n)] for n in n_501_1500], dtype=np.float64)
    fit_501_1500 = fit_smooth_and_harmonic_model(u_501_1500, y_501_1500)
    resid_501_1500 = {
        int(n): float(res)
        for n, res in zip(n_501_1500, fit_501_1500["resid"], strict=True)
    }

    # 5. 第 2 ラウンド比較実験の厳密対象選定（これまでに試した行を全除外）
    r1_screen = json.loads(
        (OUTPUT_DIR / "g5_screen_60s_results.json").read_text(encoding="utf-8")
    )
    r1_screen_ns = {int(r["n"]) for r in r1_screen["rows"]}
    previously_tried = (
        set(G2_ROWS) | set(DEV_ROWS) | set(EVAL_ROWS) | set(EXPECTED_10_ROWS) | r1_screen_ns
    )
    untried_501_1500 = sorted(
        n for n in range(501, 1501) if n not in previously_tried and n in packo_map
    )

    # 狙い撃ち群: 滑らか＋周期成分 (1.075, 0.931 と高調波 k=1,2,3) を引いた残差が下側に大きい上位 45 行
    ranked_untried = sorted(untried_501_1500, key=lambda n: resid_501_1500[n])
    targeted_45 = ranked_untried[:ROUND2_ARM_SIZE]
    targeted_set = set(targeted_45)

    # 無作為群: 同範囲の未試行プールから狙い撃ち群を除いた残余から固定シードで無作為 45 行（厳密排反）
    random_pool = [n for n in untried_501_1500 if n not in targeted_set]
    random_45 = sorted(random.Random(ROUND2_SEED).sample(random_pool, ROUND2_ARM_SIZE))

    # 交互実行順序（両群の順序をそれぞれ固定シードでシャッフルし T, R, T, R... で完全交互配置）
    t_ord = list(targeted_45)
    r_ord = list(random_45)
    random.Random(ROUND2_SEED + 1).shuffle(t_ord)
    random.Random(ROUND2_SEED + 2).shuffle(r_ord)
    interleaved_schedule: list[dict[str, Any]] = []
    for idx_pair in range(ROUND2_ARM_SIZE):
        for arm_name, n_val in (("targeted", t_ord[idx_pair]), ("random", r_ord[idx_pair])):
            interleaved_schedule.append(
                {
                    "order_idx": len(interleaved_schedule) + 1,
                    "arm": arm_name,
                    "n": n_val,
                    "r_frontier": r_front_map[n_val],
                    "detrended_harmonic_resid": resid_501_1500[n_val],
                    "packo_12d": packo_map[n_val][1],
                    "hill_12d": hill_map[n_val][1] if n_val in hill_map else "",
                    "target_12d": f"{float(target_map[n_val]):.12f}",
                    "hill_lead_over_packo": (
                        max(0.0, float(hill_map[n_val][0] - packo_map[n_val][0]))
                        if n_val in hill_map
                        else 0.0
                    ),
                }
            )

    protocol_payload = {
        "gate": "G5_ROUND2_CONTROLLED_COMPARISON_PROTOCOL",
        "created_utc": datetime.now(UTC).isoformat(),
        "universe_spec": "N in [501, 1500], excluding all previously tried rows (G2, G3 dev/eval, exp3, G5 R1 screen_60s)",
        "previously_tried_in_501_1500_count": len(
            [n for n in range(501, 1501) if n in previously_tried]
        ),
        "untried_universe_count": len(untried_501_1500),
        "decomposition_model": {
            "domain": "N in [501, 1500], u = sqrt(N)",
            "smooth_basis": ["const", "u_norm", "u_norm^2"],
            "harmonic_periods_in_sqrt_n": list(HARMONIC_PERIODS),
            "harmonic_orders": list(HARMONIC_ORDERS),
            "r2_total": fit_501_1500["r2_total"],
            "r2_periodic_given_smooth": fit_501_1500["r2_periodic_given_smooth"],
            "resid_std": fit_501_1500["resid_std"],
            "harmonics_amplitudes": fit_501_1500["harmonics_amplitudes"],
        },
        "arm_size": ROUND2_ARM_SIZE,
        "random_seed": ROUND2_SEED,
        "targeted_45_sorted": sorted(targeted_45),
        "targeted_45_by_resid": targeted_45,
        "random_45_sorted": random_45,
        "random_sampling_note": "Sampled without replacement from untried_501_1500 \\ targeted_45 for strictly disjoint 2x2 Fisher exact test",
        "budget_sec_per_row": 60.0,
        "workers": 7,
        "start_mode": "from_n",
        "hit_definition": "Tier 1 (unshrunk zero-tol on 50d a') + contacts >= 3N (< 3e-12) + 2-impl agree + (S_shrunk - max(Packo, Hill) > 1e-9) + (S_shrunk - official_init_50d > 1e-9)",
        "statistical_test": "Fisher's exact test (two-sided primary, plus one-sided targeted > random reported)",
        "interleaved_schedule": interleaved_schedule,
    }
    proto_path = OUTPUT_DIR / "g5_round2_protocol.json"
    if not args.skip_protocol:
        proto_path.write_text(
            json.dumps(protocol_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    # 6. 相関分析（機械的基準＋平均への回帰＋純相関）
    overlap_ns = sorted(set(packo_map.keys()) & set(hill_map.keys()))
    ov_n = np.array(overlap_ns, dtype=np.int64)
    ov_r_off = np.array([r_packo_map[n] for n in overlap_ns], dtype=np.float64)
    ov_r_hill = np.array([r_hill_map[n] for n in overlap_ns], dtype=np.float64)
    ov_gain = ov_r_hill - ov_r_off

    corr_overall = compute_correlation_with_mechanical_baseline(
        ov_r_off, ov_r_hill, n_perm=PERM_B, seed=ROUND2_SEED
    )
    corr_strat: list[dict[str, Any]] = []
    for idx_s, (label, lo, hi) in enumerate(
        (
            ("101-500", 101, 500),
            ("501-1000", 501, 1000),
            ("1001-1500", 1001, 1500),
            ("1501-2000", 1501, 2000),
            ("2001-3000", 2001, 3000),
            ("3001-5000", 3001, 5000),
            ("5001-10000", 5001, 10000),
        )
    ):
        m = (ov_n >= lo) & (ov_n <= hi)
        if int(np.sum(m)) >= 10:
            sub = compute_correlation_with_mechanical_baseline(
                ov_r_off[m], ov_r_hill[m], n_perm=500, seed=ROUND2_SEED + 200 + idx_s
            )
            corr_strat.append({"band": label, **sub})

    # 7. 図 3 枚の再生成（項目 4 の全修正を反映）
    c_blue = "#0072B2"
    c_orange = "#D55E00"
    c_green = "#009E73"
    c_purple = "#CC79A7"
    c_gray = "#555555"
    fig_hashes: dict[str, str] = {}

    # ---- 図 1: R(N) 全域 + 分布 + 移動ブロック・ブートストラップ 95% CI ----
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9), dpi=180)
    ax = axes[0]
    ax.scatter(
        n_packo, r_packo, s=4, alpha=0.42, color=c_blue, label=f"Packomania 公式 (n={len(n_packo)})"
    )
    ax.scatter(
        n_hill, r_hill, s=4, alpha=0.45, color=c_orange, label=f"Hillenbrand 12/1 (n={len(n_hill)})"
    )
    ax.axhline(
        0.0,
        color="black",
        linestyle="--",
        linewidth=1.0,
        label="上界 R(N)=0（Agarwal 補題から導出）",
    )
    ax.set_title("R(N) = S(N) − √(N/(2√3)) の推移（全範囲）")
    ax.set_xlabel("円の個数 N")
    ax.set_ylabel("ずれ R(N)（無次元・単位正方形）")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[1]
    bins = np.linspace(float(np.quantile(r_packo, 0.005)), 0.0, 45)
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
    med_p = np.array([b["packo_median"] for b in band_rows], dtype=np.float64)
    lo_p = np.array([b["packo_boot_ci95_lo"] for b in band_rows], dtype=np.float64)
    hi_p = np.array([b["packo_boot_ci95_hi"] for b in band_rows], dtype=np.float64)
    med_f = np.array([b["frontier_median"] for b in band_rows], dtype=np.float64)
    lo_f = np.array([b["frontier_boot_ci95_lo"] for b in band_rows], dtype=np.float64)
    hi_f = np.array([b["frontier_boot_ci95_hi"] for b in band_rows], dtype=np.float64)

    ax.errorbar(
        x_pos - 0.12,
        med_p,
        yerr=[np.maximum(0.0, med_p - lo_p), np.maximum(0.0, hi_p - med_p)],
        fmt="o-",
        color=c_blue,
        capsize=3,
        linewidth=1.2,
        markersize=4,
        label="公式 中央値（ブロック・ブートストラップ 95% CI）",
    )
    ax.errorbar(
        x_pos + 0.12,
        med_f,
        yerr=[np.maximum(0.0, med_f - lo_f), np.maximum(0.0, hi_f - med_f)],
        fmt="s-",
        color=c_green,
        capsize=3,
        linewidth=1.2,
        markersize=4,
        label="統合フロンティア（ブロック・ブートストラップ 95% CI）",
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    ax.set_title(f"N の範囲ごとの定数項 b（移動ブロック・ブートストラップ B={BOOTSTRAP_B}）")
    ax.set_xlabel("N の範囲（ブロック長 L ≈ 2.15√N_mid）")
    ax.set_ylabel("推定値 b = median R(N)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower left")

    fig.suptitle(
        f"Packomania csqv (2026-11-17) vs Hillenbrand (2026-12-01): 残差 R(N) と帯域別 b のブロック・ブートストラップ 95% CI [{font_name}]\n"
        "（※ 上界 √(N/(2√3)) は Agarwal の補題から導出；論文 arXiv:2610.13962 に一般の N の記述はない）",
        fontsize=10.3,
        y=1.02,
    )
    fig.tight_layout()
    p1 = FIG_DIR / "rn_overview_and_distribution.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    fig_hashes[p1.as_posix()] = sha256_file(p1)

    # ---- 図 2: 有意な周期スペクトル＋滑らか・周期当てはめ（平方数縦線は削除） ----
    fig, axes = plt.subplots(4, 1, figsize=(13.5, 13.0), dpi=180)

    ax = axes[0]
    freqs = spec_info["freqs"]
    pgram = spec_info["pgram"]
    ax.plot(freqs, pgram, color=c_blue, linewidth=1.0, label="Lomb-Scargle 正規化パワー（N=50..5000, 2次トレンド除去）")
    ax.axhline(
        spec_info["thresh_999"],
        color=c_orange,
        linestyle="--",
        linewidth=1.0,
        label=f"順列 99.9% 有意水準（{spec_info['thresh_999']:.4f}）",
    )
    # 1.075, 0.931 とその高調波の位置を明示
    for p_base, col, lbl in (
        (1.075, c_green, "P₁=1.075 高調波"),
        (0.931, c_purple, "P₂=0.931 高調波"),
    ):
        for k in (1, 2, 3):
            fk = k / p_base
            ax.axvline(
                fk,
                color=col,
                linestyle=":",
                linewidth=1.1 if k == 1 else 0.85,
                alpha=0.85,
                label=lbl if k == 1 else None,
            )
            if k <= 2:
                ax.text(
                    fk + 0.015,
                    float(np.max(pgram)) * (0.90 if p_base == 1.075 else 0.76),
                    f"P={p_base/k:.3f}",
                    fontsize=7.5,
                    color=col,
                )
    ax.set_title("R_frontier(√N) の周期スペクトル：有意な基本周期 P₁ ≈ 1.075 ((4/3)^(1/4)), P₂ ≈ 0.931 ((3/4)^(1/4)) と高調波")
    ax.set_xlabel("周波数 f = 1 / P（単位 √N あたりのサイクル数；図中数値は対応する周期 P）")
    ax.set_ylabel("正規化スペクトルパワー")
    ax.set_xlim(0.20, 3.60)
    ax.set_ylim(0.0, float(np.max(pgram)) * 1.15)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.92)

    zoom_specs = [
        ("層切替振動（拡大 1: N = 50〜500, √N = 7.1〜22.4）", 50, 500, False),
        ("層切替振動（拡大 2: N = 501〜1500, √N = 22.4〜38.7；第 2 ラウンド狙い撃ち 45 行 vs 無作為 45 行）", 501, 1500, True),
        ("層切替振動（拡大 3: N = 1500〜5000, √N = 38.7〜70.7）", 1500, 5000, False),
    ]
    t45_set = set(targeted_45)
    r45_set = set(random_45)
    u_full_map = {int(n): float(yh) for n, yh in zip(n_front[m_spec], fit_full["y_hat"], strict=True)}
    u_501_map = {int(n): float(yh) for n, yh in zip(n_501_1500, fit_501_1500["y_hat"], strict=True)}

    for ax, (title, lo, hi, is_r2) in zip(axes[1:], zoom_specs, strict=True):
        mp = (n_packo >= lo) & (n_packo <= hi)
        mf = (n_front >= lo) & (n_front <= hi)
        ax.plot(
            np.sqrt(n_packo[mp]),
            r_packo[mp],
            linewidth=0.7,
            alpha=0.45,
            color=c_blue,
            label="Packomania 公式",
        )
        ax.plot(
            np.sqrt(n_front[mf]),
            r_front[mf],
            linewidth=1.05,
            alpha=0.85,
            color=c_green,
            label="統合フロンティア max(P, H)",
        )
        n_sub = n_front[mf]
        model_map = u_501_map if is_r2 else u_full_map
        y_mod = np.array([model_map[int(n)] for n in n_sub], dtype=np.float64)
        ax.plot(
            np.sqrt(n_sub),
            y_mod,
            linewidth=1.1,
            linestyle="--",
            color=c_gray,
            alpha=0.85,
            label="滑らか＋周期モデル (1.075, 0.931 高調波 k=1..3)",
        )
        if is_r2:
            m_t = mf & np.isin(n_front, list(t45_set))
            m_r = mf & np.isin(n_front, list(r45_set))
            ax.scatter(
                np.sqrt(n_front[m_t]),
                r_front[m_t],
                s=22,
                color=c_orange,
                zorder=5,
                label="第 2 ラウンド 狙い撃ち群 (45 行)",
            )
            ax.scatter(
                np.sqrt(n_front[m_r]),
                r_front[m_r],
                s=18,
                marker="x",
                color=c_purple,
                zorder=5,
                label="第 2 ラウンド 無作為群 (45 行)",
            )
        ax.set_title(title)
        ax.set_xlabel("√N")
        ax.set_ylabel("ずれ R(N)")
        ax.grid(alpha=0.22)
        ax.legend(fontsize=7.8, loc="lower right", ncol=2)

    fig.suptitle(
        "R(N) = S(N) − √(N/(2√3)) の有意周期成分（P₁ ≈ 1.075, P₂ ≈ 0.931 と高調波）と残差による第 2 ラウンド対象選定",
        fontsize=11.2,
        y=1.004,
    )
    fig.tight_layout()
    p2 = FIG_DIR / "rn_layer_oscillations.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    fig_hashes[p2.as_posix()] = sha256_file(p2)

    # ---- 図 3: 事後相関＋機械的結合・平均への回帰ベースライン＋純相関 ----
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=180)
    ax = axes[0]
    sc = ax.scatter(ov_r_off, ov_gain, c=ov_n, cmap="viridis", s=6, alpha=0.42)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("円の個数 N")
    ax.set_yscale("symlog", linthresh=1e-5)
    ax.set_title(
        f"【事後探索】公式 R(N) vs Hillenbrand 改善幅 ΔS = R_Hill − R_off (n={corr_overall['n']})\n"
        f"観測 ρ = {corr_overall['spearman_obs']:+.4f} ｜ 機械的基準（独立順列）ρ_mech = {corr_overall['spearman_mechanical_perm_mean']:+.4f}\n"
        f"解析基準 -σ_P/√(σ_P²+σ_H²) = {corr_overall['pearson_mechanical_independent_baseline']:+.4f} ｜ 純相関 ρ(R_off, R_Hill) = {corr_overall['decoupled_spearman_r_off_vs_r_hill']:+.4f}",
        fontsize=9.2,
    )
    ax.set_xlabel("公式 Packomania のずれ R_official(N)")
    ax.set_ylabel("Hillenbrand 改善幅 ΔS = R_Hill − R_official (symlog)")
    ax.grid(alpha=0.25)

    ax = axes[1]
    s_labels = [f"{s['band']} (n={s['n']})" for s in corr_strat]
    y_pos = np.arange(len(s_labels))
    obs_vals = [s["spearman_obs"] for s in corr_strat]
    mech_vals = [s["spearman_mechanical_perm_mean"] for s in corr_strat]
    dec_vals = [s["decoupled_spearman_r_off_vs_r_hill"] for s in corr_strat]
    h = 0.26
    ax.barh(y_pos + h, obs_vals, height=h, color=c_blue, alpha=0.88, label="観測 ρ(R_off, ΔS)")
    ax.barh(y_pos, mech_vals, height=h, color=c_gray, alpha=0.72, label="機械的基準 ρ_mech（独立順列・平均への回帰）")
    ax.barh(y_pos - h, dec_vals, height=h, color=c_orange, alpha=0.85, label="結合なしの純相関 ρ(R_off, R_Hill)")
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(s_labels, fontsize=8.5)
    ax.set_xlabel("Spearman 順位相関係数 ρ")
    ax.set_title("N 帯域別：観測相関 vs 機械的結合・平均への回帰基準 vs 純相関")
    ax.set_xlim(-1.08, 1.08)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(
        fontsize=7.8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=1,
        framealpha=0.95,
    )

    fig.suptitle(
        "事後の探索的分析: 負相関の大部分は ΔS = R_Hill − R_off の数学的結合と平均への回帰（σ_H < σ_P）で説明される",
        fontsize=10.6,
        y=1.01,
    )
    fig.tight_layout()
    p3 = FIG_DIR / "rn_vs_hillenbrand_gain.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    fig_hashes[p3.as_posix()] = sha256_file(p3)

    # 8. 改訂版 stage_c_rn_analysis.json を保存（既存の stage_b 結果も保持）
    prev_analysis = json.loads(
        (OUTPUT_DIR / "stage_c_rn_analysis.json").read_text(encoding="utf-8")
    )
    refined_payload = {
        "gate": "STAGE_C_RN_AND_UPPER_BOUND_ANALYSIS_REFINED",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "theory_curve": "S(N) ≈ sqrt(N / (2 * sqrt(3))) + b",
        "upper_bound_provenance": "Agarwal の補題から導出（論文 arXiv:2610.13962 に一般の N の記述はない；古典文献での既知性は要確認）",
        "leading_coeff_sqrt_1_over_2sqrt3": float(1.0 / math.sqrt(2.0 * math.sqrt(3.0))),
        "upper_bound_check_60d": {
            "packomania_total_rows": len(packo_map),
            "packomania_violations_count": packo_viol,
            "packomania_min_margin": float(min_m_p[0]),
            "packomania_closest_n": int(min_m_p[1]),
            "hillenbrand_total_rows": len(hill_map),
            "hillenbrand_violations_count": hill_viol,
            "hillenbrand_min_margin": float(min_m_h[0]),
            "hillenbrand_closest_n": int(min_m_h[1]),
        },
        "band_summary_with_block_bootstrap_95ci": band_rows,
        "periodogram_sqrt_n_50_5000": {
            "thresh_99": spec_info["thresh_99"],
            "thresh_999": spec_info["thresh_999"],
            "top_peaks": spec_info["top_peaks"],
            "theoretical_hex_periods": {
                "P1_4_over_3_pow_1_4": (4.0 / 3.0) ** 0.25,
                "P2_3_over_4_pow_1_4": (3.0 / 4.0) ** 0.25,
            },
        },
        "harmonic_decomposition_501_1500": protocol_payload["decomposition_model"],
        "posthoc_correlation_with_mechanical_baseline": {
            "analysis_type": "事後の探索的分析（機械的結合・平均への回帰の基準を併記）",
            "note": "ΔS = R_Hill - R_official は両軸に R_official を共有するため、独立帰無でも σ_H < σ_P により強い負相関（平均への回帰）が機械的に生じる。",
            "overall_overlap": corr_overall,
            "stratified_by_band": corr_strat,
        },
        "stage_b_summary": prev_analysis.get("stage_b_summary"),
        "figures_sha256": fig_hashes,
        "font_used": font_name,
    }
    analysis_path = OUTPUT_DIR / "stage_c_rn_analysis.json"
    analysis_path.write_text(
        json.dumps(refined_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("=== PERIODOGRAM TOP 8 PEAKS (in sqrt(N)) ===")
    for pk in spec_info["top_peaks"][:8]:
        print(
            f"  P={pk['period_in_sqrt_n']:.4f} (f={pk['freq_per_sqrt_n']:.4f}) "
            f"power={pk['normalized_power']:.4f} >99.9%={pk['exceeds_perm_999']}"
        )
    print("\n=== HARMONIC MODEL R^2 (N=501..1500) ===")
    print(
        f"  R2_total={fit_501_1500['r2_total']:.4f}, "
        f"R2_periodic_given_smooth={fit_501_1500['r2_periodic_given_smooth']:.4f}, "
        f"resid_std={fit_501_1500['resid_std']:.6f}"
    )
    print(f"\n=== CORRELATION vs MECHANICAL BASELINE (OVERALL n={corr_overall['n']}) ===")
    print(
        f"  obs_spearman={corr_overall['spearman_obs']:+.4f}, "
        f"mech_perm_spearman={corr_overall['spearman_mechanical_perm_mean']:+.4f} "
        f"[{corr_overall['spearman_mechanical_perm_ci95_lo']:+.4f}, {corr_overall['spearman_mechanical_perm_ci95_hi']:+.4f}], "
        f"obs_minus_mech={corr_overall['spearman_obs_minus_mech']:+.4f}"
    )
    print(
        f"  analytic_mech_pearson={corr_overall['pearson_mechanical_independent_baseline']:+.4f}, "
        f"decoupled_spearman(R_off,R_Hill)={corr_overall['decoupled_spearman_r_off_vs_r_hill']:+.4f}"
    )
    print("\n=== ROUND 2 PROTOCOL READY ===")
    print(
        f"  untried={len(untried_501_1500)}, targeted_45_first5={targeted_45[:5]}, "
        f"random_45_first5={random_45[:5]}"
    )
    print(f"  protocol_sha256 = {sha256_file(proto_path)}")
    for k, v in fig_hashes.items():
        print(f"  {v}  {k}")


if __name__ == "__main__":
    main()
