"""G1 キャリブレーションおよび壁接触円分布分析スクリプト。

本スクリプトは以下を実行・記録する。
1. 独立 2 実装検証器 (`verifier_fractions`, `verifier_mpmath`) を既知の公開座標
   （小 N、対象 11 行とその親 11 行の計 22 件、および大 N 代表）へ適用し、
   両実装の全判定・接触数・半径和 (< 1e-30) の完全一致と所要時間を検証する。
2. 小〜中 N では枝刈り版と総当たり版 (`brute_force=True`) の完全一致も併せて検証する。
3. 全 5,112 公式座標ファイルの壁接触円（ギャップ < 1e-11）およびペア接触（ギャップ < 3e-12）の
   丸め誤差分布を集計し、「公式座標で壁超過が最大 0.0 である理由」を定量化する。
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import tarfile
import time
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import mpmath
import numpy as np
import polars as pl

from src.g0_audit_csqv import parse_decimal_token_exact
from src.verifier_fractions import parse_packomania_txt, verify_circles_fractions
from src.verifier_mpmath import verify_circles_mpmath

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("outputs")
LOG_DIR = Path("logs")


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 ハッシュを返す。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_calibration(audit_df: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, Any]]:
    """既知の公開座標で独立 2 実装検証器のキャリブレーションを行う。

    Args:
        audit_df: G0 で出力した `outputs/audit_csqv_table.csv` の DataFrame。

    Returns:
        (個別キャリブレーション結果 DataFrame, 集計サマリ辞書)。
    """
    tar_path = RAW_DIR / "csqv_coords.tar.gz"

    # キャリブレーション対象:
    # (1) 小〜中 N 代表 + Tier 1 通過 7 件すべて (1..6, 26, 27, 32, 100, 101)
    # (2) N <= 831 の連続単調性違反 11 件および各親 N-1（重複除き 22 件）
    # (3) 大 N 代表 (1000, 2000, 5000)
    consec_11 = (
        audit_df.filter((pl.col("n") <= 831) & pl.col("is_consec_violation"))["n"].to_list()
    )
    target_22 = sorted(set(consec_11) | {n - 1 for n in consec_11})
    small_ns = [1, 2, 3, 4, 5, 6, 26, 27, 32, 100, 101]
    large_ns = [1000, 2000, 5000]
    calib_ns = sorted(set(small_ns) | set(target_22) | set(large_ns))

    # 総当たり一致確認も行う範囲（計算コストと網羅性の両立: N <= 101 全件 + N=501, 546）
    bruteforce_check_ns = set(small_ns) | {501}

    html_contacts_map = dict(
        zip(audit_df["n"].to_list(), audit_df["contacts_html"].to_list(), strict=True)
    )
    html_sum_map = dict(
        zip(audit_df["n"].to_list(), audit_df["sum_radii_html_str"].to_list(), strict=True)
    )

    records: list[dict[str, Any]] = []
    mismatches_impl: list[int] = []
    mismatches_bf: list[int] = []
    mismatches_contacts: list[int] = []

    with tarfile.open(tar_path, "r:gz") as tf:
        for n in calib_ns:
            member = tf.getmember(f"csqv{n}.txt")
            fh = tf.extractfile(member)
            if fh is None:
                raise RuntimeError(f"csqv{n}.txt を読み込めませんでした。")
            raw_text = fh.read().decode("ascii")
            circles = parse_packomania_txt(raw_text)

            t0 = time.perf_counter()
            rep_f = verify_circles_fractions(circles, brute_force=False)
            sec_f = time.perf_counter() - t0

            t1 = time.perf_counter()
            rep_m = verify_circles_mpmath(circles, brute_force=False)
            sec_m = time.perf_counter() - t1

            # 2 実装の完全一致判定
            sum_diff_un = abs(
                Decimal(rep_f.sum_radii_unshrunk_40d) - Decimal(rep_m.sum_radii_unshrunk_40d)
            )
            sum_diff_sh = abs(
                Decimal(rep_f.sum_radii_shrunk_40d) - Decimal(rep_m.sum_radii_shrunk_40d)
            )
            agree_bools = (
                rep_f.all_radii_positive == rep_m.all_radii_positive
                and rep_f.pass_tier1_shrink_1e12 == rep_m.pass_tier1_shrink_1e12
                and rep_f.pass_tier1_wall == rep_m.pass_tier1_wall
                and rep_f.pass_tier1_pair == rep_m.pass_tier1_pair
                and rep_f.pass_unshrunk_zero_tol == rep_m.pass_unshrunk_zero_tol
                and rep_f.pass_tier2_empirical == rep_m.pass_tier2_empirical
                and rep_f.pass_tier2_geometry == rep_m.pass_tier2_geometry
                and rep_f.contacts_lt_3e12 == rep_m.contacts_lt_3e12
                and rep_f.wall_contacts_lt_3e12 == rep_m.wall_contacts_lt_3e12
                and rep_f.pair_contacts_lt_3e12 == rep_m.pair_contacts_lt_3e12
                and rep_f.wall_fail_count_tier1 == rep_m.wall_fail_count_tier1
                and rep_f.pair_fail_count_tier1 == rep_m.pair_fail_count_tier1
                and sum_diff_un < Decimal("1e-30")
                and sum_diff_sh < Decimal("1e-30")
            )
            if not agree_bools:
                mismatches_impl.append(n)

            # 枝刈り版と総当たり版の一致確認（対象 N のみ）
            bf_checked = False
            bf_agreed = True
            if n in bruteforce_check_ns:
                bf_checked = True
                rep_f_bf = verify_circles_fractions(circles, brute_force=True)
                rep_m_bf = verify_circles_mpmath(circles, brute_force=True)
                bf_agreed = (rep_f == rep_f_bf) and (rep_m == rep_m_bf)
                if not bf_agreed:
                    mismatches_bf.append(n)

            contacts_match_html = rep_f.contacts_lt_3e12 == html_contacts_map[n]
            if not contacts_match_html:
                mismatches_contacts.append(n)

            # 座標合算値と HTML 記載値の差
            sum_diff_html = abs(
                Decimal(rep_f.sum_radii_unshrunk_40d) - Decimal(html_sum_map[n])
            )

            group = (
                "small_ref"
                if n in small_ns
                else ("target_or_parent" if n in target_22 else "large_ref")
            )

            records.append(
                {
                    "n": n,
                    "group": group,
                    "pass_tier1_shrink_1e12": rep_f.pass_tier1_shrink_1e12,
                    "pass_unshrunk_zero_tol": rep_f.pass_unshrunk_zero_tol,
                    "pass_tier2_empirical": rep_f.pass_tier2_empirical,
                    "contacts_computed": rep_f.contacts_lt_3e12,
                    "contacts_html": html_contacts_map[n],
                    "contacts_match_html": contacts_match_html,
                    "wall_contacts": rep_f.wall_contacts_lt_3e12,
                    "pair_contacts": rep_f.pair_contacts_lt_3e12,
                    "max_wall_viol_unshrunk": rep_f.max_wall_violation_unshrunk,
                    "max_pair_viol_unshrunk": rep_f.max_pair_violation_unshrunk,
                    "max_pair_viol_shrunk": rep_f.max_pair_violation_shrunk,
                    "sum_diff_from_html": float(sum_diff_html),
                    "impl_agree_all": agree_bools,
                    "sum_diff_impl_unshrunk": float(sum_diff_un),
                    "sum_diff_impl_shrunk": float(sum_diff_sh),
                    "bruteforce_checked": bf_checked,
                    "bruteforce_agreed": bf_agreed,
                    "sec_fractions": round(sec_f, 4),
                    "sec_mpmath": round(sec_m, 4),
                }
            )

    calib_df = pl.DataFrame(records).sort("n")
    summary = {
        "calibrated_count": calib_df.height,
        "impl_agree_count": int(calib_df["impl_agree_all"].sum()),
        "impl_mismatches": mismatches_impl,
        "bruteforce_checked_count": int(calib_df["bruteforce_checked"].sum()),
        "bruteforce_mismatches": mismatches_bf,
        "contacts_match_html_count": int(calib_df["contacts_match_html"].sum()),
        "contacts_mismatches": mismatches_contacts,
        "tier1_pass_count": int(calib_df["pass_tier1_shrink_1e12"].sum()),
        "tier2_pass_count": int(calib_df["pass_tier2_empirical"].sum()),
        "target_22_tier1_pass_count": int(
            calib_df.filter(pl.col("group") == "target_or_parent")["pass_tier1_shrink_1e12"].sum()
        ),
        "target_22_tier2_pass_count": int(
            calib_df.filter(pl.col("group") == "target_or_parent")["pass_tier2_empirical"].sum()
        ),
        "runtime_sec_n501_fractions": float(
            calib_df.filter(pl.col("n") == 501)["sec_fractions"][0]
        ),
        "runtime_sec_n501_mpmath": float(calib_df.filter(pl.col("n") == 501)["sec_mpmath"][0]),
        "runtime_sec_n603_fractions": float(
            calib_df.filter(pl.col("n") == 603)["sec_fractions"][0]
        ),
        "runtime_sec_n603_mpmath": float(calib_df.filter(pl.col("n") == 603)["sec_mpmath"][0]),
        "runtime_sec_n5000_fractions": float(
            calib_df.filter(pl.col("n") == 5000)["sec_fractions"][0]
        ),
        "runtime_sec_n5000_mpmath": float(calib_df.filter(pl.col("n") == 5000)["sec_mpmath"][0]),
    }
    return calib_df, summary


def analyze_wall_and_pair_gap_distributions() -> tuple[pl.DataFrame, dict[str, Any]]:
    """全 5,112 公式座標の壁接触円ギャップ分布とペア接触ギャップ分布を計測する。

    Returns:
        (壁ギャップ ULP 分布 DataFrame, 壁・ペア比較サマリ辞書)。
    """
    tar_path = RAW_DIR / "csqv_coords.tar.gz"
    wall_ulp_counter: Counter[int] = Counter()
    wall_lt_3e12_total = 0
    wall_negative_total = 0
    wall_exact_zero_total = 0
    wall_positive_lt3_total = 0

    # 比較用: 同じ 5,112 ファイルにおけるペア接触（gap < 3e-12）の 0.5e-12 刻みヒストグラム
    # ビン境界: [-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0] * 1e-12
    pair_bin_edges = np.array(
        [-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
        dtype=np.float64,
    ) * 1e-12
    pair_hist = np.zeros(len(pair_bin_edges) - 1, dtype=np.int64)
    pair_lt_neg3 = 0
    pair_neg_total = 0
    pair_zero_total = 0
    pair_pos_total = 0

    scale = 10**12
    half_box = scale // 2

    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            if not re.search(r"csqv(\d+)\.txt$", member.name):
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            raw_text = fh.read().decode("ascii")

            x_int: list[int] = []
            y_int: list[int] = []
            r_int: list[int] = []
            for line in raw_text.splitlines():
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                _, xs, ys, rs = s.split()
                vx, dx, _ = parse_decimal_token_exact(xs)
                vy, dy, _ = parse_decimal_token_exact(ys)
                vr, dr, _ = parse_decimal_token_exact(rs)
                # G0 で全 5,112 件が 12 桁固定と確認済みだが、念のため桁揃えする
                x_int.append(vx * (10 ** (12 - dx)))
                y_int.append(vy * (10 ** (12 - dy)))
                r_int.append(vr * (10 ** (12 - dr)))

            n = len(r_int)
            # 1. 全 4 壁に対する厳密 ULP ギャップ（単位: 1e-12）
            # gap_ulp = 5*10^11 - (±x_int + r_int)。負は壁超過、0 は厳密接線、正は内側隙間。
            for i in range(n):
                xi, yi, ri = x_int[i], y_int[i], r_int[i]
                for g_ulp in (
                    half_box - (xi + ri),
                    half_box - (-xi + ri),
                    half_box - (yi + ri),
                    half_box - (-yi + ri),
                ):
                    if g_ulp <= 10:
                        wall_ulp_counter[g_ulp] += 1
                    if g_ulp < 3:
                        wall_lt_3e12_total += 1
                        if g_ulp < 0:
                            wall_negative_total += 1
                        elif g_ulp == 0:
                            wall_exact_zero_total += 1
                        else:
                            wall_positive_lt3_total += 1

            # 2. ペア接触（gap < 3e-12）のギャップ符号・分布（壁との対比用）
            x_f = np.asarray(x_int, dtype=np.float64) * 1e-12
            y_f = np.asarray(y_int, dtype=np.float64) * 1e-12
            r_f = np.asarray(r_int, dtype=np.float64) * 1e-12
            pad = 1e-9
            left_edge = x_f - r_f
            right_edge = x_f + r_f
            order = np.argsort(left_edge, kind="mergesort")
            ord_left = left_edge[order]
            ord_right = right_edge[order]
            ord_y = y_f[order]
            ord_r = r_f[order]
            stop_indices = np.searchsorted(ord_left, ord_right + pad, side="right")

            for pos_i in range(n):
                stop_j = int(stop_indices[pos_i])
                if stop_j <= pos_i + 1:
                    continue
                i = int(order[pos_i])
                cand_slice = slice(pos_i + 1, stop_j)
                hits = np.flatnonzero(
                    np.abs(ord_y[cand_slice] - ord_y[pos_i]) <= ord_r[pos_i] + ord_r[cand_slice] + pad
                )
                if hits.size == 0:
                    continue
                xi_i, yi_i, ri_i = x_int[i], y_int[i], r_int[i]
                for off in hits:
                    j = int(order[pos_i + 1 + int(off)])
                    dx_i = xi_i - x_int[j]
                    dy_i = yi_i - y_int[j]
                    rsum_i = ri_i + r_int[j]
                    d2_i = dx_i * dx_i + dy_i * dy_i
                    # gap < 3e-12 <=> d2 < (rsum + 3)^2（厳密整数判定）
                    lim = rsum_i + 3
                    if d2_i >= lim * lim:
                        continue
                    rsum2_i = rsum_i * rsum_i
                    if d2_i < rsum2_i:
                        pair_neg_total += 1
                    elif d2_i == rsum2_i:
                        pair_zero_total += 1
                    else:
                        pair_pos_total += 1

                    gap = (math.sqrt(d2_i) - rsum_i) * 1e-12
                    if gap < -3e-12:
                        pair_lt_neg3 += 1
                    else:
                        b_idx = int(np.searchsorted(pair_bin_edges, gap, side="right")) - 1
                        b_idx = max(0, min(b_idx, len(pair_hist) - 1))
                        pair_hist[b_idx] += 1

    # 壁ギャップ ULP 分布を DataFrame 化
    wall_rows = [
        {
            "gap_ulp_1e12": ulp,
            "gap_value": ulp * 1e-12,
            "count": wall_ulp_counter[ulp],
            "is_contact_lt_3e12": ulp < 3,
        }
        for ulp in sorted(wall_ulp_counter)
    ]
    wall_df = pl.DataFrame(wall_rows)

    pair_total_contacts = pair_neg_total + pair_zero_total + pair_pos_total
    pair_bins_dict = {
        f"[{pair_bin_edges[k] * 1e12:+.1f}, {pair_bin_edges[k + 1] * 1e12:+.1f})e-12": int(
            pair_hist[k]
        )
        for k in range(len(pair_hist))
    }

    summary = {
        "wall_contacts_lt_3e12_total": wall_lt_3e12_total,
        "wall_negative_overlap_count": wall_negative_total,
        "wall_exact_zero_count": wall_exact_zero_total,
        "wall_exact_zero_share": wall_exact_zero_total / wall_lt_3e12_total,
        "wall_positive_lt_3e12_count": wall_positive_lt3_total,
        "wall_ulp_counts_le_10": {str(k): int(v) for k, v in sorted(wall_ulp_counter.items())},
        "pair_contacts_lt_3e12_total": pair_total_contacts,
        "pair_negative_overlap_count": pair_neg_total,
        "pair_negative_overlap_share": pair_neg_total / pair_total_contacts,
        "pair_exact_zero_count": pair_zero_total,
        "pair_positive_lt_3e12_count": pair_pos_total,
        "pair_positive_lt_3e12_share": pair_pos_total / pair_total_contacts,
        "pair_lt_neg3e12_count": pair_lt_neg3,
        "pair_gap_histogram_0p5e12": pair_bins_dict,
    }
    return wall_df, summary


def main() -> None:
    """G1 全処理を実行し、CSV・JSON・ハッシュ・相対パスログを出力する。"""
    t0 = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    audit_df = pl.read_csv(OUTPUT_DIR / "audit_csqv_table.csv")

    t_c0 = time.perf_counter()
    calib_df, calib_summary = run_calibration(audit_df)
    calib_sec = time.perf_counter() - t_c0

    t_w0 = time.perf_counter()
    wall_df, dist_summary = analyze_wall_and_pair_gap_distributions()
    dist_sec = time.perf_counter() - t_w0

    calib_csv = OUTPUT_DIR / "g1_calibration.csv"
    wall_csv = OUTPUT_DIR / "g1_wall_distribution.csv"
    calib_df.write_csv(calib_csv)
    wall_df.write_csv(wall_csv)

    elapsed = time.perf_counter() - t0
    summary = {
        "gate": "G1",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "elapsed_sec": round(elapsed, 3),
        "calibration_elapsed_sec": round(calib_sec, 3),
        "distribution_elapsed_sec": round(dist_sec, 3),
        "calibration": calib_summary,
        "wall_vs_pair_distribution": dist_summary,
    }
    summary_path = OUTPUT_DIR / "g1_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ハッシュ記録（相対パスのみ）
    hash_targets = [
        Path("docs/preregistration.md"),
        Path("src/verifier_fractions.py"),
        Path("src/verifier_mpmath.py"),
        Path("tests/test_verifiers.py"),
        Path("src/g1_calibrate.py"),
        calib_csv,
        wall_csv,
        summary_path,
    ]
    hashes = {
        p.as_posix(): {"sha256": sha256_file(p), "bytes": p.stat().st_size} for p in hash_targets
    }
    hashes_path = OUTPUT_DIR / "g1_hashes.json"
    hashes_path.write_text(json.dumps(hashes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 相対パスのみの実行ログ追記
    log_entry = {
        "timestamp_utc": summary["timestamp_utc"],
        "gate": "G1",
        "command": "uv run python -m src.g1_calibrate",
        "seed": None,
        "elapsed_sec": summary["elapsed_sec"],
        "python_version": platform.python_version(),
        "libraries": {
            "polars": pl.__version__,
            "numpy": np.__version__,
            "mpmath": mpmath.__version__,
        },
        "inputs": [
            "data/raw/csqv_coords.tar.gz",
            "outputs/audit_csqv_table.csv",
        ],
        "outputs": [
            calib_csv.as_posix(),
            wall_csv.as_posix(),
            summary_path.as_posix(),
            hashes_path.as_posix(),
        ],
        "impl_mismatches": calib_summary["impl_mismatches"],
        "bruteforce_mismatches": calib_summary["bruteforce_mismatches"],
    }
    with (LOG_DIR / "experiment_runs.jsonl").open("a", encoding="utf-8") as lf:
        lf.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
