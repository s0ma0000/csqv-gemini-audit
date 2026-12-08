"""事後探索的分析 (2): eval 15 行に対する多シード頑健性確認（seed+1, seed+2）。

注記:
    本スクリプトは事後の探索的分析であり、事前登録の主判定（eval 15 行・seed+0: 12/15, p=0.017578）は
    一切変更しない。探索用ハッシュ連鎖台帳は主評価台帳と分離する。
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import tarfile
import time
from datetime import UTC, datetime
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

import mpmath
import numpy as np
import polars as pl
import scipy

from src.arm0_prime_solver import run_arm0_prime_for_row
from src.arm0_solver import _reports_agree
from src.arm1_frozen import FROZEN_ARM1_VARIANT_ID, run_frozen_arm1_for_row
from src.claim_ledger import verify_chain_integrity
from src.exploratory_eval_ablation import (
    EVAL_ROWS_ORDERED,
    verify_frozen_code_hashes,
    write_circles_txt_no_overwrite,
)
from src.verifier_fractions import parse_packomania_txt, verify_circles_fractions
from src.verifier_mpmath import verify_circles_mpmath

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("outputs")
INTERIM_DIR = Path("data/interim/eval_exploratory_seeds")
LOG_DIR = Path("logs")
EXP_LEDGER_PATH = LOG_DIR / "arm1_claims_chain_exploratory.jsonl"

BASE_SEED = 20261205
TIME_BUDGET_SEC = 60.0
TAU_DEC = Decimal("0.05")
EXPLORATORY_NOTICE = (
    "事後の探索的分析（eval 15 行の別シード 2 本 seed+1, seed+2 頑健性確認）であり、"
    "事前登録の主判定（seed+0: 12/15, p=0.017578）は変更しない。"
)


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 ハッシュを返す。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    """両アームを eval 15 行で seed+1, seed+2 各 60 秒実行し、シード別勝数と行別差分布を保存する。"""
    verify_frozen_code_hashes()
    out_json = OUTPUT_DIR / "exp2_eval_multiseed_results.json"
    out_csv = OUTPUT_DIR / "exp2_eval_multiseed_results.csv"
    if out_json.exists():
        raise FileExistsError(f"既存ファイルの上書き禁止: {out_json.as_posix()}")

    primary = json.loads((OUTPUT_DIR / "g3_eval_15rows_results.json").read_text(encoding="utf-8"))
    prim_by_n = {int(r["n"]): r for r in primary["rows"]}

    audit_df = pl.read_csv(
        OUTPUT_DIR / "audit_csqv_table.csv",
        schema_overrides={"sum_radii_html_str": pl.String, "sum_radii_txt_str": pl.String},
    )
    sum_by_n = dict(
        zip(audit_df["n"].to_list(), audit_df["sum_radii_html_str"].to_list(), strict=True)
    )

    parents_by_n: dict[int, list[tuple[str, str, str]]] = {}
    with tarfile.open(RAW_DIR / "csqv_coords.tar.gz", "r:gz") as tf:
        for n in EVAL_ROWS_ORDERED:
            fh = tf.extractfile(tf.getmember(f"csqv{n - 1}.txt"))
            if fh is None:
                raise RuntimeError(f"csqv{n - 1}.txt が読み込めません。")
            parents_by_n[n] = parse_packomania_txt(fh.read().decode("ascii"))

    t_all = time.perf_counter()
    per_seed_records: dict[int, list[dict[str, Any]]] = {}
    per_seed_summaries: list[dict[str, Any]] = [
        {
            "seed_offset": 0,
            "role": "primary_preregistered_reference",
            "wins_tau_ge_005": int(primary["wins_tau_ge_005"]),
            "wins_gt_0": int(primary["wins_gt_0"]),
            "exact_p_value": float(primary["sign_test_exact_p_value"]),
            "mean_delta_s_over_r_gap": float(primary["delta_s_over_r_gap_mean"]),
            "median_delta_s_over_r_gap": float(primary["delta_s_over_r_gap_median"]),
        }
    ]

    for seed_offset in (1, 2):
        rows_s: list[dict[str, Any]] = []
        wins_tau = 0
        wins_gt0 = 0
        ratios_s: list[float] = []

        for row_pos, n in enumerate(EVAL_ROWS_ORDERED, start=1):
            seed = BASE_SEED + n + seed_offset
            parent_c = parents_by_n[n]
            rec_n = sum_by_n[n]
            rec_p = sum_by_n[n - 1]
            # seed+1 は奇数行 Arm0′先、seed+2 は奇数行 Arm1 先でさらに順序対称化
            arm0_first = (row_pos % 2 == 1) if seed_offset == 1 else (row_pos % 2 == 0)
            order_label = "Arm0'->Arm1" if arm0_first else "Arm1->Arm0'"

            if arm0_first:
                res_a0 = run_arm0_prime_for_row(
                    n=n,
                    parent_circles_str=parent_c,
                    record_sum_n_str=rec_n,
                    parent_sum_str=rec_p,
                    seed=seed,
                    time_budget_sec=TIME_BUDGET_SEC,
                )
                res_a1 = run_frozen_arm1_for_row(
                    n=n,
                    parent_circles_str=parent_c,
                    record_sum_n_str=rec_n,
                    parent_sum_str=rec_p,
                    seed=seed,
                    time_budget_sec=TIME_BUDGET_SEC,
                    ledger_path=EXP_LEDGER_PATH,
                    split_name=f"eval_exploratory_seed_plus_{seed_offset}",
                    arm0_prime_ref_sum_shrunk=res_a0.best_sum_shrunk_40d,
                    dev_only_guard=False,
                )
            else:
                res_a1 = run_frozen_arm1_for_row(
                    n=n,
                    parent_circles_str=parent_c,
                    record_sum_n_str=rec_n,
                    parent_sum_str=rec_p,
                    seed=seed,
                    time_budget_sec=TIME_BUDGET_SEC,
                    ledger_path=EXP_LEDGER_PATH,
                    split_name=f"eval_exploratory_seed_plus_{seed_offset}",
                    arm0_prime_ref_sum_shrunk=None,
                    dev_only_guard=False,
                )
                res_a0 = run_arm0_prime_for_row(
                    n=n,
                    parent_circles_str=parent_c,
                    record_sum_n_str=rec_n,
                    parent_sum_str=rec_p,
                    seed=seed,
                    time_budget_sec=TIME_BUDGET_SEC,
                )

            if not (
                res_a0.best_impl_agree_50d
                and res_a0.best_impl_agree_12d
                and res_a1.best_impl_agree_a_prime
                and res_a1.best_impl_agree_12d
            ):
                raise RuntimeError(f"seed+{seed_offset} N={n}: 2 実装不一致（即停止）")

            ap_a0 = INTERIM_DIR / f"seed_plus_{seed_offset}" / "arm0_prime" / f"csqv{n}_arm0_prime_a_prime_50d.txt"
            ap_a1 = INTERIM_DIR / f"seed_plus_{seed_offset}" / "arm1_frozen" / f"csqv{n}_arm1_v6_a_prime_50d.txt"
            write_circles_txt_no_overwrite(
                ap_a0, res_a0.best_shrunk_a_prime_50d, f"Exploratory seed+{seed_offset} Arm0' (a') N={n}"
            )
            write_circles_txt_no_overwrite(
                ap_a1,
                res_a1.best_shrunk_a_prime_50d,
                f"Exploratory seed+{seed_offset} Arm1 ({FROZEN_ARM1_VARIANT_ID}) (a') N={n}",
            )

            r0_f = verify_circles_fractions(parse_packomania_txt(ap_a0.read_text(encoding="ascii")), brute_force=False)
            r0_m = verify_circles_mpmath(parse_packomania_txt(ap_a0.read_text(encoding="ascii")), brute_force=False)
            r1_f = verify_circles_fractions(parse_packomania_txt(ap_a1.read_text(encoding="ascii")), brute_force=False)
            r1_m = verify_circles_mpmath(parse_packomania_txt(ap_a1.read_text(encoding="ascii")), brute_force=False)
            if not (_reports_agree(r0_f, r0_m) and _reports_agree(r1_f, r1_m)):
                raise RuntimeError(f"seed+{seed_offset} N={n}: ディスク再読込 2 実装不一致（即停止）")
            if not (
                r0_f.pass_unshrunk_zero_tol
                and r0_f.meets_3n_contacts
                and r1_f.pass_unshrunk_zero_tol
                and r1_f.meets_3n_contacts
            ):
                raise RuntimeError(f"seed+{seed_offset} N={n}: ディスク再読込 (a′) 不合格")

            with localcontext() as ctx:
                ctx.prec = 80
                s_static = Decimal(res_a0.static_arm0_sum_shrunk)
                s_a0 = Decimal(r0_f.sum_radii_unshrunk_40d)
                s_a1 = Decimal(r1_f.sum_radii_unshrunk_40d)
                r_gap = Decimal(res_a0.static_arm0_r_gap)
                delta = s_a1 - s_a0
                ratio = delta / r_gap
                a0_vs_st = float((s_a0 - s_static) / r_gap)
                a1_vs_st = float((s_a1 - s_static) / r_gap)
                beats_tau = ratio >= TAU_DEC

            if beats_tau:
                wins_tau += 1
            if delta > 0:
                wins_gt0 += 1
            ratio_f = float(ratio)
            ratios_s.append(ratio_f)

            rows_s.append(
                {
                    "seed_offset": seed_offset,
                    "row_pos": row_pos,
                    "n": n,
                    "seed": seed,
                    "execution_order": order_label,
                    "arm0_prime_vs_static": round(a0_vs_st, 8),
                    "arm1_vs_static": round(a1_vs_st, 8),
                    "delta_s_over_r_gap": round(ratio_f, 8),
                    "meets_tau_005": bool(beats_tau),
                    "arm0_prime_sum_shrunk_40d": r0_f.sum_radii_unshrunk_40d,
                    "arm1_sum_shrunk_40d": r1_f.sum_radii_unshrunk_40d,
                    "arm0_prime_a_prime_sha256": sha256_file(ap_a0),
                    "arm1_a_prime_sha256": sha256_file(ap_a1),
                }
            )
            print(
                f"[seed+{seed_offset} {row_pos:2d}/15] N={n:4d} ({order_label:11s}) | "
                f"A0={a0_vs_st:+.4f} A1={a1_vs_st:+.4f} | dS/rg={ratio_f:+.4f} (tau={beats_tau!s:5s})",
                flush=True,
            )

        exact_p = sum(math.comb(15, k) for k in range(wins_tau, 16)) / (2**15)
        per_seed_records[seed_offset] = rows_s
        per_seed_summaries.append(
            {
                "seed_offset": seed_offset,
                "role": "post_hoc_exploratory_does_not_alter_primary",
                "wins_tau_ge_005": wins_tau,
                "wins_gt_0": wins_gt0,
                "exact_p_value": exact_p,
                "mean_delta_s_over_r_gap": round(float(np.mean(ratios_s)), 8),
                "median_delta_s_over_r_gap": round(float(np.median(ratios_s)), 8),
            }
        )
        print(
            f"=== DONE seed+{seed_offset}: wins(tau)={wins_tau}/15 (p={exact_p:.6f}), "
            f"mean={float(np.mean(ratios_s)):+.4f}, med={float(np.median(ratios_s)):+.4f} ===",
            flush=True,
        )

    verify_frozen_code_hashes()
    ok_chain, n_chain, msg_chain = verify_chain_integrity(EXP_LEDGER_PATH)
    if not ok_chain:
        raise RuntimeError(f"探索用台帳整合性エラー: {msg_chain}")

    # 行ごとの 3 シード差分布テーブル
    s1_by_n = {int(r["n"]): r for r in per_seed_records[1]}
    s2_by_n = {int(r["n"]): r for r in per_seed_records[2]}
    per_row_dist: list[dict[str, Any]] = []
    for n in EVAL_ROWS_ORDERED:
        d0 = float(prim_by_n[n]["delta_s_over_r_gap"])
        d1 = float(s1_by_n[n]["delta_s_over_r_gap"])
        d2 = float(s2_by_n[n]["delta_s_over_r_gap"])
        vals = [d0, d1, d2]
        w_cnt = sum(1 for v in vals if v >= 0.05)
        per_row_dist.append(
            {
                "analysis_type": "post_hoc_exploratory_does_not_alter_primary_judgment",
                "n": n,
                "seed0_primary_dS_rg": round(d0, 8),
                "seed1_dS_rg": round(d1, 8),
                "seed2_dS_rg": round(d2, 8),
                "wins_tau_out_of_3": w_cnt,
                "min_dS_rg": round(min(vals), 8),
                "median_dS_rg": round(float(np.median(vals)), 8),
                "max_dS_rg": round(max(vals), 8),
                "mean_dS_rg": round(float(np.mean(vals)), 8),
                "range_dS_rg": round(max(vals) - min(vals), 8),
            }
        )

    payload = {
        "exploratory_notice": EXPLORATORY_NOTICE,
        "gate": "EXP2_EVAL_MULTISEED_ROBUSTNESS",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "verification_status": "自己検証のみ（独立 2 実装一致；最終責任者の独立検証待ち）",
        "elapsed_total_sec": round(time.perf_counter() - t_all, 4),
        "exploratory_ledger_ok": ok_chain,
        "exploratory_ledger_entries": n_chain,
        "per_seed_summaries": per_seed_summaries,
        "per_row_3seed_distribution": per_row_dist,
        "seed_plus_1_rows": per_seed_records[1],
        "seed_plus_2_rows": per_seed_records[2],
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pl.DataFrame(per_row_dist).write_csv(out_csv)

    log_entry = {
        "timestamp_utc": payload["timestamp_utc"],
        "gate": payload["gate"],
        "command": "uv run python -m src.exploratory_eval_multiseed",
        "elapsed_sec": payload["elapsed_total_sec"],
        "per_seed_wins_tau": {str(s["seed_offset"]): s["wins_tau_ge_005"] for s in per_seed_summaries},
        "exploratory_ledger_entries": n_chain,
        "python_version": platform.python_version(),
        "libraries": {
            "polars": pl.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "mpmath": mpmath.__version__,
        },
        "inputs": ["outputs/g3_eval_15rows_results.json", "data/raw/csqv_coords.tar.gz"],
        "outputs": [out_json.as_posix(), out_csv.as_posix(), EXP_LEDGER_PATH.as_posix()],
        "output_sha256": sha256_file(out_json),
    }
    with (LOG_DIR / "experiment_runs.jsonl").open("a", encoding="utf-8") as lf:
        lf.write(json.dumps(log_entry, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
