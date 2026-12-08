"""G3 前予算校正スクリプト: dev 1 行（N=1014）で Arm0′ の 60 秒間再スタート回数を実測する。

固定規則:
    - 60 秒での完了再スタート回数が 5 回未満なら G3 の 1 行あたり予算を 120 秒へ引き上げ、
      5 回以上なら 60 秒に固定する。
    - eval 15 行には一切触れない。
"""

from __future__ import annotations

import hashlib
import json
import platform
import tarfile
from datetime import UTC, datetime
from pathlib import Path

import mpmath
import numpy as np
import polars as pl
import scipy

from src.arm0_prime_solver import run_arm0_prime_for_row
from src.kkt_diagnostics import assert_dev_only, diagnose_kkt_packing
from src.verifier_fractions import parse_packomania_txt

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("outputs")
LOG_DIR = Path("logs")

# dev 8 行 [741, 743, 785, 823, 881, 960, 967, 1014] のうち最大 N=1014 を保守的校正対象とする
DEV_CALIB_N = 1014
BASE_SEED = 20261205
TIME_BUDGET_SEC = 60.0


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 ハッシュを返す。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    """dev 1 行 (N=1014) で Arm0′ の 60 秒実測を実行し、予算判定・KKT 診断結果を保存・ログ記録する。"""
    assert_dev_only(DEV_CALIB_N)
    audit_df = pl.read_csv(
        OUTPUT_DIR / "audit_csqv_table.csv",
        schema_overrides={"sum_radii_html_str": pl.String, "sum_radii_txt_str": pl.String},
    )
    sum_by_n = dict(
        zip(audit_df["n"].to_list(), audit_df["sum_radii_html_str"].to_list(), strict=True)
    )

    parent_n = DEV_CALIB_N - 1
    with tarfile.open(RAW_DIR / "csqv_coords.tar.gz", "r:gz") as tf:
        fh = tf.extractfile(tf.getmember(f"csqv{parent_n}.txt"))
        if fh is None:
            raise RuntimeError(f"csqv{parent_n}.txt が読み込めません。")
        parent_circles = parse_packomania_txt(fh.read().decode("ascii"))

    seed = BASE_SEED + DEV_CALIB_N
    res = run_arm0_prime_for_row(
        n=DEV_CALIB_N,
        parent_circles_str=parent_circles,
        record_sum_n_str=sum_by_n[DEV_CALIB_N],
        parent_sum_str=sum_by_n[parent_n],
        seed=seed,
        time_budget_sec=TIME_BUDGET_SEC,
    )

    selected_budget_sec = 120.0 if res.restarts_completed < 5 else 60.0
    restart_secs = [float(r["elapsed_restart_sec"]) for r in res.restart_logs]
    best_delta_s = float(res.best_gain_over_static_arm0)
    r_gap_f = float(res.static_arm0_r_gap)
    best_delta_s_over_r_gap = best_delta_s / r_gap_f if r_gap_f > 0.0 else 0.0
    best_kkt = diagnose_kkt_packing(res.best_high_prec_50d, n=DEV_CALIB_N)

    summary = {
        "gate": "PRE_G3_ARM0_PRIME_DEV1_TIMING_V2",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "dev_row_n": DEV_CALIB_N,
        "parent_n": parent_n,
        "seed": seed,
        "tested_budget_sec": TIME_BUDGET_SEC,
        "elapsed_sec": res.elapsed_sec,
        "restarts_completed": res.restarts_completed,
        "verified_tier1_aprime_hits": res.verified_tier1_hits,
        "rule_threshold_restarts": 5,
        "selected_g3_budget_sec": selected_budget_sec,
        "restart_sec_min": min(restart_secs) if restart_secs else None,
        "restart_sec_median": float(np.median(restart_secs)) if restart_secs else None,
        "restart_sec_max": max(restart_secs) if restart_secs else None,
        "static_arm0_r_gap": res.static_arm0_r_gap,
        "static_arm0_sum_shrunk": res.static_arm0_sum_shrunk,
        "best_sum_shrunk_40d": res.best_sum_shrunk_40d,
        "best_gain_over_static_arm0": res.best_gain_over_static_arm0,
        "best_delta_s_over_r_gap": round(best_delta_s_over_r_gap, 8),
        "best_contacts_a_prime": res.best_contacts_50d,
        "best_tier1_a_prime_pass": res.best_tier1_pass,
        "best_tier2_12d_pass": res.best_tier2_12d_pass,
        "best_impl_agree_a_prime": res.best_impl_agree_50d,
        "best_impl_agree_12d": res.best_impl_agree_12d,
        "best_source": res.best_source,
        "best_kkt": {
            "n_vars": best_kkt.n_vars,
            "n_active_contacts": best_kkt.n_active_contacts,
            "contacts_match_tight_tol": best_kkt.contacts_match_tight_tol,
            "unconstrained_residual_l2": best_kkt.unconstrained_residual_l2,
            "unconstrained_min_lambda": best_kkt.unconstrained_min_lambda,
            "unconstrained_neg_count": best_kkt.unconstrained_neg_count,
            "nnls_method": best_kkt.nnls_method,
            "nnls_residual_l2": best_kkt.nnls_residual_l2,
            "nnls_residual_linf": best_kkt.nnls_residual_linf,
            "nnls_min_lambda": best_kkt.nnls_min_lambda,
            "nnls_zero_count": best_kkt.nnls_zero_count,
            "nnls_dual_max_atd": best_kkt.nnls_dual_max_atd,
            "nnls_comp_slack": best_kkt.nnls_comp_slack,
        },
        "arm0_prime_solver_sha256": sha256_file(Path("src/arm0_prime_solver.py")),
        "restart_logs": res.restart_logs,
    }

    out_path = OUTPUT_DIR / "pre_g3_arm0_prime_dev1_timing_v2.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    log_entry = {
        "timestamp_utc": summary["timestamp_utc"],
        "gate": "PRE_G3_ARM0_PRIME_DEV1_TIMING_V2",
        "command": "uv run python -m src.measure_arm0_prime_dev1",
        "seed": seed,
        "dev_row_n": DEV_CALIB_N,
        "tested_budget_sec": TIME_BUDGET_SEC,
        "elapsed_sec": res.elapsed_sec,
        "restarts_completed": res.restarts_completed,
        "selected_g3_budget_sec": selected_budget_sec,
        "best_delta_s_over_r_gap": summary["best_delta_s_over_r_gap"],
        "best_contacts_a_prime": res.best_contacts_50d,
        "best_kkt_nnls_residual_l2": best_kkt.nnls_residual_l2,
        "arm0_prime_solver_sha256": summary["arm0_prime_solver_sha256"],
        "python_version": platform.python_version(),
        "libraries": {
            "polars": pl.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "mpmath": mpmath.__version__,
        },
        "inputs": ["data/raw/csqv_coords.tar.gz", "outputs/audit_csqv_table.csv"],
        "outputs": [out_path.as_posix()],
        "output_sha256": sha256_file(out_path),
    }
    with (LOG_DIR / "experiment_runs.jsonl").open("a", encoding="utf-8") as lf:
        lf.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
