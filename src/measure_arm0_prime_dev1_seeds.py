"""修正版 Arm0′ の dev N=1014 における 3 シード（20262219, 20262220, 20262221）ばらつき実測と
v2 最良解の (a′) ファイル出力スクリプト（eval 行アクセス禁止）。
"""

from __future__ import annotations

import hashlib
import json
import platform
import tarfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mpmath
import numpy as np
import polars as pl
import scipy

from src.arm0_prime_solver import run_arm0_prime_for_row
from src.arm0_solver import _reports_agree
from src.kkt_diagnostics import assert_dev_only, diagnose_kkt_packing
from src.verifier_fractions import parse_packomania_txt, verify_circles_fractions
from src.verifier_mpmath import verify_circles_mpmath

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("outputs")
INTERIM_DIR = Path("data/interim/dev_candidates")
LOG_DIR = Path("logs")

DEV_CALIB_N = 1014
SEEDS: tuple[int, ...] = (20262219, 20262220, 20262221)
TIME_BUDGET_SEC = 60.0


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 ハッシュを返す。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_circles_txt_no_overwrite(
    path: Path,
    circles: list[tuple[str, str, str]],
    header_comment: str,
) -> None:
    """既存ファイルを絶対に上書きせずに配置テキストを書き出す。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"既存ファイルの上書き禁止: {path.as_posix()}")
    lines = [f"# {header_comment}\n"]
    for idx, (xs, ys, rs) in enumerate(circles, start=1):
        lines.append(f"{idx:4d}  {xs}  {ys}  {rs}\n")
    path.write_text("".join(lines), encoding="ascii")


def main() -> None:
    """N=1014 に対し 3 シード各 60 秒で Arm0′ を実行し、ばらつきと (a′) 独立検証用ファイルを出力する。"""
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

    solver_sha = sha256_file(Path("src/arm0_prime_solver.py"))
    seed_results: list[dict[str, Any]] = []
    ratios: list[float] = []

    for seed in SEEDS:
        assert_dev_only(DEV_CALIB_N)
        res = run_arm0_prime_for_row(
            n=DEV_CALIB_N,
            parent_circles_str=parent_circles,
            record_sum_n_str=sum_by_n[DEV_CALIB_N],
            parent_sum_str=sum_by_n[parent_n],
            seed=seed,
            time_budget_sec=TIME_BUDGET_SEC,
        )
        if not res.best_impl_agree_50d or not res.best_impl_agree_12d:
            raise RuntimeError(f"2実装不一致を検出 (seed={seed}): 即停止")

        # (a′) を書き出してディスクから再読込し独立 2 実装で再確認
        fname = (
            f"csqv{DEV_CALIB_N}_arm0_prime_v2_a_prime_50d.txt"
            if seed == 20262219
            else f"csqv{DEV_CALIB_N}_arm0_prime_seed{seed}_a_prime_50d.txt"
        )
        out_ap = INTERIM_DIR / fname
        write_circles_txt_no_overwrite(
            out_ap,
            res.best_shrunk_a_prime_50d,
            f"Arm0' v2 (a') truncated shrunk 50-digit artifact for N={DEV_CALIB_N} seed={seed}",
        )
        disk_circles = parse_packomania_txt(out_ap.read_text(encoding="ascii"))
        rep_f = verify_circles_fractions(disk_circles, brute_force=False)
        rep_m = verify_circles_mpmath(disk_circles, brute_force=False)
        if not _reports_agree(rep_f, rep_m):
            raise RuntimeError(f"ディスク再読込後の 2 実装不一致 (seed={seed}): 即停止")
        if not (rep_f.pass_unshrunk_zero_tol and rep_f.meets_3n_contacts):
            raise RuntimeError(f"書き出し (a′) の無縮小ゼロ許容・3N 検査不合格 (seed={seed})")

        delta_s = float(res.best_gain_over_static_arm0)
        r_gap = float(res.static_arm0_r_gap)
        ratio = delta_s / r_gap
        ratios.append(ratio)
        kkt = diagnose_kkt_packing(res.best_high_prec_50d, n=DEV_CALIB_N)

        seed_results.append(
            {
                "seed": seed,
                "elapsed_sec": res.elapsed_sec,
                "restarts_started": res.restarts_completed,
                "restarts_finished": len(res.restart_logs),
                "verified_tier1_aprime_hits": res.verified_tier1_hits,
                "static_arm0_r_gap": res.static_arm0_r_gap,
                "static_arm0_sum_shrunk": res.static_arm0_sum_shrunk,
                "best_sum_shrunk_40d": res.best_sum_shrunk_40d,
                "best_gain_over_static_arm0": res.best_gain_over_static_arm0,
                "best_delta_s_over_r_gap": round(ratio, 8),
                "best_contacts_a_prime": rep_f.contacts_lt_3e12,
                "best_tier1_a_prime_pass_disk": rep_f.pass_unshrunk_zero_tol,
                "best_tier2_12d_pass": res.best_tier2_12d_pass,
                "best_impl_agree_disk": True,
                "best_source": res.best_source,
                "a_prime_path": out_ap.as_posix(),
                "a_prime_sha256": sha256_file(out_ap),
                "best_kkt_active_contacts": kkt.n_active_contacts,
                "best_kkt_n_vars": kkt.n_vars,
                "best_kkt_nnls_residual_l2": kkt.nnls_residual_l2,
                "best_kkt_unconstrained_min_lambda": kkt.unconstrained_min_lambda,
                "best_kkt_unconstrained_neg_count": kkt.unconstrained_neg_count,
            }
        )
        print(
            f"seed={seed} | restarts={len(res.restart_logs)}/{res.restarts_completed} | "
            f"dS/r_gap={ratio:+.6f} | contacts={rep_f.contacts_lt_3e12} | "
            f"kkt_res={kkt.nnls_residual_l2:.3e} | min_lam={kkt.unconstrained_min_lambda:.5f} | "
            f"source={res.best_source} | sha={sha256_file(out_ap)[:12]}",
            flush=True,
        )

    summary = {
        "gate": "PRE_G3_ARM0_PRIME_DEV1_3SEEDS",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "dev_row_n": DEV_CALIB_N,
        "time_budget_sec": TIME_BUDGET_SEC,
        "tau_unchanged": 0.05,
        "arm0_prime_solver_sha256": solver_sha,
        "seeds": list(SEEDS),
        "delta_s_over_r_gap_values": [round(r, 8) for r in ratios],
        "delta_s_over_r_gap_min": round(min(ratios), 8),
        "delta_s_over_r_gap_max": round(max(ratios), 8),
        "delta_s_over_r_gap_range": round(max(ratios) - min(ratios), 8),
        "delta_s_over_r_gap_median": round(float(np.median(ratios)), 8),
        "delta_s_over_r_gap_mean": round(float(np.mean(ratios)), 8),
        "delta_s_over_r_gap_std": round(float(np.std(ratios, ddof=1)), 8),
        "seed_results": seed_results,
    }

    out_json = OUTPUT_DIR / "pre_g3_arm0_prime_dev1_3seeds.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    log_entry = {
        "timestamp_utc": summary["timestamp_utc"],
        "gate": "PRE_G3_ARM0_PRIME_DEV1_3SEEDS",
        "command": "uv run python -m src.measure_arm0_prime_dev1_seeds",
        "dev_row_n": DEV_CALIB_N,
        "seeds": list(SEEDS),
        "time_budget_sec": TIME_BUDGET_SEC,
        "delta_s_over_r_gap_values": summary["delta_s_over_r_gap_values"],
        "delta_s_over_r_gap_range": summary["delta_s_over_r_gap_range"],
        "arm0_prime_solver_sha256": solver_sha,
        "python_version": platform.python_version(),
        "libraries": {
            "polars": pl.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "mpmath": mpmath.__version__,
        },
        "inputs": ["data/raw/csqv_coords.tar.gz", "outputs/audit_csqv_table.csv"],
        "outputs": [out_json.as_posix()] + [r["a_prime_path"] for r in seed_results],
        "output_sha256": sha256_file(out_json),
    }
    with (LOG_DIR / "experiment_runs.jsonl").open("a", encoding="utf-8") as lf:
        lf.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    print("SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "seed_results"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
