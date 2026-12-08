"""Step 3 補助: dev 8 行に対して凍結版 Arm0′ を 60 秒／行で実行し、Arm1 探索の基準表を構築する。

eval 15 行へのアクセスは `assert_dev_only` で厳格に禁止する。
"""

from __future__ import annotations

import hashlib
import json
import platform
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mpmath
import numpy as np
import polars as pl
import scipy

from src.arm0_prime_solver import run_arm0_prime_for_row
from src.arm0_solver import _reports_agree
from src.kkt_diagnostics import DEV_ROWS, assert_dev_only, diagnose_kkt_packing
from src.verifier_fractions import parse_packomania_txt, verify_circles_fractions
from src.verifier_mpmath import verify_circles_mpmath

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("outputs")
INTERIM_DIR = Path("data/interim/dev_candidates/arm0_prime")
LOG_DIR = Path("logs")

BASE_SEED = 20261205
TIME_BUDGET_SEC = 60.0


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 ハッシュを返す。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_circles_txt(path: Path, circles: list[tuple[str, str, str]], header: str) -> None:
    """既存上書き禁止で配置テキストを書き出す。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"既存ファイルの上書き禁止: {path.as_posix()}")
    lines = [f"# {header}\n"]
    for idx, (xs, ys, rs) in enumerate(circles, start=1):
        lines.append(f"{idx:4d}  {xs}  {ys}  {rs}\n")
    path.write_text("".join(lines), encoding="ascii")


def main() -> None:
    """dev 8 行すべてで凍結版 Arm0′ を 60.0 秒／行実行し、結果表と (a′) を保存する。"""
    for n in DEV_ROWS:
        assert_dev_only(n)

    audit_df = pl.read_csv(
        OUTPUT_DIR / "audit_csqv_table.csv",
        schema_overrides={"sum_radii_html_str": pl.String, "sum_radii_txt_str": pl.String},
    )
    sum_by_n = dict(
        zip(audit_df["n"].to_list(), audit_df["sum_radii_html_str"].to_list(), strict=True)
    )

    solver_sha = sha256_file(Path("src/arm0_prime_solver.py"))
    rows_out: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    with tarfile.open(RAW_DIR / "csqv_coords.tar.gz", "r:gz") as tf:
        for n in DEV_ROWS:
            assert_dev_only(n)
            parent_n = n - 1
            fh = tf.extractfile(tf.getmember(f"csqv{parent_n}.txt"))
            if fh is None:
                raise RuntimeError(f"csqv{parent_n}.txt が読み込めません。")
            parent_circles = parse_packomania_txt(fh.read().decode("ascii"))
            seed = BASE_SEED + n

            res = run_arm0_prime_for_row(
                n=n,
                parent_circles_str=parent_circles,
                record_sum_n_str=sum_by_n[n],
                parent_sum_str=sum_by_n[parent_n],
                seed=seed,
                time_budget_sec=TIME_BUDGET_SEC,
            )
            if not res.best_impl_agree_50d or not res.best_impl_agree_12d:
                raise RuntimeError(f"N={n}: Arm0′ 2 実装不一致（即停止）")

            ap_path = INTERIM_DIR / f"csqv{n}_arm0_prime_a_prime_50d.txt"
            write_circles_txt(
                ap_path,
                res.best_shrunk_a_prime_50d,
                f"Frozen Arm0' (a') for dev N={n} seed={seed}",
            )
            disk_c = parse_packomania_txt(ap_path.read_text(encoding="ascii"))
            rep_f = verify_circles_fractions(disk_c, brute_force=False)
            rep_m = verify_circles_mpmath(disk_c, brute_force=False)
            if not _reports_agree(rep_f, rep_m):
                raise RuntimeError(f"N={n}: ディスク再読込 2 実装不一致（即停止）")
            if not (rep_f.pass_unshrunk_zero_tol and rep_f.meets_3n_contacts):
                raise RuntimeError(f"N={n}: (a′) 検査不合格")

            delta_s = float(res.best_gain_over_static_arm0)
            r_gap = float(res.static_arm0_r_gap)
            ratio = delta_s / r_gap
            kkt = diagnose_kkt_packing(res.best_high_prec_50d, n=n)

            row_rec = {
                "n": n,
                "parent_n": parent_n,
                "seed": seed,
                "elapsed_sec": res.elapsed_sec,
                "restarts_started": res.restarts_completed,
                "restarts_finished": len(res.restart_logs),
                "verified_tier1_hits": res.verified_tier1_hits,
                "record_sum_html": sum_by_n[n],
                "static_arm0_r_gap": res.static_arm0_r_gap,
                "static_arm0_sum_shrunk": res.static_arm0_sum_shrunk,
                "best_sum_shrunk_40d": res.best_sum_shrunk_40d,
                "best_gain_over_static": res.best_gain_over_static_arm0,
                "best_delta_s_over_r_gap": round(ratio, 8),
                "best_contacts_a_prime": rep_f.contacts_lt_3e12,
                "best_tier1_a_prime_pass": rep_f.pass_unshrunk_zero_tol,
                "best_tier2_12d_pass": res.best_tier2_12d_pass,
                "best_impl_agree": True,
                "best_source": res.best_source,
                "best_kkt_active": kkt.n_active_contacts,
                "best_kkt_nnls_res_l2": kkt.nnls_residual_l2,
                "best_kkt_min_lam_unc": kkt.unconstrained_min_lambda,
                "best_kkt_neg_cnt": kkt.unconstrained_neg_count,
                "a_prime_path": ap_path.as_posix(),
                "a_prime_sha256": sha256_file(ap_path),
            }
            rows_out.append(row_rec)
            print(
                f"Arm0' dev N={n:4d} | restarts={len(res.restart_logs):2d}/{res.restarts_completed:2d} | "
                f"dS/r_gap={ratio:+.6f} | contacts={rep_f.contacts_lt_3e12} | "
                f"kkt_res={kkt.nnls_residual_l2:.2e} (neg={kkt.unconstrained_neg_count}) | "
                f"src={res.best_source}",
                flush=True,
            )

    payload = {
        "gate": "STEP3_ARM0_PRIME_DEV8",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "dev_rows": list(DEV_ROWS),
        "time_budget_sec": TIME_BUDGET_SEC,
        "arm0_prime_solver_sha256": solver_sha,
        "elapsed_total_sec": round(time.perf_counter() - t_all, 4),
        "rows": rows_out,
    }
    out_json = OUTPUT_DIR / "step3_arm0_prime_dev8.json"
    out_csv = OUTPUT_DIR / "step3_arm0_prime_dev8.csv"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pl.DataFrame(rows_out).write_csv(out_csv)

    log_entry = {
        "timestamp_utc": payload["timestamp_utc"],
        "gate": "STEP3_ARM0_PRIME_DEV8",
        "command": "uv run python -m src.g3_run_arm0_prime_dev",
        "dev_rows": list(DEV_ROWS),
        "time_budget_sec": TIME_BUDGET_SEC,
        "elapsed_sec": payload["elapsed_total_sec"],
        "arm0_prime_solver_sha256": solver_sha,
        "python_version": platform.python_version(),
        "libraries": {
            "polars": pl.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "mpmath": mpmath.__version__,
        },
        "inputs": ["data/raw/csqv_coords.tar.gz", "outputs/audit_csqv_table.csv"],
        "outputs": [out_json.as_posix(), out_csv.as_posix()],
        "output_sha256": sha256_file(out_json),
    }
    with (LOG_DIR / "experiment_runs.jsonl").open("a", encoding="utf-8") as lf:
        lf.write(json.dumps(log_entry, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
