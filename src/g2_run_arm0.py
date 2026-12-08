"""G2 本実行スクリプト（Arm0 のみ・対象 N = 501, 546, 603・各行 30 分上限）。

事前登録 (`docs/preregistration.md`) に従い、以下を実行・記録する。
- 対象行: N = 501, 546, 603（Arm0 のみ、Arm1 は G3 で実施）。
- 時間上限: 各行 1,800 秒（30 分）。短縮版の事前試行はしない。
- 停止規則: 各行で最初に「(a) 50 桁高精度表現が Tier 1 かつ接触数 >= 3N かつ S_shrunk > S_record」を
  達成した時点で停止し、経過秒・反復数・Σr・(Σr - Σr(N-1)) を記録する。
- 公開安全性: フル座標 (a)(b) は `.gitignore` 対象の `data/interim/g2_candidates/` のみに保存し、
  `outputs/` には挿入円パラメータ・接した 3 対象の識別子・検証メトリクス・ハッシュのみ出力する。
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

from src.arm0_solver import Arm0RunResult, run_arm0_for_row
from src.verifier_fractions import parse_packomania_txt

RAW_DIR = Path("data/raw")
INTERIM_DIR = Path("data/interim/g2_candidates")
OUTPUT_DIR = Path("outputs")
LOG_DIR = Path("logs")

G2_TARGETS = [501, 546, 603]
TIME_BUDGET_SEC = 1800.0  # 30 分 / 行（事前登録通り）


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 ハッシュを返す。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_candidate_txt(
    path: Path,
    circles: list[tuple[str, str, str]],
    header_comment: str,
) -> None:
    """ローカル独立検証用の一時座標ファイルを書き出す（`.gitignore` 配下・再掲禁止）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {header_comment}"]
    for idx, (xs, ys, rs) in enumerate(circles, start=1):
        lines.append(f"{idx:4d}  {xs}  {ys}  {rs}")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def main() -> None:
    """G2（Arm0 のみ、N=501, 546, 603）を実行し結果・ハッシュ・相対パスログを出力する。"""
    t_all = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    audit_df = pl.read_csv(
        OUTPUT_DIR / "audit_csqv_table.csv",
        schema_overrides={"sum_radii_html_str": pl.String, "sum_radii_txt_str": pl.String},
    )
    sum_by_n = dict(
        zip(audit_df["n"].to_list(), audit_df["sum_radii_html_str"].to_list(), strict=True)
    )
    ref_by_n = dict(
        zip(audit_df["n"].to_list(), audit_df["reference_id"].to_list(), strict=True)
    )

    row_summaries: list[dict[str, Any]] = []
    interim_files: list[Path] = []
    results_csv_rows: list[dict[str, Any]] = []

    with tarfile.open(RAW_DIR / "csqv_coords.tar.gz", "r:gz") as tf:
        for n in G2_TARGETS:
            parent_n = n - 1
            fh = tf.extractfile(tf.getmember(f"csqv{parent_n}.txt"))
            if fh is None:
                raise RuntimeError(f"親座標ファイル csqv{parent_n}.txt が読み込めません。")
            parent_circles = parse_packomania_txt(fh.read().decode("ascii"))

            res: Arm0RunResult = run_arm0_for_row(
                n=n,
                parent_circles_str=parent_circles,
                record_sum_n_str=sum_by_n[n],
                parent_sum_str=sum_by_n[parent_n],
                time_budget_sec=TIME_BUDGET_SEC,
            )

            # フル座標 (a)(b) は .gitignore 配下へローカル検証用として保存
            path_50d: Path | None = None
            path_12d: Path | None = None
            if res.high_prec_circles_50d is not None:
                path_50d = INTERIM_DIR / f"csqv{n}_arm0_50d.txt"
                _write_candidate_txt(
                    path_50d,
                    res.high_prec_circles_50d,
                    f"G2 Arm0 candidate (a) 50-digit internal representation for N={n}",
                )
                interim_files.append(path_50d)
            if res.rounded_circles_12d is not None:
                path_12d = INTERIM_DIR / f"csqv{n}_arm0_12d.txt"
                _write_candidate_txt(
                    path_12d,
                    res.rounded_circles_12d,
                    f"G2 Arm0 candidate (b) 12-digit Tier2 representation for N={n}",
                )
                interim_files.append(path_12d)

            # 公開安全サマリ（他者座標を一切含まず、挿入円と3対象識別子・指標のみ）
            row_dict: dict[str, Any] = {
                "n": n,
                "parent_n": parent_n,
                "parent_reference_id": ref_by_n[parent_n],
                "record_reference_id": ref_by_n[n],
                "record_sum_n": res.record_sum_n,
                "parent_sum_n_minus_1": res.parent_sum_n_minus_1,
                "achieved_tier1_and_3n": res.achieved_tier1_and_3n,
                "achieved_tier2_12d": res.achieved_tier2_12d,
                "stop_reason": res.stop_reason,
                "elapsed_sec": res.elapsed_sec,
                "iterations_tried": res.iterations_tried,
                "total_valid_voids_found": res.total_valid_voids_found,
                "touched_objects": list(res.touched_objects) if res.touched_objects else None,
                "inserted_circle_50d": (
                    {
                        "x": res.inserted_circle_50d[0],
                        "y": res.inserted_circle_50d[1],
                        "r": res.inserted_circle_50d[2],
                    }
                    if res.inserted_circle_50d
                    else None
                ),
                "inserted_circle_12d": (
                    {
                        "x": res.inserted_circle_12d[0],
                        "y": res.inserted_circle_12d[1],
                        "r": res.inserted_circle_12d[2],
                    }
                    if res.inserted_circle_12d
                    else None
                ),
                "max_parent_shift": res.max_parent_shift,
                "polish_max_residual_mp": res.polish_max_residual_mp,
                "impl_agree_50d": res.impl_agree_50d,
                "impl_agree_12d": res.impl_agree_12d,
                "artifact_a_50d_metrics": (
                    {
                        "pass_tier1_shrink_1e12": res.report_50d_fractions.pass_tier1_shrink_1e12,
                        "pass_unshrunk_zero_tol": res.report_50d_fractions.pass_unshrunk_zero_tol,
                        "contacts_lt_3e12": res.report_50d_fractions.contacts_lt_3e12,
                        "required_3n": 3 * n,
                        "meets_3n_contacts": res.report_50d_fractions.meets_3n_contacts,
                        "max_wall_viol_unshrunk": res.report_50d_fractions.max_wall_violation_unshrunk,
                        "max_pair_viol_unshrunk": res.report_50d_fractions.max_pair_violation_unshrunk,
                        "max_wall_viol_shrunk": res.report_50d_fractions.max_wall_violation_shrunk,
                        "max_pair_viol_shrunk": res.report_50d_fractions.max_pair_violation_shrunk,
                        "sum_r_unshrunk_40d": res.sum_r_50d_unshrunk,
                        "sum_r_shrunk_40d": res.sum_r_50d_shrunk,
                        "delta_vs_parent_unshrunk": res.delta_vs_parent_unshrunk,
                        "delta_vs_parent_shrunk": res.delta_vs_parent_shrunk,
                        "delta_vs_record_shrunk": res.delta_vs_record_shrunk,
                        "local_file_sha256": sha256_file(path_50d) if path_50d else None,
                    }
                    if res.report_50d_fractions
                    else None
                ),
                "artifact_b_12d_metrics": (
                    {
                        "pass_tier1_shrink_1e12": res.report_12d_fractions.pass_tier1_shrink_1e12,
                        "pass_tier2_empirical": res.report_12d_fractions.pass_tier2_empirical,
                        "contacts_lt_3e12": res.report_12d_fractions.contacts_lt_3e12,
                        "required_3n": 3 * n,
                        "meets_3n_contacts": res.report_12d_fractions.meets_3n_contacts,
                        "max_wall_viol_unshrunk": res.report_12d_fractions.max_wall_violation_unshrunk,
                        "max_pair_viol_unshrunk": res.report_12d_fractions.max_pair_violation_unshrunk,
                        "sum_r_12d": res.sum_r_12d_unshrunk,
                        "delta_12d_vs_record": res.delta_12d_vs_record,
                        "local_file_sha256": sha256_file(path_12d) if path_12d else None,
                    }
                    if res.report_12d_fractions
                    else None
                ),
                "attempt_logs": res.attempt_logs,
            }
            row_summaries.append(row_dict)

            results_csv_rows.append(
                {
                    "n": n,
                    "parent_n": parent_n,
                    "achieved_tier1_and_3n": res.achieved_tier1_and_3n,
                    "achieved_tier2_12d": res.achieved_tier2_12d,
                    "stop_reason": res.stop_reason,
                    "elapsed_sec": res.elapsed_sec,
                    "iterations_tried": res.iterations_tried,
                    "touched_objects": ",".join(res.touched_objects) if res.touched_objects else "",
                    "inserted_r_12d": res.inserted_circle_12d[2] if res.inserted_circle_12d else "",
                    "sum_r_50d_shrunk": res.sum_r_50d_shrunk or "",
                    "delta_vs_parent_shrunk": res.delta_vs_parent_shrunk or "",
                    "delta_vs_record_shrunk": res.delta_vs_record_shrunk or "",
                    "contacts_50d": (
                        res.report_50d_fractions.contacts_lt_3e12
                        if res.report_50d_fractions
                        else None
                    ),
                    "sum_r_12d": res.sum_r_12d_unshrunk or "",
                    "contacts_12d": (
                        res.report_12d_fractions.contacts_lt_3e12
                        if res.report_12d_fractions
                        else None
                    ),
                    "tier1_pass_on_12d": (
                        res.report_12d_fractions.pass_tier1_shrink_1e12
                        if res.report_12d_fractions
                        else None
                    ),
                    "impl_agree_50d": res.impl_agree_50d,
                    "impl_agree_12d": res.impl_agree_12d,
                    "max_parent_shift": res.max_parent_shift,
                    "polish_max_residual_mp": res.polish_max_residual_mp,
                }
            )

    tier1_count = sum(1 for r in row_summaries if r["achieved_tier1_and_3n"])
    tier2_count = sum(1 for r in row_summaries if r["achieved_tier2_12d"])
    g2_decision = (
        "KEEP_TIER1_AND_TIER2"
        if tier1_count > 0
        else "DROP_TIER1_REPORT_TIER2_ONLY"
    )

    elapsed_total = time.perf_counter() - t_all
    summary = {
        "gate": "G2",
        "arm": "Arm0_only",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "time_budget_per_row_sec": TIME_BUDGET_SEC,
        "elapsed_total_sec": round(elapsed_total, 4),
        "targets": G2_TARGETS,
        "tier1_and_3n_achieved_count": tier1_count,
        "tier2_12d_achieved_count": tier2_count,
        "g2_prereg_decision": g2_decision,
        "rows": row_summaries,
    }

    csv_path = OUTPUT_DIR / "g2_results.csv"
    summary_path = OUTPUT_DIR / "g2_summary.json"
    pl.DataFrame(results_csv_rows).write_csv(csv_path)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    hash_targets = [
        Path("docs/preregistration.md"),
        Path("src/arm0_solver.py"),
        Path("src/g2_run_arm0.py"),
        Path("tests/test_arm0_solver.py"),
        csv_path,
        summary_path,
    ]
    hashes = {
        p.as_posix(): {"sha256": sha256_file(p), "bytes": p.stat().st_size} for p in hash_targets
    }
    hashes_path = OUTPUT_DIR / "g2_hashes.json"
    hashes_path.write_text(json.dumps(hashes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    log_entry = {
        "timestamp_utc": summary["timestamp_utc"],
        "gate": "G2",
        "arm": "Arm0_only",
        "command": "uv run python -m src.g2_run_arm0",
        "seed": None,
        "time_budget_per_row_sec": TIME_BUDGET_SEC,
        "elapsed_total_sec": summary["elapsed_total_sec"],
        "python_version": platform.python_version(),
        "libraries": {
            "polars": pl.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "mpmath": mpmath.__version__,
        },
        "inputs": [
            "data/raw/csqv_coords.tar.gz",
            "outputs/audit_csqv_table.csv",
            "docs/preregistration.md",
        ],
        "outputs": [
            csv_path.as_posix(),
            summary_path.as_posix(),
            hashes_path.as_posix(),
        ],
        "tier1_and_3n_achieved_count": tier1_count,
        "tier2_12d_achieved_count": tier2_count,
        "g2_prereg_decision": g2_decision,
    }
    with (LOG_DIR / "experiment_runs.jsonl").open("a", encoding="utf-8") as lf:
        lf.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
