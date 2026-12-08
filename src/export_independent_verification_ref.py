"""独立検証用リファレンス JSON 書き出しスクリプト: 行ごとの S_record(N)（HTML 和文字列）と r_gap(N)。"""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from src.exploratory_record_search import EXPECTED_10_ROWS
from src.verifier_fractions import parse_packomania_txt

OUTPUT_DIR = Path("outputs")
G2_DIR = Path("data/interim/g2_candidates")
LOG_DIR = Path("logs")


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 ハッシュを返す。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    """G2 3 行・dev 8 行・eval 15 行・記録更新探索 10 行の S_record(N) と r_gap(N) を JSON 出力する。"""
    audit_df = pl.read_csv(
        OUTPUT_DIR / "audit_csqv_table.csv",
        schema_overrides={"sum_radii_html_str": pl.String, "sum_radii_txt_str": pl.String},
    )
    sum_by_n = dict(
        zip(audit_df["n"].to_list(), audit_df["sum_radii_html_str"].to_list(), strict=True)
    )

    g2_rows: list[dict[str, Any]] = []
    for n in (501, 546, 603):
        c50 = parse_packomania_txt((G2_DIR / f"csqv{n}_arm0_50d.txt").read_text(encoding="ascii"))
        g2_rows.append(
            {
                "n": n,
                "parent_n": n - 1,
                "s_record_n_html": sum_by_n[n],
                "s_record_parent_html": sum_by_n[n - 1],
                "r_gap_50d": c50[-1][2],
            }
        )

    dev_data = json.loads((OUTPUT_DIR / "step3_arm0_prime_dev8.json").read_text(encoding="utf-8"))
    dev_rows = [
        {
            "n": int(r["n"]),
            "parent_n": int(r["parent_n"]),
            "s_record_n_html": sum_by_n[int(r["n"])],
            "s_record_parent_html": sum_by_n[int(r["parent_n"])],
            "r_gap_50d": str(r["static_arm0_r_gap"]),
        }
        for r in dev_data["rows"]
    ]

    eval_data = json.loads((OUTPUT_DIR / "g3_eval_15rows_results.json").read_text(encoding="utf-8"))
    eval_rows = [
        {
            "n": int(r["n"]),
            "parent_n": int(r["parent_n"]),
            "s_record_n_html": sum_by_n[int(r["n"])],
            "s_record_parent_html": sum_by_n[int(r["parent_n"])],
            "r_gap_50d": str(r["static_arm0_r_gap"]),
        }
        for r in eval_data["rows"]
    ]

    record_search_rows = [
        {
            "n": n,
            "parent_n": n - 1,
            "s_record_n_html": sum_by_n[n],
            "s_record_parent_html": sum_by_n[n - 1],
            "r_gap_50d": None,
            "note": "公式 N 円記録配置から直接探索するため N-1 空隙挿入の r_gap は該当なし",
        }
        for n in EXPECTED_10_ROWS
    ]

    payload = {
        "gate": "INDEPENDENT_VERIFICATION_REFERENCE",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "source_audit_csv": "outputs/audit_csqv_table.csv",
        "source_html_sha256": "452231d52457b71c92947b895afe4bf0a130ea1ecc65fa483e6d42fe0779d783",
        "g2_3rows": g2_rows,
        "dev_8rows": dev_rows,
        "eval_15rows": eval_rows,
        "record_search_10rows": record_search_rows,
    }
    out_path = OUTPUT_DIR / "independent_verification_reference.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    log_entry = {
        "timestamp_utc": payload["timestamp_utc"],
        "gate": payload["gate"],
        "command": "uv run python -m src.export_independent_verification_ref",
        "counts": {
            "g2": len(g2_rows),
            "dev": len(dev_rows),
            "eval": len(eval_rows),
            "record_search": len(record_search_rows),
        },
        "python_version": platform.python_version(),
        "outputs": [out_path.as_posix()],
        "output_sha256": sha256_file(out_path),
    }
    with (LOG_DIR / "experiment_runs.jsonl").open("a", encoding="utf-8") as lf:
        lf.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    print(f"Wrote {out_path.as_posix()} (sha256={sha256_file(out_path)})")


if __name__ == "__main__":
    main()
