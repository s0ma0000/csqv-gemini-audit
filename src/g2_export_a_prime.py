"""Step 2: G2 3 行（501, 546, 603）の (a′) 縮小保証ファイルを既存上書き禁止で出力・検証する。"""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import mpmath
import polars as pl

from src.arm0_prime_solver import make_shrunk_artifact_a_prime
from src.arm0_solver import _reports_agree
from src.verifier_fractions import parse_packomania_txt, verify_circles_fractions
from src.verifier_mpmath import verify_circles_mpmath

G2_ROWS: tuple[int, ...] = (501, 546, 603)
G2_DIR = Path("data/interim/g2_candidates")
OUTPUT_DIR = Path("outputs")
LOG_DIR = Path("logs")


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 ハッシュを返す。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    """既存の G2 50 桁ファイル (a) から切り捨て縮小版 (a′) を生成・独立 2 実装検証する。"""
    audit_df = pl.read_csv(
        OUTPUT_DIR / "audit_csqv_table.csv",
        schema_overrides={"sum_radii_html_str": pl.String, "sum_radii_txt_str": pl.String},
    )
    sum_by_n = dict(
        zip(audit_df["n"].to_list(), audit_df["sum_radii_html_str"].to_list(), strict=True)
    )

    rows_summary: list[dict[str, Any]] = []
    for n in G2_ROWS:
        src_path = G2_DIR / f"csqv{n}_arm0_50d.txt"
        dst_path = G2_DIR / f"csqv{n}_arm0_a_prime_50d.txt"
        if not src_path.exists():
            raise FileNotFoundError(f"G2 元ファイルが存在しません: {src_path.as_posix()}")
        if dst_path.exists():
            raise FileExistsError(f"既存ファイルの上書き禁止: {dst_path.as_posix()}")

        src_sha = sha256_file(src_path)
        circles_a = parse_packomania_txt(src_path.read_text(encoding="ascii"))
        if len(circles_a) != n:
            raise RuntimeError(f"N={n}: 行数不一致 ({len(circles_a)})")

        circles_ap = make_shrunk_artifact_a_prime(circles_a)
        lines = [
            f"# G2 Arm0 candidate (a') truncated shrunk r'=floor_50d(r*(1-1e-12)) for N={n}\n"
        ]
        for idx, (xs, ys, rs) in enumerate(circles_ap, start=1):
            lines.append(f"{idx:4d}  {xs}  {ys}  {rs}\n")
        dst_path.write_text("".join(lines), encoding="ascii")

        # 書き出したファイルをディスクから再読込して独立 2 実装で無縮小・許容ゼロ検証
        reloaded = parse_packomania_txt(dst_path.read_text(encoding="ascii"))
        rep_f = verify_circles_fractions(reloaded, brute_force=False)
        rep_m = verify_circles_mpmath(reloaded, brute_force=False)
        agree = _reports_agree(rep_f, rep_m)
        if not agree:
            raise RuntimeError(f"N={n}: 2 実装の判定が不一致（即停止）")

        s_shrunk_dec = Decimal(rep_f.sum_radii_unshrunk_40d)
        s_rec_dec = Decimal(sum_by_n[n])
        beats_record = s_shrunk_dec > s_rec_dec

        rows_summary.append(
            {
                "n": n,
                "source_a_path": src_path.as_posix(),
                "source_a_sha256": src_sha,
                "output_a_prime_path": dst_path.as_posix(),
                "output_a_prime_sha256": sha256_file(dst_path),
                "pass_unshrunk_zero_tol_fractions": rep_f.pass_unshrunk_zero_tol,
                "pass_unshrunk_zero_tol_mpmath": rep_m.pass_unshrunk_zero_tol,
                "impl_agree": agree,
                "contacts_lt_3e12": rep_f.contacts_lt_3e12,
                "meets_3n_contacts": rep_f.meets_3n_contacts,
                "max_wall_violation_unshrunk": rep_f.max_wall_violation_unshrunk,
                "max_pair_violation_unshrunk": rep_f.max_pair_violation_unshrunk,
                "sum_shrunk_40d": rep_f.sum_radii_unshrunk_40d,
                "record_sum_html": sum_by_n[n],
                "beats_record": beats_record,
            }
        )
        print(
            f"N={n} | (a') sha={rows_summary[-1]['output_a_prime_sha256']} | "
            f"zero_tol={rep_f.pass_unshrunk_zero_tol} | agree={agree} | "
            f"contacts={rep_f.contacts_lt_3e12} (3N={3 * n}) | beats_rec={beats_record}"
        )

    payload = {
        "gate": "STEP2_G2_EXPORT_A_PRIME",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "verification_status": "自己検証のみ（最終責任者の独立検証待ち）",
        "rows": rows_summary,
    }
    out_json = OUTPUT_DIR / "g2_a_prime_summary.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    log_entry = {
        "timestamp_utc": payload["timestamp_utc"],
        "gate": "STEP2_G2_EXPORT_A_PRIME",
        "command": "uv run python -m src.g2_export_a_prime",
        "rows": list(G2_ROWS),
        "python_version": platform.python_version(),
        "libraries": {"polars": pl.__version__, "mpmath": mpmath.__version__},
        "inputs": [r["source_a_path"] for r in rows_summary],
        "outputs": [out_json.as_posix()] + [r["output_a_prime_path"] for r in rows_summary],
        "output_sha256": sha256_file(out_json),
    }
    with (LOG_DIR / "experiment_runs.jsonl").open("a", encoding="utf-8") as lf:
        lf.write(json.dumps(log_entry, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
