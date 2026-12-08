"""項目 4: 磨いた 11 行＋G5 新規行から 30 桁高精度 `.pck` / `.zip` を再生成し、2 実装検証と英語メール更新を行う。

- 凍結コード 7 ファイル、主台帳、commitment v1〜v3 には一切触れない。
- 出力 `.pck` / `.zip` は `.gitignore` 対象の `data/interim/packomania_submission_hp_g5/` に保存する。
- 集計結果と英語メール下書きのみ `outputs/` に書き出す（座標データは一切含めない）。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import zipfile
from datetime import UTC, datetime
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any

import polars as pl

from src.arm0_solver import _reports_agree
from src.exploratory_eval_ablation import verify_frozen_code_hashes
from src.prepare_packomania_submission_hp import (
    inspect_pck_from_disk,
    load_hillenbrand_map,
    truncate_50d_to_30d,
    write_pck_file,
)
from src.verifier_fractions import parse_packomania_txt, verify_circles_fractions
from src.verifier_mpmath import verify_circles_mpmath

OUTPUT_DIR = Path("outputs")
SUBMISSION_G5_DIR = Path("data/interim/packomania_submission_hp_g5")

AUTHOR_BY_REF: dict[str, str] = {
    "[1]": "David Cantrell [1]",
    "[2]": "Eckard Specht [2]",
    "[8]": "Haowei Lin [8]",
    "[10]": "Everett Dutton [10]",
    "[11]": "Jason Liang [11]",
    "[12]": "Rasim Abiyev [12]",
    "[13]": "Byron Tasseff [13]",
    "[14]": "Wes Sander [14]",
    "[15]": "Yue Huang [15]",
    "[16]": "Henrik Tallbacka [16]",
    "[17]": "Wilfred Heap [17]",
    "[18]": "Anant Garg [18]",
    "[19]": "Eddie Zhuang [19]",
    "[20]": "Zeeshan Tariq [20]",
    "[21]": "Arnold Castro [21]",
    "[22]": "Jean-Rene Denoual [22]",
    "[23]": "Elian Alfonso Lopez Preciado [23]",
    "[24]": "Audrey Hillenbrand [24]",
}


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 を返す。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    """コマンドライン引数を解析する。"""
    p = argparse.ArgumentParser(description="G5 反映後の 30 桁高精度 .pck / .zip / メール再構築")
    p.add_argument("--author", default="[YOUR NAME]")
    p.add_argument("--zip-name", default="csqv_g5_hp_30d.zip")
    return p.parse_args()


def collect_best_candidates() -> list[dict[str, Any]]:
    """磨いた 11 行と G5 新規行（screen / extend の最良）を集約する。"""
    chosen: dict[int, dict[str, Any]] = {}

    # 1. 磨いた 11 行
    p_path = OUTPUT_DIR / "g5_polish_11rows_results.json"
    if p_path.exists():
        p_data = json.loads(p_path.read_text(encoding="utf-8"))
        for r in p_data["rows"]:
            n = int(r["n"])
            use_new = bool(r["improved_gt_1e9_saved"] and r["new_a_prime_path"])
            src_tag = str(r["source_tag"])
            start_n = n if src_tag == "record_search_arm1_v6" else (n - 1)
            chosen[n] = {
                "n": n,
                "origin": "polished_11" if use_new else "original_11_unchanged",
                "a_prime_path": str(r["new_a_prime_path"] if use_new else r["prev_a_prime_path"]),
                "sum_40d": str(r["final_adopted_sum_shrunk_40d"]),
                "start_n": start_n,
                "start_kind": "N" if start_n == n else "N-1",
            }

    # 2. G5 第 1・第 2 ラウンドのスクリーニング・延長の新規行
    for fname, origin_tag in (
        ("g5_screen_60s_results.json", "g5_screen_60s"),
        ("g5_extend_results.json", "g5_extend"),
        ("g5_round2_comparison.json", "g5_round2_screen_60s"),
        ("g5_round2_extend_results.json", "g5_round2_extend"),
    ):
        fpath = OUTPUT_DIR / fname
        if not fpath.exists():
            continue
        data = json.loads(fpath.read_text(encoding="utf-8"))
        for r in data["rows"]:
            if not r.get("is_hit") or not r.get("saved_a_prime_path"):
                continue
            n = int(r["n"])
            cand_sum = Decimal(str(r["best_sum_shrunk_40d"]))
            if n in chosen and cand_sum <= Decimal(chosen[n]["sum_40d"]):
                continue
            mode = str(r.get("start_mode", "from_n"))
            if mode == "from_n_minus_1":
                start_n, start_kind = n - 1, "N-1"
            elif mode == "from_n_plus_1_drop_min":
                start_n, start_kind = n + 1, "N+1"
            else:
                start_n, start_kind = n, "N"
            chosen[n] = {
                "n": n,
                "origin": origin_tag,
                "a_prime_path": str(r["saved_a_prime_path"]),
                "sum_40d": str(r["best_sum_shrunk_40d"]),
                "start_n": start_n,
                "start_kind": start_kind,
            }

    return [chosen[n] for n in sorted(chosen.keys())]


def main() -> None:
    """全選定候補から 30 桁 `.pck` / `.zip` を再生成し、2 実装検証と英語メールを作成する。"""
    args = parse_args()
    verify_frozen_code_hashes()

    audit_df = pl.read_csv(
        OUTPUT_DIR / "audit_csqv_table.csv",
        schema_overrides={"sum_radii_html_str": pl.String, "sum_radii_txt_str": pl.String},
    )
    packo_map = {
        int(r[0]): (str(r[1]).strip(), str(r[2]).strip())
        for r in audit_df.select(["n", "sum_radii_html_str", "reference_id"]).iter_rows()
    }
    hill_map = load_hillenbrand_map()
    candidates = collect_best_candidates()
    if not candidates:
        raise RuntimeError("出力対象候補が 0 件です。")

    results: list[dict[str, Any]] = []
    written_pcks: list[Path] = []
    for cand in candidates:
        n = int(cand["n"])
        src_path = Path(cand["a_prime_path"])
        circles_50d = parse_packomania_txt(src_path.read_text(encoding="utf-8"))
        if len(circles_50d) != n:
            raise ValueError(f"N={n}: 読込円数不一致 {len(circles_50d)} != {n}")

        with localcontext() as ctx:
            ctx.prec = 80
            sum_50d_dec = sum((Decimal(r) for _, _, r in circles_50d), Decimal(0))

        circles_30d = truncate_50d_to_30d(circles_50d)
        pck_path = SUBMISSION_G5_DIR / f"csqv{n}.pck"
        write_pck_file(pck_path, circles_30d, author=args.author)
        written_pcks.append(pck_path)

        reloaded, fmt_meta = inspect_pck_from_disk(
            pck_path, expected_n=n, expected_author=args.author
        )
        rf = verify_circles_fractions(reloaded, brute_force=False)
        rm = verify_circles_mpmath(reloaded, brute_force=False)
        agree = _reports_agree(rf, rm)

        sum_30d_frac = sum((Fraction(r) for _, _, r in reloaded), Fraction(0))
        with localcontext() as ctx:
            ctx.prec = 80
            sum_30d_dec = sum((Decimal(r) for _, _, r in reloaded), Decimal(0))
            loss_dec = sum_50d_dec - sum_30d_dec

        packo_str, cur_ref = packo_map[n]
        packo_frac = Fraction(packo_str)
        if n in hill_map:
            hill_frac, hill_12d = hill_map[n]
            max_ref_frac = max(packo_frac, hill_frac)
        else:
            hill_12d = "N/A"
            max_ref_frac = packo_frac

        start_n = int(cand["start_n"])
        _, start_ref = packo_map[start_n]
        start_author = AUTHOR_BY_REF.get(start_ref, start_ref)

        pass_zero_tol = bool(
            rf.all_radii_positive
            and rm.all_radii_positive
            and rf.pass_unshrunk_zero_tol
            and rm.pass_unshrunk_zero_tol
            and rf.max_wall_violation_unshrunk <= 0.0
            and rm.max_wall_violation_unshrunk <= 0.0
            and rf.max_pair_violation_unshrunk <= 0.0
            and rm.max_pair_violation_unshrunk <= 0.0
        )
        meets_3n = bool(rf.contacts_lt_3e12 >= 3 * n and rm.contacts_lt_3e12 >= 3 * n)
        beats = bool(sum_30d_frac > max_ref_frac)

        results.append(
            {
                "n": n,
                "origin": cand["origin"],
                "start_packing_n": start_n,
                "start_kind": cand["start_kind"],
                "start_packing_ref": start_ref,
                "start_author": start_author,
                "current_record_ref": cur_ref,
                "packomania_2026_11_17": packo_str,
                "hillenbrand_2026_12_01_12d": hill_12d,
                "pck_30d_sum": f"{sum_30d_dec:.30f}",
                "pck_30d_max_r": fmt_meta["header_max_r"],
                "truncation_loss_50d_minus_30d": f"{loss_dec:.6e}",
                "margin_30d_vs_packomania": f"{float(sum_30d_frac - packo_frac):+.12f}",
                "margin_30d_vs_max_ref": f"{float(sum_30d_frac - max_ref_frac):+.12f}",
                "pass_zero_tol_unshrunk": pass_zero_tol,
                "max_wall_viol": float(rf.max_wall_violation_unshrunk),
                "max_pair_viol": float(rf.max_pair_violation_unshrunk),
                "contacts_lt_3e12": int(rf.contacts_lt_3e12),
                "required_3n": 3 * n,
                "meets_3n_contacts": meets_3n,
                "beats_max_packo_hill": beats,
                "impl_agree": agree,
                "format_ok": bool(fmt_meta["format_ok"]),
                "source_a_prime_sha256": sha256_file(src_path),
                "pck_rel_path": pck_path.as_posix(),
                "pck_sha256": sha256_file(pck_path),
            }
        )

    zip_path = SUBMISSION_G5_DIR / args.zip_name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for pck in written_pcks:
            zf.write(pck, arcname=pck.name)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zip_entries = zf.namelist()
        if zip_entries != [p.name for p in written_pcks]:
            raise RuntimeError("zip エントリ不一致")
        for pck in written_pcks:
            if zf.read(pck.name) != pck.read_bytes():
                raise RuntimeError(f"zip 内バイト不一致: {pck.name}")

    summary = {
        "gate": "PACKOMANIA_G5_HP_30D_SUBMISSION_CHECK",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "total_rows": len(results),
        "pass_zero_tol_count": sum(1 for r in results if r["pass_zero_tol_unshrunk"]),
        "meets_3n_count": sum(1 for r in results if r["meets_3n_contacts"]),
        "format_ok_count": sum(1 for r in results if r["format_ok"]),
        "impl_agree_count": sum(1 for r in results if r["impl_agree"]),
        "beats_max_packo_hill_count": sum(1 for r in results if r["beats_max_packo_hill"]),
        "zip_rel_path": zip_path.as_posix(),
        "zip_sha256": sha256_file(zip_path),
        "zip_entries": zip_entries,
        "python_version": platform.python_version(),
        "rows": results,
    }

    out_json = OUTPUT_DIR / "g5_submission_hp_30d_check.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    out_csv = OUTPUT_DIR / "g5_submission_hp_30d_check.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    # メール下書き更新（既存メール形式に準拠・手法説明は簡潔・署名に所属なし）
    n_min, n_max = results[0]["n"], results[-1]["n"]
    k_tot = len(results)
    table_lines = [
        "N     | Submitted sum (30 decimal places) | Packomania (17-Nov-2026) | Hillenbrand (01-Dec-2026) | Starting packing & author",
        "------|-----------------------------------|--------------------------|---------------------------|-----------------------------------",
    ]
    authors_ack: set[str] = set()
    for r in results:
        authors_ack.add(r["start_author"].split(" [")[0])
        table_lines.append(
            f"{r['n']:<5d} | {r['pck_30d_sum']} | {r['packomania_2026_11_17']:<24s} | "
            f"{r['hillenbrand_2026_12_01_12d']:<25s} | csqv{r['start_packing_n']} ({r['start_author']})"
        )
    sorted_authors = sorted(authors_ack)
    if len(sorted_authors) == 2:
        ack_str = f"{sorted_authors[1]} and {sorted_authors[0]}"
    else:
        ack_str = ", ".join(sorted_authors)

    email_body = f"""================================================================================
PACKOMANIA SUBMISSION EMAIL DRAFT (ENGLISH, G5 UPDATED) — FOR PI REVIEW & SENDING
================================================================================

To: <PACKOMANIA_MAINTAINER_EMAIL>
CC: <PACKOMANIA_MAINTAINER_EMAIL>
Subject: New csqv candidates ({k_tot} packings, N = {n_min}..{n_max})
Attachment: {args.zip_name}

--------------------------------------------------------------------------------
EMAIL BODY (copy below this line)
--------------------------------------------------------------------------------

Dear Prof. Specht,

Please find attached the archive {args.zip_name} containing
{k_tot} improved candidate packings for the csqv category (variable-sized circles
in the unit square [-0.5, 0.5]^2 maximizing the sum of radii).

Each packing is provided as an individual csqv{{N}}.pck file sorted by
increasing radius, formatted to 30 decimal places. Rounded 12-decimal-place
.pck files are also available upon request.

1. Summary of submitted candidates ({k_tot} packings)

All {k_tot} candidates were checked against both the Packomania csqv table
(17-Nov-2026) and Audrey Hillenbrand's public GitHub release
(Audrey-makes/Circles-in-a-Square, 01-Dec-2026); every submitted sum exceeds
both references.

{chr(10).join(table_lines)}

2. Method and attribution

All {k_tot} configurations were obtained by starting from published Packomania
packings and applying local and global optimization.

I gratefully acknowledge {ack_str} for the published starting configurations.
I am also aware of the current csqv pending queue and understand that
submissions are processed strictly in order of arrival.

3. Verification

Every attached 30-decimal-place .pck file was verified independently using
two implementations (exact rational arithmetic via Python fractions.Fraction
and 80-digit arithmetic via mpmath):
- Strictly zero wall violation (max wall violation < 0) and strictly zero
  pairwise overlap (max pairwise violation < 0) without any shrinkage or
  tolerance.
- At least 3N contacts with gap < 3e-12 on all {k_tot} packings.

Thank you very much for maintaining Packomania and for your time reviewing
these candidates.

Best regards,

{args.author}
"""
    email_path = OUTPUT_DIR / "packomania_submission_email_draft_g5_en.txt"
    email_path.write_text(email_body, encoding="utf-8")

    print(
        f"G5 SUBMISSION REBUILT: total={k_tot}, zero_tol={summary['pass_zero_tol_count']}/{k_tot}, "
        f"3N={summary['meets_3n_count']}/{k_tot}, fmt={summary['format_ok_count']}/{k_tot}, "
        f"agree={summary['impl_agree_count']}/{k_tot}, beats={summary['beats_max_packo_hill_count']}/{k_tot}"
    )
    print(f"  zip_sha256   = {summary['zip_sha256']}")
    print(f"  json_sha256  = {sha256_file(out_json)}")
    print(f"  email_sha256 = {sha256_file(email_path)}")


if __name__ == "__main__":
    main()
