"""Packomania 投稿準備（高精度 30 桁版）: 全 11 行の .pck・zip 生成と無縮小許容ゼロ 2 実装検証。

仕様:
- 50 桁の縮小済み保証成果物 `(a′)` から各座標・半径を小数点以下 30 桁へ切り捨て（ゼロ方向 `ROUND_DOWN`）
  で書き出す（`r > 0` は真の切り捨て、`|x|, |y|` も原点側へ切り捨てとなるため壁方向へ膨らまない）。
- Packomania `hints.html` 形式（1 行目 = 最大半径、2 行目 = 著者名、3 行目以降 = 半径昇順 `x y r`）
  で `.gitignore` 対象の `data/interim/packomania_submission_hp/csqv{N}.pck` に保存し、
  全 11 ファイルをフラットに格納した `.zip` アーカイブを作成する。
- ディスクおよび `.zip` 内から再読込し、独立 2 実装（`fractions` / `mpmath`）で以下を厳密検証する:
  1. 縮小なし・許容誤差ゼロで `r > 0`, `max_wall_viol <= 0`, `max_pair_viol <= 0`（重なりゼロ）
  2. ギャップ `< 3e-12` の接触数 `>= 3N`
  3. 形式検査（`N + 2` 行、1 行目 == 最大半径 == 最終行の半径、半径昇順、30 桁固定、2 行目一致）
  4. `S_30d > max(Packomania 2026-11-17, Hillenbrand 2026-12-01 exact)`
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import zipfile
from datetime import UTC, datetime
from decimal import ROUND_DOWN, Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any

import polars as pl

from src.arm0_solver import _reports_agree
from src.exploratory_eval_ablation import verify_frozen_code_hashes
from src.prepare_packomania_submission_12d import INDEP_VERIFIED_8, PENDING_VERIFY_3
from src.verifier_fractions import parse_packomania_txt, verify_circles_fractions
from src.verifier_mpmath import verify_circles_mpmath

OUTPUT_DIR = Path("outputs")
SUBMISSION_HP_DIR = Path("data/interim/packomania_submission_hp")
HILLENBRAND_CSV_LOCAL = Path("data/interim/hillenbrand_results_2026-12-01.csv")
DEFAULT_AUTHOR = "[YOUR NAME]"


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 を返す。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_hillenbrand_map() -> dict[int, tuple[Fraction, str]]:
    """ローカル保存済み Hillenbrand 2026-12-01 RESULTS.csv から exact と 12dp を読む。"""
    if not HILLENBRAND_CSV_LOCAL.exists():
        raise FileNotFoundError(
            f"Hillenbrand CSV が見つかりません: {HILLENBRAND_CSV_LOCAL}"
        )
    out: dict[int, tuple[Fraction, str]] = {}
    with HILLENBRAND_CSV_LOCAL.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            n = int(row["N"])
            out[n] = (Fraction(row["radius_sum_exact"]), row["radius_sum_12dp"].strip())
    return out


def truncate_50d_to_30d(
    circles_50d: list[tuple[str, str, str]],
) -> list[tuple[str, str, str]]:
    """50 桁の `(x, y, r)` を小数点以下 30 桁へゼロ方向切り捨てし、半径昇順で返す。"""
    q30 = Decimal("1e-30")
    rows: list[tuple[Decimal, str, str, str]] = []
    with localcontext() as ctx:
        ctx.prec = 80
        for xs, ys, rs in circles_50d:
            xd = Decimal(xs).quantize(q30, rounding=ROUND_DOWN)
            yd = Decimal(ys).quantize(q30, rounding=ROUND_DOWN)
            rd = Decimal(rs).quantize(q30, rounding=ROUND_DOWN)
            if rd <= 0:
                raise ValueError(f"切り捨て後半径が非正です: {rd}")
            rows.append((rd, f"{xd:.30f}", f"{yd:.30f}", f"{rd:.30f}"))
    rows.sort(key=lambda item: (item[0], Decimal(item[1]), Decimal(item[2])))
    return [(x_s, y_s, r_s) for _, x_s, y_s, r_s in rows]


def write_pck_file(
    path: Path,
    circles_30d: list[tuple[str, str, str]],
    author: str,
) -> str:
    """Packomania `.pck` 形式で書き出し、ヘッダに書いた最大半径文字列を返す。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    max_r_str = circles_30d[-1][2]
    lines = [max_r_str, author]
    for xs, ys, rs in circles_30d:
        lines.append(f"{xs} {ys} {rs}")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return max_r_str


def inspect_pck_from_disk(
    path: Path,
    expected_n: int,
    expected_author: str,
) -> tuple[list[tuple[str, str, str]], dict[str, Any]]:
    """`.pck` をディスクから再読込し、形式チェックと座標リストを返す。"""
    raw_lines = path.read_text(encoding="ascii").splitlines()
    if len(raw_lines) != expected_n + 2:
        raise ValueError(
            f"{path}: 行数不一致 {len(raw_lines)} != {expected_n + 2}"
        )
    header_r_str = raw_lines[0].strip()
    author_line = raw_lines[1].strip()
    circles: list[tuple[str, str, str]] = []
    radii_dec: list[Decimal] = []
    dec_places_set: set[int] = set()
    for line in raw_lines[2:]:
        parts = line.split()
        if len(parts) != 3:
            raise ValueError(f"{path}: 3 列でない行があります: {line!r}")
        xs, ys, rs = parts
        for tok in parts:
            if "." not in tok:
                raise ValueError(f"{path}: 小数点のない数値です: {tok!r}")
            dec_places_set.add(len(tok.split(".")[1]))
        circles.append((xs, ys, rs))
        radii_dec.append(Decimal(rs))

    is_sorted_asc = all(
        radii_dec[i] <= radii_dec[i + 1] for i in range(len(radii_dec) - 1)
    )
    header_dec = Decimal(header_r_str)
    header_eq_max = header_dec == max(radii_dec)
    header_eq_last = header_dec == radii_dec[-1] and header_r_str == circles[-1][2]
    header_no_alpha_eq = not any(ch.isalpha() or ch == "=" for ch in header_r_str)

    fmt_ok = (
        len(raw_lines) == expected_n + 2
        and author_line == expected_author
        and is_sorted_asc
        and header_eq_max
        and header_eq_last
        and header_no_alpha_eq
        and dec_places_set == {30}
    )
    meta = {
        "line_count": len(raw_lines),
        "header_max_r": header_r_str,
        "sorted_ascending": is_sorted_asc,
        "header_matches_max_and_last": header_eq_max and header_eq_last,
        "header_no_alpha_or_eq": header_no_alpha_eq,
        "decimal_places": sorted(dec_places_set),
        "format_ok": fmt_ok,
    }
    return circles, meta


def parse_args() -> argparse.Namespace:
    """コマンドライン引数を解析する。"""
    parser = argparse.ArgumentParser(
        description="Packomania 高精度 30 桁 .pck / .zip 生成と 2 実装厳密検証"
    )
    parser.add_argument(
        "--author",
        default=DEFAULT_AUTHOR,
        help=".pck ファイル 2 行目の著者名",
    )
    parser.add_argument(
        "--zip-name",
        default="csqv_hp_30d.zip",
        help="data/interim/packomania_submission_hp/ 以下に作成する .zip ファイル名",
    )
    return parser.parse_args()


def main() -> None:
    """11 行すべての 30 桁高精度 `.pck` と `.zip` を生成し、独立 2 実装で検証する。"""
    args = parse_args()
    author_name: str = args.author
    zip_name: str = args.zip_name

    verify_frozen_code_hashes()

    audit_df = pl.read_csv(
        OUTPUT_DIR / "audit_csqv_table.csv",
        schema_overrides={
            "sum_radii_html_str": pl.String,
            "sum_radii_txt_str": pl.String,
        },
    )
    packo_map: dict[int, tuple[str, str]] = {}
    for row in audit_df.select(["n", "sum_radii_html_str", "reference_id"]).iter_rows():
        packo_map[int(row[0])] = (str(row[1]).strip(), str(row[2]).strip())

    hill_map = load_hillenbrand_map()

    all_targets = sorted(
        list(INDEP_VERIFIED_8) + list(PENDING_VERIFY_3),
        key=lambda item: item[0],
    )

    results: list[dict[str, Any]] = []
    written_pcks: list[Path] = []
    for n, source_tag, src_rel in all_targets:
        src_path = Path(src_rel)
        circles_50d = parse_packomania_txt(src_path.read_text(encoding="utf-8"))
        if len(circles_50d) != n:
            raise ValueError(f"N={n}: 読込円数 {len(circles_50d)} != {n}")

        with localcontext() as ctx:
            ctx.prec = 80
            sum_50d_dec = sum((Decimal(r) for _, _, r in circles_50d), Decimal(0))

        circles_30d = truncate_50d_to_30d(circles_50d)
        pck_path = SUBMISSION_HP_DIR / f"csqv{n}.pck"
        write_pck_file(pck_path, circles_30d, author=author_name)
        written_pcks.append(pck_path)

        # ディスクから再読込して形式および幾何学的厳密検証を実施
        reloaded, fmt_meta = inspect_pck_from_disk(
            pck_path, expected_n=n, expected_author=author_name
        )
        rep_f = verify_circles_fractions(reloaded, brute_force=False)
        rep_m = verify_circles_mpmath(reloaded, brute_force=False)
        impl_agree = _reports_agree(rep_f, rep_m)

        sum_30d_frac = sum((Fraction(r) for _, _, r in reloaded), Fraction(0))
        with localcontext() as ctx:
            ctx.prec = 80
            sum_30d_dec = sum((Decimal(r) for _, _, r in reloaded), Decimal(0))
            trunc_loss_dec = sum_50d_dec - sum_30d_dec

        packo_str, cur_ref = packo_map[n]
        packo_frac = Fraction(packo_str)
        hill_exact_frac, hill_12d_str = hill_map[n]
        max_ref_frac = max(packo_frac, hill_exact_frac)
        max_ref_source = (
            "Hillenbrand_2026-12-01"
            if hill_exact_frac >= packo_frac
            else "Packomania_2026-11-17"
        )

        start_n = n if source_tag == "record_search_arm1_v6" else n - 1
        _, start_ref = packo_map[start_n]

        pass_zero_tol = bool(
            rep_f.all_radii_positive
            and rep_m.all_radii_positive
            and rep_f.pass_unshrunk_zero_tol
            and rep_m.pass_unshrunk_zero_tol
            and rep_f.max_wall_violation_unshrunk <= 0.0
            and rep_m.max_wall_violation_unshrunk <= 0.0
            and rep_f.max_pair_violation_unshrunk <= 0.0
            and rep_m.max_pair_violation_unshrunk <= 0.0
        )
        meets_3n = bool(
            rep_f.contacts_lt_3e12 >= 3 * n and rep_m.contacts_lt_3e12 >= 3 * n
        )
        beats_max_ref = bool(sum_30d_frac > max_ref_frac)
        diff_vs_packo = float(sum_30d_frac - packo_frac)
        diff_vs_max_ref = float(sum_30d_frac - max_ref_frac)

        sum_30d_str = f"{sum_30d_dec:.30f}"
        sum_50d_40d_str = f"{sum_50d_dec:.40f}"

        rec = {
            "n": n,
            "verification_group": "independently_verified",
            "source_tag": source_tag,
            "start_packing_n": start_n,
            "start_packing_ref": start_ref,
            "current_record_ref": cur_ref,
            "packomania_2026_11_17": packo_str,
            "hillenbrand_2026_12_01_12d": hill_12d_str,
            "max_ref_source": max_ref_source,
            "source_a_prime_sum_40d": sum_50d_40d_str,
            "source_a_prime_sha256": sha256_file(src_path),
            "pck_30d_sum": sum_30d_str,
            "pck_30d_sum_12d_display": f"{sum_30d_dec:.12f}",
            "pck_30d_max_r": fmt_meta["header_max_r"],
            "truncation_loss_50d_minus_30d": f"{trunc_loss_dec:.6e}",
            "margin_30d_vs_packomania": f"{diff_vs_packo:+.12f}",
            "margin_30d_vs_max_ref": f"{diff_vs_max_ref:+.12f}",
            "pass_zero_tol_unshrunk": pass_zero_tol,
            "max_wall_viol_fractions": float(rep_f.max_wall_violation_unshrunk),
            "max_pair_viol_fractions": float(rep_f.max_pair_violation_unshrunk),
            "max_wall_viol_mpmath": float(rep_m.max_wall_violation_unshrunk),
            "max_pair_viol_mpmath": float(rep_m.max_pair_violation_unshrunk),
            "contacts_lt_3e12_fractions": int(rep_f.contacts_lt_3e12),
            "contacts_lt_3e12_mpmath": int(rep_m.contacts_lt_3e12),
            "required_3n": 3 * n,
            "meets_3n_contacts": meets_3n,
            "beats_max_packo_hill": beats_max_ref,
            "impl_agree": impl_agree,
            "format_ok": bool(fmt_meta["format_ok"]),
            "pck_rel_path": pck_path.as_posix(),
            "pck_sha256": sha256_file(pck_path),
        }
        results.append(rec)
        print(
            f"N={n:4d} [{source_tag:21s}] zero_tol={pass_zero_tol} "
            f"wall={rep_f.max_wall_violation_unshrunk:+.2e} "
            f"pair={rep_f.max_pair_violation_unshrunk:+.2e} "
            f"3N={rep_f.contacts_lt_3e12}/{3*n} fmt={fmt_meta['format_ok']} "
            f"agree={impl_agree} beats={beats_max_ref} "
            f"loss={trunc_loss_dec:.3e} sum30={sum_30d_str}",
            flush=True,
        )

    # 11 ファイルをフラット格納した .zip を作成し、中身を再読込検査
    zip_path = SUBMISSION_HP_DIR / zip_name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for pck in written_pcks:
            zf.write(pck, arcname=pck.name)

    zip_entries: list[str] = []
    zip_byte_match_all = True
    with zipfile.ZipFile(zip_path, "r") as zf:
        zip_entries = zf.namelist()
        if zip_entries != [p.name for p in written_pcks]:
            raise RuntimeError(f"zip 内ファイル一覧不一致: {zip_entries}")
        for pck in written_pcks:
            if zf.read(pck.name) != pck.read_bytes():
                zip_byte_match_all = False
                raise RuntimeError(f"zip 内バイト不一致: {pck.name}")

    summary = {
        "gate": "PACKOMANIA_11ROWS_HP_30D_SUBMISSION_CHECK",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "precision_digits": 30,
        "rounding_mode": "ROUND_DOWN (truncate 50d a_prime toward zero)",
        "total_rows": len(results),
        "independently_verified_rows": [r["n"] for r in results],
        "pass_zero_tol_count": sum(1 for r in results if r["pass_zero_tol_unshrunk"]),
        "meets_3n_count": sum(1 for r in results if r["meets_3n_contacts"]),
        "format_ok_count": sum(1 for r in results if r["format_ok"]),
        "impl_agree_count": sum(1 for r in results if r["impl_agree"]),
        "beats_max_packo_hill_count": sum(
            1 for r in results if r["beats_max_packo_hill"]
        ),
        "zip_rel_path": zip_path.as_posix(),
        "zip_sha256": sha256_file(zip_path),
        "zip_entries": zip_entries,
        "zip_byte_match_all": zip_byte_match_all,
        "hillenbrand_csv_sha256": sha256_file(HILLENBRAND_CSV_LOCAL),
        "python_version": platform.python_version(),
        "rows": results,
    }

    json_path = OUTPUT_DIR / "packomania_11rows_hp_30d_check.json"
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    csv_path = OUTPUT_DIR / "packomania_11rows_hp_30d_check.csv"
    fieldnames = list(results[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(
        f"\nSUMMARY: zero_tol={summary['pass_zero_tol_count']}/{summary['total_rows']}, "
        f"3N={summary['meets_3n_count']}/{summary['total_rows']}, "
        f"fmt={summary['format_ok_count']}/{summary['total_rows']}, "
        f"agree={summary['impl_agree_count']}/{summary['total_rows']}, "
        f"beats={summary['beats_max_packo_hill_count']}/{summary['total_rows']}, "
        f"zip_match={zip_byte_match_all} ({len(zip_entries)} files)"
    )
    print(f"  zip_sha256  = {summary['zip_sha256']}")
    print(f"  json_sha256 = {sha256_file(json_path)}")
    print(f"  csv_sha256  = {sha256_file(csv_path)}")


if __name__ == "__main__":
    main()
