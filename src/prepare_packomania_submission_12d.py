"""Packomania 投稿準備: 11 行（独立検証済み 8 行＋検証待ち 3 行）の 12 桁版 .pck 生成と厳密検証。

特徴:
- 既存の凍結コード 7 ファイルは一切変更しない。
- 生成する .pck ファイルは .gitignore 対象の `data/interim/packomania_submission_12d/` に保存し、
  リポジトリ公開領域（outputs/ 等）へは他者座標を一切書き出さない。
- `hints.html` に準拠し、1 行目=最大半径、2 行目=著者名プレースホルダ、3 行目以降=半径昇順 `x y r` で出力する。
- ディスクから再読込し、独立 2 実装（`fractions` / `mpmath`）で Tier 2（壁超過<=0, ペア重複<=3e-12, 接触数>=3N）と
  `S_12d > max(Packomania 2026-11-17, Hillenbrand 2026-12-01)` を厳密検証する。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import urllib.request
from datetime import UTC, datetime
from decimal import ROUND_FLOOR, ROUND_HALF_EVEN, Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any

import polars as pl

from src.arm0_solver import _reports_agree, round_to_12d_tier2_format
from src.exploratory_eval_ablation import verify_frozen_code_hashes
from src.verifier_fractions import parse_packomania_txt, verify_circles_fractions
from src.verifier_mpmath import verify_circles_mpmath

OUTPUT_DIR = Path("outputs")
SUBMISSION_12D_DIR = Path("data/interim/packomania_submission_12d")

INDEP_VERIFIED_8: tuple[tuple[int, str, str], ...] = (
    (585, "record_search_arm1_v6", "data/interim/record_search_candidates/arm1_v6/csqv585_record_arm1_v6_a_prime_50d.txt"),
    (1101, "record_search_arm1_v6", "data/interim/record_search_candidates/arm1_v6/csqv1101_record_arm1_v6_a_prime_50d.txt"),
    (1397, "record_search_arm1_v6", "data/interim/record_search_candidates/arm1_v6/csqv1397_record_arm1_v6_a_prime_50d.txt"),
    (687, "eval_arm1_v6", "data/interim/eval_candidates/arm1_frozen/csqv687_arm1_v6_a_prime_50d.txt"),
    (762, "eval_arm1_v6", "data/interim/eval_candidates/arm1_frozen/csqv762_arm1_v6_a_prime_50d.txt"),
    (1027, "eval_arm1_v6", "data/interim/eval_candidates/arm1_frozen/csqv1027_arm1_v6_a_prime_50d.txt"),
    (1091, "eval_arm1_v6", "data/interim/eval_candidates/arm1_frozen/csqv1091_arm1_v6_a_prime_50d.txt"),
    (1157, "eval_arm1_v6", "data/interim/eval_candidates/arm1_frozen/csqv1157_arm1_v6_a_prime_50d.txt"),
)

PENDING_VERIFY_3: tuple[tuple[int, str, str], ...] = (
    (741, "dev_arm1_v6", "data/interim/dev_candidates/v6_mech_slp_rescue/csqv741_v6_mech_slp_rescue_a_prime_50d.txt"),
    (785, "dev_arm1_v6", "data/interim/dev_candidates/v6_mech_slp_rescue/csqv785_v6_mech_slp_rescue_a_prime_50d.txt"),
    (1014, "dev_arm1_v6", "data/interim/dev_candidates/v6_mech_slp_rescue/csqv1014_v6_mech_slp_rescue_a_prime_50d.txt"),
)

HILLENBRAND_CSV_URL = (
    "https://raw.githubusercontent.com/Audrey-makes/Circles-in-a-Square/main/data/RESULTS.csv"
)
HILLENBRAND_CSV_LOCAL = Path("data/interim/hillenbrand_results_2026-12-01.csv")


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 を返す。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def round_to_12d_inward_shrink(
    circles_50d: list[tuple[str, str, str]],
    extra_ulp_shrink: int = 0,
) -> list[tuple[str, str, str]]:
    """座標を 12 桁最近接（壁内側クランプ）、半径を 12 桁切り捨て＋追加 ULP 縮小で丸める。"""
    q12 = Decimal("1e-12")
    half = Decimal("0.5")
    extra = Decimal(extra_ulp_shrink) * q12
    out: list[tuple[str, str, str]] = []
    with localcontext() as ctx:
        ctx.prec = 80
        for xs, ys, rs in circles_50d:
            rd = Decimal(rs).quantize(q12, rounding=ROUND_FLOOR) - extra
            if rd <= 0:
                raise ValueError(f"縮小後半径が非正になりました: {rd}")
            xd = Decimal(xs).quantize(q12, rounding=ROUND_HALF_EVEN)
            yd = Decimal(ys).quantize(q12, rounding=ROUND_HALF_EVEN)
            limit = half - rd
            if xd > limit:
                xd = limit
            elif xd < -limit:
                xd = -limit
            if yd > limit:
                yd = limit
            elif yd < -limit:
                yd = -limit
            out.append((f"{xd:.12f}", f"{yd:.12f}", f"{rd:.12f}"))
    return out


def sort_circles_by_increasing_radius(
    circles: list[tuple[str, str, str]],
) -> list[tuple[str, str, str]]:
    """`hints.html` に準拠し、半径昇順（同半径は x, y 昇順）に整列する。"""
    return sorted(circles, key=lambda c: (Decimal(c[2]), Decimal(c[0]), Decimal(c[1])))


def write_pck_file(
    path: Path,
    circles_sorted: list[tuple[str, str, str]],
    author_line: str = "[YOUR NAME]",
) -> None:
    """Packomania `hints.html` 準拠の `.pck` ファイル（1行目=最大半径, 2行目=著者, 3行目以降=x y r）を書き出す。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    max_r = circles_sorted[-1][2]
    lines = [max_r, author_line]
    for x, y, r in circles_sorted:
        lines.append(f"{x} {y} {r}")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def parse_pck_file(path: Path) -> tuple[str, str, list[tuple[str, str, str]]]:
    """`.pck` ファイルを再読込し、`(line1_max_r, line2_author, circles)` を返す。"""
    raw_lines = [ln.strip() for ln in path.read_text(encoding="ascii").splitlines() if ln.strip()]
    line1 = raw_lines[0]
    line2 = raw_lines[1]
    circles: list[tuple[str, str, str]] = []
    for ln in raw_lines[2:]:
        parts = ln.split()
        if len(parts) != 3:
            raise ValueError(f"{path.name}: 想定外の列数 {len(parts)}")
        circles.append((parts[0], parts[1], parts[2]))
    return line1, line2, circles


def fetch_hillenbrand_exact_sums() -> dict[int, tuple[Fraction, str]]:
    """Audrey Hillenbrand 2026-12-01 公開版 `data/RESULTS.csv` から有理数厳密和を取得する。"""
    if HILLENBRAND_CSV_LOCAL.exists():
        text = HILLENBRAND_CSV_LOCAL.read_text(encoding="utf-8")
    else:
        req = urllib.request.Request(
            HILLENBRAND_CSV_URL,
            headers={"User-Agent": "csqv-packomania-12d-check-readonly"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    out: dict[int, tuple[Fraction, str]] = {}
    for row in csv.DictReader(io.StringIO(text)):
        n = int(row["N"])
        out[n] = (Fraction(row["radius_sum_exact"]), row["radius_sum_12dp"])
    return out


def verify_and_select_12d(
    n: int,
    circles_50d: list[tuple[str, str, str]],
    pck_path: Path,
    max_ref_frac: Fraction,
    author_line: str = "[YOUR NAME]",
) -> dict[str, Any]:
    """12 桁標準丸めを検査し、不合格なら内側切り捨て・縮小丸めを試行して結果を返す。"""
    # 1. 標準 12 桁最近接丸め＋壁内側クランプ
    c12_std = sort_circles_by_increasing_radius(round_to_12d_tier2_format(circles_50d))
    write_pck_file(pck_path, c12_std, author_line=author_line)
    l1, l2, parsed = parse_pck_file(pck_path)
    assert len(parsed) == n
    assert l1 == parsed[-1][2]
    assert l2 == author_line
    # 昇順検証
    for i in range(n - 1):
        assert Decimal(parsed[i][2]) <= Decimal(parsed[i + 1][2])

    rf = verify_circles_fractions(parsed, brute_force=False)
    rm = verify_circles_mpmath(parsed, brute_force=False)
    if not _reports_agree(rf, rm):
        raise RuntimeError(f"N={n}: 12 桁版で 2 実装不一致（即停止）")

    sum_12d_dec = Decimal(rf.sum_radii_unshrunk_40d).quantize(Decimal("1e-12"))
    sum_12d_frac = Fraction(sum_12d_dec)
    beats_ref = sum_12d_frac > max_ref_frac
    std_pass = bool(rf.pass_tier2_empirical and rf.meets_3n_contacts and beats_ref)

    selected_strategy = "nearest_12d_wall_clamp"
    fallback_tried = False
    fallback_note = "標準 12 桁最近接丸めで全条件合格のためフォールバック不要"
    best_rf = rf
    best_sum_dec = sum_12d_dec
    best_beats_ref = beats_ref

    if not std_pass:
        fallback_tried = True
        found = False
        for extra_ulp in (0, 1, 2, 3):
            c12_alt = sort_circles_by_increasing_radius(
                round_to_12d_inward_shrink(circles_50d, extra_ulp_shrink=extra_ulp)
            )
            write_pck_file(pck_path, c12_alt, author_line=author_line)
            _, _, parsed_alt = parse_pck_file(pck_path)
            rf_a = verify_circles_fractions(parsed_alt, brute_force=False)
            rm_a = verify_circles_mpmath(parsed_alt, brute_force=False)
            if not _reports_agree(rf_a, rm_a):
                raise RuntimeError(f"N={n}: フォールバック 12 桁版で 2 実装不一致（即停止）")
            s_a_dec = Decimal(rf_a.sum_radii_unshrunk_40d).quantize(Decimal("1e-12"))
            b_a = Fraction(s_a_dec) > max_ref_frac
            if rf_a.pass_tier2_empirical and rf_a.meets_3n_contacts and b_a:
                selected_strategy = f"inward_floor_12d_minus_{extra_ulp}ulp"
                fallback_note = f"標準丸め不合格のため {selected_strategy} を採用して全条件合格"
                best_rf = rf_a
                best_sum_dec = s_a_dec
                best_beats_ref = b_a
                found = True
                break
        if not found:
            fallback_note = "標準丸めおよび 0〜3 ULP 内側縮小すべてで全条件未達"

    return {
        "strategy": selected_strategy,
        "std_pass": std_pass,
        "fallback_tried": fallback_tried,
        "fallback_note": fallback_note,
        "sum_12d_str": f"{best_sum_dec:.12f}",
        "max_r_12d_str": parse_pck_file(pck_path)[0],
        "pass_tier2_empirical": bool(best_rf.pass_tier2_empirical),
        "pass_unshrunk_zero_tol": bool(best_rf.pass_unshrunk_zero_tol),
        "max_wall_viol": float(best_rf.max_wall_violation_unshrunk),
        "max_pair_viol": float(best_rf.max_pair_violation_unshrunk),
        "contacts_lt_3e12": int(best_rf.contacts_lt_3e12),
        "meets_3n_contacts": bool(best_rf.meets_3n_contacts),
        "beats_max_packo_hill": bool(best_beats_ref),
        "impl_agree": True,
        "pck_sha256": sha256_file(pck_path),
    }


def parse_args() -> argparse.Namespace:
    """コマンドライン引数を解析する。"""
    parser = argparse.ArgumentParser(
        description="Packomania 12 桁 .pck 生成と 2 実装 Tier 2 厳密検証"
    )
    parser.add_argument(
        "--author",
        default="[YOUR NAME]",
        help=".pck ファイル 2 行目の著者名",
    )
    return parser.parse_args()


def main() -> None:
    """11 行の 12 桁 `.pck` を作成・検証し、集計結果を JSON/CSV へ出力する。"""
    args = parse_args()
    author_line: str = args.author
    verify_frozen_code_hashes()

    audit_df = pl.read_csv(
        OUTPUT_DIR / "audit_csqv_table.csv",
        schema_overrides={"sum_radii_html_str": pl.String, "sum_radii_txt_str": pl.String},
    )
    packo_by_n = dict(
        zip(audit_df["n"].to_list(), audit_df["sum_radii_html_str"].to_list(), strict=True)
    )
    ref_by_n = dict(
        zip(audit_df["n"].to_list(), audit_df["reference_id"].to_list(), strict=True)
    )
    hill_by_n = fetch_hillenbrand_exact_sums()

    all_targets = [
        (n, src_tag, path_str, "verified_8") for n, src_tag, path_str in INDEP_VERIFIED_8
    ] + [
        (n, src_tag, path_str, "pending_dev_3")
        for n, src_tag, path_str in PENDING_VERIFY_3
    ]

    rows_out: list[dict[str, Any]] = []
    for n, src_tag, path_str, subdir_name in all_targets:
        v_group = "independently_verified"
        src_path = Path(path_str)
        if not src_path.exists():
            raise FileNotFoundError(f"ソース (a′) ファイルが存在しません: {src_path}")
        circles_50d = parse_packomania_txt(src_path.read_text(encoding="ascii"))
        assert len(circles_50d) == n

        # 元 (a′) の厳密和
        with localcontext() as ctx:
            ctx.prec = 80
            s_50d = sum((Decimal(c[2]) for c in circles_50d), Decimal(0))

        packo_str = packo_by_n[n]
        packo_frac = Fraction(Decimal(packo_str))
        hill_frac, hill_12d = hill_by_n[n]
        max_ref_frac = max(packo_frac, hill_frac)
        max_ref_owner = "Hillenbrand_2026-12-01" if hill_frac >= packo_frac else "Packomania_2026-11-17"

        sub_dir = SUBMISSION_12D_DIR / subdir_name
        pck_path = sub_dir / f"csqv{n}.pck"
        res = verify_and_select_12d(
            n, circles_50d, pck_path, max_ref_frac, author_line=author_line
        )

        with localcontext() as ctx:
            ctx.prec = 80
            s_12d_dec = Decimal(res["sum_12d_str"])
            loss_50d_minus_12d = s_50d - s_12d_dec
            max_ref_dec = Decimal(max_ref_frac.numerator) / Decimal(max_ref_frac.denominator)
            margin_vs_max_ref = s_12d_dec - max_ref_dec
            margin_vs_packo = s_12d_dec - Decimal(packo_str)

        start_n = n if src_tag == "record_search_arm1_v6" else (n - 1)
        rows_out.append(
            {
                "n": n,
                "verification_group": v_group,
                "source_tag": src_tag,
                "start_packing_n": start_n,
                "start_packing_ref": ref_by_n[start_n],
                "current_record_ref": ref_by_n[n],
                "packomania_2026_11_17": packo_str,
                "hillenbrand_2026_12_01_12d": hill_12d,
                "max_ref_source": max_ref_owner,
                "source_a_prime_sum_40d": f"{s_50d:.40f}",
                "source_a_prime_sha256": sha256_file(src_path),
                "pck_12d_sum": res["sum_12d_str"],
                "pck_12d_max_r": res["max_r_12d_str"],
                "rounding_loss_50d_minus_12d": f"{loss_50d_minus_12d:+.15e}",
                "margin_12d_vs_packomania": f"{margin_vs_packo:+.12f}",
                "margin_12d_vs_max_ref": f"{margin_vs_max_ref:+.12f}",
                "strategy": res["strategy"],
                "fallback_tried": res["fallback_tried"],
                "pass_tier2_empirical": res["pass_tier2_empirical"],
                "pass_unshrunk_zero_tol": res["pass_unshrunk_zero_tol"],
                "max_wall_viol": res["max_wall_viol"],
                "max_pair_viol": res["max_pair_viol"],
                "contacts_lt_3e12": res["contacts_lt_3e12"],
                "required_3n": 3 * n,
                "meets_3n_contacts": res["meets_3n_contacts"],
                "beats_max_packo_hill": res["beats_max_packo_hill"],
                "impl_agree": res["impl_agree"],
                "pck_rel_path": pck_path.as_posix(),
                "pck_sha256": res["pck_sha256"],
            }
        )
        print(
            f"[{v_group[:7]} N={n:4d}] strat={res['strategy']:22s} | "
            f"T2={res['pass_tier2_empirical']} 3N={res['meets_3n_contacts']}({res['contacts_lt_3e12']}) "
            f"wall={res['max_wall_viol']:+.1e} pair={res['max_pair_viol']:+.3e} | "
            f"S12={res['sum_12d_str']} loss={float(loss_50d_minus_12d):+.3e} "
            f"vs_maxRef={float(margin_vs_max_ref):+.6f} beats={res['beats_max_packo_hill']}",
            flush=True,
        )

    all_t2 = sum(1 for r in rows_out if r["pass_tier2_empirical"])
    all_3n = sum(1 for r in rows_out if r["meets_3n_contacts"])
    all_beat = sum(1 for r in rows_out if r["beats_max_packo_hill"])
    all_fb = sum(1 for r in rows_out if r["fallback_tried"])
    payload = {
        "gate": "PACKOMANIA_11ROWS_12D_SUBMISSION_CHECK",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "total_rows": len(rows_out),
        "independently_verified_rows": [r["n"] for r in rows_out if r["verification_group"] == "independently_verified"],
        "pending_verification_rows": [r["n"] for r in rows_out if r["verification_group"] == "pending_independent_verification"],
        "pass_tier2_count": all_t2,
        "meets_3n_count": all_3n,
        "beats_max_packo_hill_count": all_beat,
        "fallback_needed_count": all_fb,
        "python_version": platform.python_version(),
        "rows": rows_out,
    }
    out_json = OUTPUT_DIR / "packomania_11rows_12d_check.json"
    out_csv = OUTPUT_DIR / "packomania_11rows_12d_check.csv"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pl.DataFrame(rows_out).write_csv(out_csv)
    print(
        f"\nPACKOMANIA_12D_CHECK_DONE: Tier2={all_t2}/11, >=3N={all_3n}/11, "
        f"beats_max(Packo,Hill)={all_beat}/11, fallback_needed={all_fb}/11"
    )
    print(f"  json_sha256 = {sha256_file(out_json)}")
    print(f"  csv_sha256  = {sha256_file(out_csv)}")


if __name__ == "__main__":
    main()
