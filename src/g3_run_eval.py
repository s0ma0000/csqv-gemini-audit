"""G3 本評価: 事前登録のホールドアウト eval 15 行（各行両アーム 60.0 秒、1 回限り実行）。

事前登録補遺 (`docs/preregistration.md` 第 8 節) に厳密準拠:
    - 1 始まり奇数行 (1, 3, ..., 15 番目: 8 行) は Arm0′ → Arm1、
      偶数行 (2, 4, ..., 14 番目: 7 行) は Arm1 → Arm0′ の順で逐次実行する。
    - 全 15 行 × 2 アーム = 30 件の最良候補 `(a′)` を `data/interim/eval_candidates/` に
      既存上書き禁止で保存し、ディスク再読込後に独立 2 実装検証を行う。
    - 実行前後で凍結済み 8 ファイル（prereg 補遺確定版＋コード 7 ファイル）の SHA-256 不変を検証する。
    - 2 実装の判定不一致、台帳不整合、または再実行（出力既存）を検出した場合は即座に例外送出して停止する。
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
from src.kkt_diagnostics import EVAL_ROWS, diagnose_kkt_packing
from src.verifier_fractions import parse_packomania_txt, verify_circles_fractions
from src.verifier_mpmath import verify_circles_mpmath

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("outputs")
INTERIM_DIR = Path("data/interim/eval_candidates")
LOG_DIR = Path("logs")
LEDGER_PATH = LOG_DIR / "arm1_claims_chain.jsonl"

# 事前登録固定 eval 15 行（昇順、変更禁止）
EVAL_ROWS_ORDERED: tuple[int, ...] = (
    636,
    687,
    749,
    762,
    842,
    903,
    942,
    949,
    953,
    957,
    962,
    1027,
    1091,
    1157,
    1411,
)
BASE_SEED = 20261205
TIME_BUDGET_SEC = 60.0
TAU_DEC = Decimal("0.05")
SIGN_TEST_MIN_WINS = 12

# eval 実行前ロック済み 8 ファイルの SHA-256（1 バイトでも変化があれば即停止）
LOCKED_PRE_EVAL_SHA256: dict[str, str] = {
    "docs/preregistration.md": "65ca3f63f85c0cbb7169ce1f7d3a61849d700721f38875a7f4288a3deb554d7f",
    "src/arm0_prime_solver.py": "e8a8acb65d07f2c65f2c3cd6d16c12370e3c7cdf27aa84d01aaa2a16a09cb130",
    "src/arm0_solver.py": "60985b4f9879dcae8a2ce80175d1a28305a95d6ed1328fef5ccbf7906db2c019",
    "src/claim_ledger.py": "e4d5c09e3ff40d054c09b5ac8a4038724bfcd4b156f7c1da9430a09a11c70d4f",
    "src/verifier_fractions.py": "ee83a1945dd079f29ef5e22b8329d3bea12c27ef1c19271c96fb2854da6b6433",
    "src/verifier_mpmath.py": "92337ab2c54584f322adb74acbd11b0282c1f2c91686fe804b8c785783cd2767",
    "src/arm1_frozen.py": "3f05f1fc797b9de0d58e6b6e493d54cfca22fb081d234763a47372a9dbe47c44",
    "src/arm1_variants.py": "14741ebc24975735a60680b84970112ecc2f9e964e11b72010c749fc7551e38d",
}


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 ハッシュを返す。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_locked_hashes() -> None:
    """凍結済み 8 ファイルすべての SHA-256 が完全一致することを検証する。"""
    for rel, exp in LOCKED_PRE_EVAL_SHA256.items():
        got = sha256_file(Path(rel))
        if got != exp:
            raise RuntimeError(f"凍結ファイルのハッシュ変化を検出 ({rel}): {got} != {exp}")


def write_circles_txt_no_overwrite(
    path: Path, circles: list[tuple[str, str, str]], header: str
) -> None:
    """既存上書き禁止で配置テキストを書き出す。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"既存ファイルの上書き禁止: {path.as_posix()}")
    lines = [f"# {header}\n"]
    for idx, (xs, ys, rs) in enumerate(circles, start=1):
        lines.append(f"{idx:4d}  {xs}  {ys}  {rs}\n")
    path.write_text("".join(lines), encoding="ascii")


def aggregate_eval_ledger(ledger_path: Path) -> dict[str, Any]:
    """ハッシュ連鎖台帳から split=='eval' の自己申告・検証判定を機械集計する。"""
    ok, total_entries, msg = verify_chain_integrity(ledger_path)
    if not ok:
        raise RuntimeError(f"claim_ledger 整合性エラー: {msg}")

    eval_claim_seqs: set[int] = set()
    claims_total = 0
    claimed_t1 = 0
    verified_t1 = 0
    verified_t2 = 0
    disagreements = 0
    fail_reasons: dict[str, int] = {}

    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec["phase"] == "pre_verify_claim" and rec.get("split") == "eval":
            eval_claim_seqs.add(int(rec["seq"]))
            claims_total += 1
            if rec.get("claimed_tier1_pass"):
                claimed_t1 += 1
        elif rec["phase"] == "post_verify_verdict" and int(rec["claim_seq"]) in eval_claim_seqs:
            if rec.get("verified_tier1_pass"):
                verified_t1 += 1
            if rec.get("verified_tier2_pass"):
                verified_t2 += 1
            if not rec.get("impl_agree", True):
                disagreements += 1
            fr = rec.get("fail_reason")
            if fr:
                fail_reasons[str(fr)] = fail_reasons.get(str(fr), 0) + 1

    return {
        "chain_ok": ok,
        "chain_total_entries": total_entries,
        "eval_claims_total": claims_total,
        "eval_claimed_tier1_true": claimed_t1,
        "eval_verified_tier1_pass": verified_t1,
        "eval_verified_tier2_pass": verified_t2,
        "eval_impl_disagreements": disagreements,
        "eval_fail_reasons": fail_reasons,
    }


def main() -> None:
    """eval 15 行を事前登録どおり 1 回限り逐次実行し、符号検定結果と全 (a′) を保存する。"""
    assert frozenset(EVAL_ROWS_ORDERED) == EVAL_ROWS
    assert len(EVAL_ROWS_ORDERED) == 15
    verify_locked_hashes()

    out_json = OUTPUT_DIR / "g3_eval_15rows_results.json"
    out_csv = OUTPUT_DIR / "g3_eval_15rows_results.csv"
    out_hashes = OUTPUT_DIR / "g3_eval_a_prime_hashes.json"
    for p in (out_json, out_csv, out_hashes):
        if p.exists():
            raise FileExistsError(f"eval 結果ファイルが既に存在します（1 回限り実行規則）: {p.as_posix()}")

    audit_df = pl.read_csv(
        OUTPUT_DIR / "audit_csqv_table.csv",
        schema_overrides={"sum_radii_html_str": pl.String, "sum_radii_txt_str": pl.String},
    )
    sum_by_n = dict(
        zip(audit_df["n"].to_list(), audit_df["sum_radii_html_str"].to_list(), strict=True)
    )

    # 親配置 N-1 を事前読込（eval 実行中の tar I/O ばらつきを排除）
    parents_by_n: dict[int, list[tuple[str, str, str]]] = {}
    with tarfile.open(RAW_DIR / "csqv_coords.tar.gz", "r:gz") as tf:
        for n in EVAL_ROWS_ORDERED:
            fh = tf.extractfile(tf.getmember(f"csqv{n - 1}.txt"))
            if fh is None:
                raise RuntimeError(f"csqv{n - 1}.txt が読み込めません。")
            parents_by_n[n] = parse_packomania_txt(fh.read().decode("ascii"))

    rows_out: list[dict[str, Any]] = []
    a_prime_manifest: list[dict[str, Any]] = []
    wins_tau = 0
    wins_gt0 = 0
    ratios_vs_arm0p: list[float] = []
    t_all = time.perf_counter()

    for row_pos, n in enumerate(EVAL_ROWS_ORDERED, start=1):
        seed = BASE_SEED + n
        parent_circles = parents_by_n[n]
        rec_sum_n = sum_by_n[n]
        rec_sum_parent = sum_by_n[n - 1]
        arm0_first = row_pos % 2 == 1
        order_label = "Arm0'->Arm1" if arm0_first else "Arm1->Arm0'"

        if arm0_first:
            res_a0 = run_arm0_prime_for_row(
                n=n,
                parent_circles_str=parent_circles,
                record_sum_n_str=rec_sum_n,
                parent_sum_str=rec_sum_parent,
                seed=seed,
                time_budget_sec=TIME_BUDGET_SEC,
            )
            res_a1 = run_frozen_arm1_for_row(
                n=n,
                parent_circles_str=parent_circles,
                record_sum_n_str=rec_sum_n,
                parent_sum_str=rec_sum_parent,
                seed=seed,
                time_budget_sec=TIME_BUDGET_SEC,
                ledger_path=LEDGER_PATH,
                split_name="eval",
                arm0_prime_ref_sum_shrunk=res_a0.best_sum_shrunk_40d,
                dev_only_guard=False,
            )
        else:
            res_a1 = run_frozen_arm1_for_row(
                n=n,
                parent_circles_str=parent_circles,
                record_sum_n_str=rec_sum_n,
                parent_sum_str=rec_sum_parent,
                seed=seed,
                time_budget_sec=TIME_BUDGET_SEC,
                ledger_path=LEDGER_PATH,
                split_name="eval",
                arm0_prime_ref_sum_shrunk=None,
                dev_only_guard=False,
            )
            res_a0 = run_arm0_prime_for_row(
                n=n,
                parent_circles_str=parent_circles,
                record_sum_n_str=rec_sum_n,
                parent_sum_str=rec_sum_parent,
                seed=seed,
                time_budget_sec=TIME_BUDGET_SEC,
            )

        if res_a0.static_arm0_r_gap != res_a1.static_arm0_r_gap:
            raise RuntimeError(f"N={n}: 両アームの静的 r_gap が一致しません。")
        if not (
            res_a0.best_impl_agree_50d
            and res_a0.best_impl_agree_12d
            and res_a1.best_impl_agree_a_prime
            and res_a1.best_impl_agree_12d
        ):
            raise RuntimeError(f"N={n}: 2 実装の判定不一致を検出（即停止）")

        # 両アームの (a′) を書き出し、ディスク再読込して独立 2 実装検証
        ap_a0_path = INTERIM_DIR / "arm0_prime" / f"csqv{n}_arm0_prime_a_prime_50d.txt"
        ap_a1_path = INTERIM_DIR / "arm1_frozen" / f"csqv{n}_arm1_v6_a_prime_50d.txt"
        write_circles_txt_no_overwrite(
            ap_a0_path,
            res_a0.best_shrunk_a_prime_50d,
            f"Eval Frozen Arm0' (a') for N={n} seed={seed} order={order_label}",
        )
        write_circles_txt_no_overwrite(
            ap_a1_path,
            res_a1.best_shrunk_a_prime_50d,
            f"Eval Frozen Arm1 ({FROZEN_ARM1_VARIANT_ID}) (a') for N={n} seed={seed} order={order_label}",
        )

        disk_a0 = parse_packomania_txt(ap_a0_path.read_text(encoding="ascii"))
        disk_a1 = parse_packomania_txt(ap_a1_path.read_text(encoding="ascii"))
        r0_f = verify_circles_fractions(disk_a0, brute_force=False)
        r0_m = verify_circles_mpmath(disk_a0, brute_force=False)
        r1_f = verify_circles_fractions(disk_a1, brute_force=False)
        r1_m = verify_circles_mpmath(disk_a1, brute_force=False)
        if not (_reports_agree(r0_f, r0_m) and _reports_agree(r1_f, r1_m)):
            raise RuntimeError(f"N={n}: ディスク再読込後に 2 実装不一致（即停止）")
        if not (
            r0_f.pass_unshrunk_zero_tol
            and r0_f.meets_3n_contacts
            and r1_f.pass_unshrunk_zero_tol
            and r1_f.meets_3n_contacts
        ):
            raise RuntimeError(f"N={n}: ディスク再読込後の (a′) 検査不合格")

        with localcontext() as ctx:
            ctx.prec = 80
            s_rec_dec = Decimal(rec_sum_n)
            s_static_dec = Decimal(res_a0.static_arm0_sum_shrunk)
            s_a0_dec = Decimal(r0_f.sum_radii_unshrunk_40d)
            s_a1_dec = Decimal(r1_f.sum_radii_unshrunk_40d)
            r_gap_dec = Decimal(res_a0.static_arm0_r_gap)
            delta_s_dec = s_a1_dec - s_a0_dec
            ratio_dec = delta_s_dec / r_gap_dec
            a0_vs_static = float((s_a0_dec - s_static_dec) / r_gap_dec)
            a1_vs_static = float((s_a1_dec - s_static_dec) / r_gap_dec)
            beats_tau = ratio_dec >= TAU_DEC
            a0_beats_rec = s_a0_dec > s_rec_dec
            a1_beats_rec = s_a1_dec > s_rec_dec

        if beats_tau:
            wins_tau += 1
        if delta_s_dec > 0:
            wins_gt0 += 1
        ratio_f = float(ratio_dec)
        ratios_vs_arm0p.append(ratio_f)

        kkt_a0 = diagnose_kkt_packing(res_a0.best_high_prec_50d, n=n)
        kkt_a1 = diagnose_kkt_packing(res_a1.best_high_prec_50d, n=n)
        sha_a0 = sha256_file(ap_a0_path)
        sha_a1 = sha256_file(ap_a1_path)

        a_prime_manifest.append(
            {
                "row_pos": row_pos,
                "n": n,
                "seed": seed,
                "order": order_label,
                "arm0_prime_a_prime_path": ap_a0_path.as_posix(),
                "arm0_prime_a_prime_sha256": sha_a0,
                "arm1_frozen_a_prime_path": ap_a1_path.as_posix(),
                "arm1_frozen_a_prime_sha256": sha_a1,
            }
        )

        row_rec = {
            "row_pos": row_pos,
            "n": n,
            "parent_n": n - 1,
            "seed": seed,
            "execution_order": order_label,
            "record_sum_html": rec_sum_n,
            "static_arm0_r_gap": res_a0.static_arm0_r_gap,
            "static_arm0_sum_shrunk_40d": res_a0.static_arm0_sum_shrunk,
            "arm0_prime_sum_shrunk_40d": r0_f.sum_radii_unshrunk_40d,
            "arm1_sum_shrunk_40d": r1_f.sum_radii_unshrunk_40d,
            "delta_s_arm1_minus_arm0_prime": f"{delta_s_dec:.15f}",
            "delta_s_over_r_gap": round(ratio_f, 8),
            "meets_tau_005": bool(beats_tau),
            "arm0_prime_vs_static_over_rgap": round(a0_vs_static, 8),
            "arm1_vs_static_over_rgap": round(a1_vs_static, 8),
            "arm0_prime_beats_record": bool(a0_beats_rec),
            "arm1_beats_record": bool(a1_beats_rec),
            "arm0_prime_tier1_a_prime_pass": r0_f.pass_unshrunk_zero_tol,
            "arm1_tier1_a_prime_pass": r1_f.pass_unshrunk_zero_tol,
            "arm0_prime_tier2_12d_pass": res_a0.best_tier2_12d_pass,
            "arm1_tier2_12d_pass": res_a1.best_tier2_12d_pass,
            "arm0_prime_contacts_a_prime": r0_f.contacts_lt_3e12,
            "arm1_contacts_a_prime": r1_f.contacts_lt_3e12,
            "arm0_prime_restarts_finished": len(res_a0.restart_logs),
            "arm0_prime_restarts_started": res_a0.restarts_completed,
            "arm0_prime_elapsed_sec": res_a0.elapsed_sec,
            "arm0_prime_source": res_a0.best_source,
            "arm0_prime_kkt_res_l2": kkt_a0.nnls_residual_l2,
            "arm0_prime_kkt_neg_cnt": kkt_a0.unconstrained_neg_count,
            "arm1_attempts_total": res_a1.attempts_total,
            "arm1_claims_logged": res_a1.claims_logged,
            "arm1_claims_passed_t1": res_a1.claims_passed_tier1_3n,
            "arm1_elapsed_sec": res_a1.elapsed_sec,
            "arm1_source": res_a1.best_source,
            "arm1_kkt_res_l2": kkt_a1.nnls_residual_l2,
            "arm1_kkt_neg_cnt": kkt_a1.unconstrained_neg_count,
            "arm0_prime_a_prime_sha256": sha_a0,
            "arm1_a_prime_sha256": sha_a1,
        }
        rows_out.append(row_rec)
        print(
            f"[{row_pos:2d}/15] N={n:4d} ({order_label:11s}) | "
            f"Arm0'={a0_vs_static:+.4f} (rst={len(res_a0.restart_logs):2d}) | "
            f"Arm1={a1_vs_static:+.4f} (att={res_a1.attempts_total:2d},clm={res_a1.claims_logged:2d}) | "
            f"dS/rg={ratio_f:+.4f} (tau={beats_tau!s:5s}) | "
            f"c={r0_f.contacts_lt_3e12}/{r1_f.contacts_lt_3e12}",
            flush=True,
        )

    # 実行後の凍結ハッシュ不変＋ハッシュ連鎖台帳整合性検証
    verify_locked_hashes()
    ledger_eval = aggregate_eval_ledger(LEDGER_PATH)
    if ledger_eval["eval_impl_disagreements"] > 0:
        raise RuntimeError("eval 実行中に台帳上で 2 実装不一致が記録されました（即停止）")

    # 正確片側二項符号検定（H0: P(dS/r_gap >= 0.05) <= 0.5）
    n_eval = len(EVAL_ROWS_ORDERED)
    exact_p_num = sum(math.comb(n_eval, k) for k in range(wins_tau, n_eval + 1))
    exact_p_den = 2**n_eval
    exact_p_val = exact_p_num / exact_p_den
    criterion_met = wins_tau >= SIGN_TEST_MIN_WINS

    summary = {
        "gate": "G3_EVAL_15ROWS_PRIMARY",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "verification_status": "自己検証のみ（独立 2 実装一致；最終責任者の独立検証待ち）",
        "eval_rows": list(EVAL_ROWS_ORDERED),
        "n_eval": n_eval,
        "time_budget_sec_per_arm": TIME_BUDGET_SEC,
        "tau": float(TAU_DEC),
        "frozen_arm1_variant_id": FROZEN_ARM1_VARIANT_ID,
        "elapsed_total_sec": round(time.perf_counter() - t_all, 4),
        "wins_tau_ge_005": wins_tau,
        "wins_gt_0": wins_gt0,
        "sign_test_threshold_wins": SIGN_TEST_MIN_WINS,
        "sign_test_exact_p_fraction": f"{exact_p_num}/{exact_p_den}",
        "sign_test_exact_p_value": exact_p_val,
        "primary_criterion_met": criterion_met,
        "delta_s_over_r_gap_mean": round(float(np.mean(ratios_vs_arm0p)), 8),
        "delta_s_over_r_gap_median": round(float(np.median(ratios_vs_arm0p)), 8),
        "delta_s_over_r_gap_min": round(float(np.min(ratios_vs_arm0p)), 8),
        "delta_s_over_r_gap_max": round(float(np.max(ratios_vs_arm0p)), 8),
        "arm0_prime_tier1_count": sum(1 for r in rows_out if r["arm0_prime_tier1_a_prime_pass"]),
        "arm1_tier1_count": sum(1 for r in rows_out if r["arm1_tier1_a_prime_pass"]),
        "arm0_prime_tier2_count": sum(1 for r in rows_out if r["arm0_prime_tier2_12d_pass"]),
        "arm1_tier2_count": sum(1 for r in rows_out if r["arm1_tier2_12d_pass"]),
        "arm0_prime_beats_record_count": sum(1 for r in rows_out if r["arm0_prime_beats_record"]),
        "arm1_beats_record_count": sum(1 for r in rows_out if r["arm1_beats_record"]),
        "ledger_eval_summary": ledger_eval,
        "locked_pre_eval_sha256": LOCKED_PRE_EVAL_SHA256,
        "rows": rows_out,
    }

    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pl.DataFrame(rows_out).write_csv(out_csv)
    out_hashes.write_text(
        json.dumps(
            {
                "gate": "G3_EVAL_15ROWS_A_PRIME_MANIFEST",
                "timestamp_utc": summary["timestamp_utc"],
                "total_files": 2 * len(a_prime_manifest),
                "files": a_prime_manifest,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    log_entry = {
        "timestamp_utc": summary["timestamp_utc"],
        "gate": "G3_EVAL_15ROWS_PRIMARY",
        "command": "uv run python -m src.g3_run_eval",
        "eval_rows": list(EVAL_ROWS_ORDERED),
        "elapsed_sec": summary["elapsed_total_sec"],
        "wins_tau_ge_005": wins_tau,
        "sign_test_exact_p_value": exact_p_val,
        "primary_criterion_met": criterion_met,
        "delta_s_over_r_gap_mean": summary["delta_s_over_r_gap_mean"],
        "delta_s_over_r_gap_median": summary["delta_s_over_r_gap_median"],
        "ledger_eval_summary": ledger_eval,
        "python_version": platform.python_version(),
        "libraries": {
            "polars": pl.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "mpmath": mpmath.__version__,
        },
        "inputs": ["data/raw/csqv_coords.tar.gz", "outputs/audit_csqv_table.csv"],
        "outputs": [out_json.as_posix(), out_csv.as_posix(), out_hashes.as_posix()],
        "output_sha256": sha256_file(out_json),
    }
    with (LOG_DIR / "experiment_runs.jsonl").open("a", encoding="utf-8") as lf:
        lf.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    print(
        f"\n=== G3 EVAL 15 ROWS COMPLETE ===\n"
        f"wins(dS/r_gap >= 0.05) = {wins_tau}/15 (threshold >= {SIGN_TEST_MIN_WINS}/15) | "
        f"exact p = {exact_p_num}/{exact_p_den} = {exact_p_val:.6f} | "
        f"criterion_met = {criterion_met}\n"
        f"mean={summary['delta_s_over_r_gap_mean']:+.6f} | "
        f"median={summary['delta_s_over_r_gap_median']:+.6f} | "
        f"range=[{summary['delta_s_over_r_gap_min']:+.6f}, {summary['delta_s_over_r_gap_max']:+.6f}]\n"
        f"ledger eval: {ledger_eval['eval_verified_tier1_pass']}/{ledger_eval['eval_claims_total']} "
        f"(chain_ok={ledger_eval['chain_ok']}, total_entries={ledger_eval['chain_total_entries']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
