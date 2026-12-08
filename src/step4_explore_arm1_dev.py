"""Step 4: dev 8 行のみで Arm1 変種（最大 10 変種、締切 12/8 23:59 JST）を探索・記録するランナー。

禁止事項順守:
    - `assert_dev_only(n)` により eval 15 行へのアクセスを厳格に遮断。
    - 実行前後で凍結済み 6 ファイルの SHA-256 不変を自動検査。
    - 全 Arm1 候補を検証前に `logs/arm1_claims_chain.jsonl` へハッシュ連鎖記録し、
      実行後に台帳の改ざん・整合性を `verify_chain_integrity` で確認する。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import tarfile
import time
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import mpmath
import numpy as np
import polars as pl
import scipy

from src.arm0_solver import _reports_agree
from src.arm1_variants import VerifierDisagreementError, run_arm1_variant_for_row
from src.claim_ledger import verify_chain_integrity
from src.kkt_diagnostics import DEV_ROWS, assert_dev_only, diagnose_kkt_packing
from src.verifier_fractions import parse_packomania_txt, verify_circles_fractions
from src.verifier_mpmath import verify_circles_mpmath

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("outputs")
INTERIM_DIR = Path("data/interim/dev_candidates")
LOG_DIR = Path("logs")
LEDGER_PATH = LOG_DIR / "arm1_claims_chain.jsonl"

BASE_SEED = 20261205
TIME_BUDGET_SEC = 60.0
TAU = 0.05
MAX_DEV_VARIANTS = 10
JST = timezone(timedelta(hours=9))
DEV_DEADLINE_JST = datetime(2026, 12, 8, 23, 59, 0, tzinfo=JST)

# Step 1 で凍結した 6 ファイルの SHA-256（変化があれば即停止）
FROZEN_EXPECTED_SHA256: dict[str, str] = {
    "docs/preregistration.md": "3f98b75feacc214bd43fb4a761a02771ef1c8765696b49496143a14583a92970",
    "src/arm0_prime_solver.py": "e8a8acb65d07f2c65f2c3cd6d16c12370e3c7cdf27aa84d01aaa2a16a09cb130",
    "src/arm0_solver.py": "60985b4f9879dcae8a2ce80175d1a28305a95d6ed1328fef5ccbf7906db2c019",
    "src/claim_ledger.py": "e4d5c09e3ff40d054c09b5ac8a4038724bfcd4b156f7c1da9430a09a11c70d4f",
    "src/verifier_fractions.py": "ee83a1945dd079f29ef5e22b8329d3bea12c27ef1c19271c96fb2854da6b6433",
    "src/verifier_mpmath.py": "92337ab2c54584f322adb74acbd11b0282c1f2c91686fe804b8c785783cd2767",
}


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 ハッシュを返す。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_hashes() -> None:
    """凍結済み 6 ファイルの SHA-256 が 1 バイトも変化していないことを検証する。"""
    for rel, exp in FROZEN_EXPECTED_SHA256.items():
        got = sha256_file(Path(rel))
        if got != exp:
            raise RuntimeError(f"凍結済みファイルのハッシュ変化を検出 ({rel}): {got} != {exp}")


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
    """指定された Arm1 変種群を dev 8 行で順次実行し、結果を保存・集計する。"""
    parser = argparse.ArgumentParser(description="dev 8 行で Arm1 変種を探索する（eval 禁止）")
    parser.add_argument(
        "--variants",
        type=str,
        required=True,
        help="実行する変種 ID のカンマ区切り（例: v1_kkt_patch,v2_mech_track）",
    )
    args = parser.parse_args()

    verify_frozen_hashes()
    now_jst = datetime.now(JST)
    if now_jst > DEV_DEADLINE_JST:
        raise RuntimeError(f"dev 探索締切 ({DEV_DEADLINE_JST.isoformat()}) を超過しました。")

    for n in DEV_ROWS:
        assert_dev_only(n)

    # 既存変種数＋新規変種数が最大 10 変種を超えないことを強制
    existing_variant_files = sorted(OUTPUT_DIR.glob("step4_arm1_*.json"))
    existing_ids = {p.stem.removeprefix("step4_arm1_") for p in existing_variant_files}
    requested = [v.strip() for v in args.variants.split(",") if v.strip()]
    for vid in requested:
        if vid in existing_ids:
            raise FileExistsError(f"変種 {vid} は既に実行済みです（上書き禁止）。")
    if len(existing_ids | set(requested)) > MAX_DEV_VARIANTS:
        raise RuntimeError(
            f"dev 変種数上限 ({MAX_DEV_VARIANTS}) を超過します: "
            f"既存 {len(existing_ids)} + 新規 {len(requested)}"
        )

    arm0p_data = json.loads((OUTPUT_DIR / "step3_arm0_prime_dev8.json").read_text(encoding="utf-8"))
    arm0p_by_n = {int(r["n"]): r for r in arm0p_data["rows"]}

    audit_df = pl.read_csv(
        OUTPUT_DIR / "audit_csqv_table.csv",
        schema_overrides={"sum_radii_html_str": pl.String, "sum_radii_txt_str": pl.String},
    )
    sum_by_n = dict(
        zip(audit_df["n"].to_list(), audit_df["sum_radii_html_str"].to_list(), strict=True)
    )

    # 親配置を一度だけメモリ読込（dev 8 行の親のみ）
    parents_by_n: dict[int, list[tuple[str, str, str]]] = {}
    with tarfile.open(RAW_DIR / "csqv_coords.tar.gz", "r:gz") as tf:
        for n in DEV_ROWS:
            assert_dev_only(n)
            fh = tf.extractfile(tf.getmember(f"csqv{n - 1}.txt"))
            if fh is None:
                raise RuntimeError(f"csqv{n - 1}.txt が読み込めません。")
            parents_by_n[n] = parse_packomania_txt(fh.read().decode("ascii"))

    for vid in requested:
        verify_frozen_hashes()
        t_v0 = time.perf_counter()
        rows_out: list[dict[str, Any]] = []
        wins_tau = 0
        wins_gt0 = 0
        total_claims = 0
        total_passed_t1 = 0
        total_passed_t2 = 0
        deltas_over_rgap: list[float] = []

        for n in DEV_ROWS:
            assert_dev_only(n)
            seed = BASE_SEED + n
            ref = arm0p_by_n[n]
            res = run_arm1_variant_for_row(
                variant_id=vid,
                n=n,
                parent_circles_str=parents_by_n[n],
                record_sum_n_str=sum_by_n[n],
                parent_sum_str=sum_by_n[n - 1],
                seed=seed,
                time_budget_sec=TIME_BUDGET_SEC,
                ledger_path=LEDGER_PATH,
                split_name="dev",
                arm0_prime_ref_sum_shrunk=str(ref["best_sum_shrunk_40d"]),
                dev_only_guard=True,
            )

            # 最良 (a′) を書き出し、ディスク再読込して独立 2 実装確認
            ap_path = INTERIM_DIR / vid / f"csqv{n}_{vid}_a_prime_50d.txt"
            write_circles_txt(
                ap_path,
                res.best_shrunk_a_prime_50d,
                f"Arm1 {vid} (a') for dev N={n} seed={seed}",
            )
            disk_c = parse_packomania_txt(ap_path.read_text(encoding="ascii"))
            rep_f = verify_circles_fractions(disk_c, brute_force=False)
            rep_m = verify_circles_mpmath(disk_c, brute_force=False)
            if not _reports_agree(rep_f, rep_m):
                raise VerifierDisagreementError(f"N={n} {vid}: ディスク再読込で 2 実装不一致")
            if not (rep_f.pass_unshrunk_zero_tol and rep_f.meets_3n_contacts):
                raise RuntimeError(f"N={n} {vid}: 最終 (a′) 検査不合格")

            r_gap = float(ref["static_arm0_r_gap"])
            arm1_sum = Decimal(res.best_sum_shrunk_40d)
            arm0p_sum = Decimal(str(ref["best_sum_shrunk_40d"]))
            static_sum = Decimal(str(ref["static_arm0_sum_shrunk"]))
            diff_vs_arm0p = float(arm1_sum - arm0p_sum)
            diff_vs_static = float(arm1_sum - static_sum)
            ratio_vs_arm0p = diff_vs_arm0p / r_gap
            ratio_vs_static = diff_vs_static / r_gap
            beats_tau = ratio_vs_arm0p >= TAU
            if beats_tau:
                wins_tau += 1
            if diff_vs_arm0p > 0.0:
                wins_gt0 += 1
            deltas_over_rgap.append(ratio_vs_arm0p)
            total_claims += res.claims_logged
            total_passed_t1 += res.claims_passed_tier1_3n
            total_passed_t2 += res.claims_passed_tier2_12d

            kkt = diagnose_kkt_packing(res.best_high_prec_50d, n=n)

            rows_out.append(
                {
                    "variant_id": vid,
                    "n": n,
                    "seed": seed,
                    "elapsed_sec": res.elapsed_sec,
                    "attempts_total": res.attempts_total,
                    "claims_logged": res.claims_logged,
                    "claims_passed_tier1_3n": res.claims_passed_tier1_3n,
                    "claims_passed_tier2_12d": res.claims_passed_tier2_12d,
                    "static_arm0_r_gap": str(ref["static_arm0_r_gap"]),
                    "arm0_prime_sum_shrunk_40d": str(ref["best_sum_shrunk_40d"]),
                    "arm1_sum_shrunk_40d": res.best_sum_shrunk_40d,
                    "delta_vs_arm0_prime": f"{arm1_sum - arm0p_sum:.15f}",
                    "delta_over_rgap_vs_arm0_prime": round(ratio_vs_arm0p, 8),
                    "delta_over_rgap_vs_static": round(ratio_vs_static, 8),
                    "beats_arm0_prime_tau": beats_tau,
                    "best_contacts_a_prime": rep_f.contacts_lt_3e12,
                    "best_tier1_a_prime_pass": rep_f.pass_unshrunk_zero_tol,
                    "best_tier2_12d_pass": res.best_tier2_12d_pass,
                    "best_impl_agree": True,
                    "best_source": res.best_source,
                    "best_kkt_nnls_res_l2": kkt.nnls_residual_l2,
                    "best_kkt_neg_cnt": kkt.unconstrained_neg_count,
                    "a_prime_path": ap_path.as_posix(),
                    "a_prime_sha256": sha256_file(ap_path),
                }
            )
            print(
                f"[{vid}] N={n:4d} | att={res.attempts_total:2d} clm={res.claims_logged:2d} "
                f"passT1={res.claims_passed_tier1_3n:2d} | vsStatic={ratio_vs_static:+.4f} "
                f"vsArm0'={ratio_vs_arm0p:+.4f} (tau={beats_tau}) | "
                f"c={rep_f.contacts_lt_3e12} kkt={kkt.nnls_residual_l2:.2e} | src={res.best_source}",
                flush=True,
            )

        # 台帳のハッシュ連鎖整合性を検証
        ok_chain, n_entries, msg_chain = verify_chain_integrity(LEDGER_PATH)
        if not ok_chain:
            raise RuntimeError(f"claim_ledger 整合性エラー: {msg_chain}")

        payload = {
            "gate": f"STEP4_ARM1_DEV_{vid.upper()}",
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "variant_id": vid,
            "dev_rows": list(DEV_ROWS),
            "time_budget_sec": TIME_BUDGET_SEC,
            "tau": TAU,
            "elapsed_total_sec": round(time.perf_counter() - t_v0, 4),
            "wins_vs_arm0_prime_tau": wins_tau,
            "wins_vs_arm0_prime_gt0": wins_gt0,
            "mean_delta_over_rgap_vs_arm0_prime": round(float(np.mean(deltas_over_rgap)), 8),
            "median_delta_over_rgap_vs_arm0_prime": round(float(np.median(deltas_over_rgap)), 8),
            "min_delta_over_rgap_vs_arm0_prime": round(float(np.min(deltas_over_rgap)), 8),
            "max_delta_over_rgap_vs_arm0_prime": round(float(np.max(deltas_over_rgap)), 8),
            "total_claims_logged": total_claims,
            "total_claims_passed_tier1_3n": total_passed_t1,
            "total_claims_passed_tier2_12d": total_passed_t2,
            "ledger_verified_ok": ok_chain,
            "ledger_total_entries": n_entries,
            "arm1_variants_sha256": sha256_file(Path("src/arm1_variants.py")),
            "rows": rows_out,
        }
        out_json = OUTPUT_DIR / f"step4_arm1_{vid}.json"
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        log_entry = {
            "timestamp_utc": payload["timestamp_utc"],
            "gate": payload["gate"],
            "command": f"uv run python -m src.step4_explore_arm1_dev --variants {vid}",
            "variant_id": vid,
            "dev_rows": list(DEV_ROWS),
            "elapsed_sec": payload["elapsed_total_sec"],
            "wins_vs_arm0_prime_tau": wins_tau,
            "mean_delta_over_rgap_vs_arm0_prime": payload["mean_delta_over_rgap_vs_arm0_prime"],
            "median_delta_over_rgap_vs_arm0_prime": payload["median_delta_over_rgap_vs_arm0_prime"],
            "total_claims_logged": total_claims,
            "total_claims_passed_tier1_3n": total_passed_t1,
            "ledger_total_entries": n_entries,
            "arm1_variants_sha256": payload["arm1_variants_sha256"],
            "python_version": platform.python_version(),
            "libraries": {
                "polars": pl.__version__,
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "mpmath": mpmath.__version__,
            },
            "inputs": ["outputs/step3_arm0_prime_dev8.json", "data/raw/csqv_coords.tar.gz"],
            "outputs": [out_json.as_posix(), LEDGER_PATH.as_posix()],
            "output_sha256": sha256_file(out_json),
        }
        with (LOG_DIR / "experiment_runs.jsonl").open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

        print(
            f"=== DONE {vid}: wins(tau)={wins_tau}/8, wins(>0)={wins_gt0}/8, "
            f"mean={payload['mean_delta_over_rgap_vs_arm0_prime']:+.4f}, "
            f"med={payload['median_delta_over_rgap_vs_arm0_prime']:+.4f}, "
            f"passT1={total_passed_t1}/{total_claims}, chain={ok_chain}({n_entries}) ===",
            flush=True,
        )


if __name__ == "__main__":
    main()
