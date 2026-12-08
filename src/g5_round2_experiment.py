"""G5 第 2 ラウンド対照実験: 狙い撃ち群 45 行 vs 無作為群 45 行（60 秒・交互順・フィッシャー正確検定）＋当たり行の 15 分延長。

手順:
1. 実行前に `outputs/g5_round2_protocol.json` の SHA-256 と比較方法を `logs/g5_claims_chain.jsonl` へ事前記録。
2. 同一マシン・同一並列度（論理コア数 - 1 = 7 ワーカー、BLAS 1 スレッド固定）で、
   交互順（T, R, T, R, ...）に各 60.0 秒の固定 N v6 を実行。
3. 当たり（Tier 1 + >=3N 接触 + 2 実装一致 + target 超過 >1e-9 + 公式 50 桁増分 >1e-9）の割合を
   フィッシャーの正確検定（両側および片側）で比較し、`outputs/g5_round2_comparison.{json,csv}` に保存。
4. `--extend-hits` 指定時（デフォルト有効）、当たった全行を 15 分（900 秒）延長研磨して
   `outputs/g5_round2_extend_results.{json,csv}` に保存する。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import multiprocessing
import os
import platform
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

# BLAS スレッド競合防止
for _env_key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_key] = "1"

from scipy import stats

from src.claim_ledger import verify_chain_integrity
from src.exploratory_eval_ablation import verify_frozen_code_hashes
from src.g5_polish_and_screen import (
    G5_LEDGER_PATH,
    load_reference_maps,
    locked_append_pre_claim,
    screen_single_row_worker,
)

OUTPUT_DIR = Path("outputs")
R2_SCREEN_DIR = Path("data/interim/g5_round2_screen_hits")
R2_EXTEND_DIR = Path("data/interim/g5_round2_extend_hits")
PROTOCOL_PATH = OUTPUT_DIR / "g5_round2_protocol.json"


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 を返す。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preregister_round2_in_ledger(protocol_path: Path, protocol: dict[str, Any]) -> dict[str, Any]:
    """第 2 ラウンド開始前に比較方法とプロトコル SHA-256 を G5 ハッシュ連鎖台帳へ記録する。"""
    proto_sha = sha256_file(protocol_path)
    if G5_LEDGER_PATH.exists():
        for ln in G5_LEDGER_PATH.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            if (
                rec.get("split") == "g5_round2_protocol"
                and rec.get("candidate_sha256") == proto_sha
            ):
                return rec

    note = (
        f"PREREG G5 Round2: targeted={protocol['arm_size']} "
        f"(R_frontier minus smooth+harmonics 1.075/0.931 k=1..3) vs "
        f"random={protocol['arm_size']} (seed={protocol['random_seed']}), "
        f"budget={protocol['budget_sec_per_row']}s interleaved, "
        f"workers={protocol['workers']}, Fisher exact test"
    )
    rec = locked_append_pre_claim(
        split="g5_round2_protocol",
        n=int(protocol["arm_size"]) * 2,
        variant_id="round2_targeted45_vs_random45_fisher",
        attempt_id=0,
        candidate_sha256=proto_sha,
        claimed_sum_r="0",
        claimed_tier1_pass=False,
        claimed_tier2_pass=False,
        claimed_contacts_ge_3n=False,
        claimed_beats_arm0_prime=False,
        note=note,
    )
    ok, cnt, msg = verify_chain_integrity(G5_LEDGER_PATH)
    if not ok:
        raise RuntimeError(f"G5 台帳事前記録後の整合異常: {msg}")
    print(
        f"PREREGISTERED Round2 in {G5_LEDGER_PATH.as_posix()}: "
        f"seq={rec['seq']}, proto_sha={proto_sha[:16]}..., chain_records={cnt}",
        flush=True,
    )
    return rec


def parse_args() -> argparse.Namespace:
    """コマンドライン引数を解析する。"""
    p = argparse.ArgumentParser(description="G5 第 2 ラウンド対照実験＋当たり行 15 分延長")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--screen-sec", type=float, default=60.0)
    p.add_argument("--extend-sec", type=float, default=900.0)
    p.add_argument("--skip-extend", action="store_true")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main() -> None:
    """第 2 ラウンド事前記録 → 交互 90 行 60 秒比較 → フィッシャー検定 → 当たり 15 分延長。"""
    args = parse_args()
    verify_frozen_code_hashes()

    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    prereg_rec = preregister_round2_in_ledger(PROTOCOL_PATH, protocol)

    total_cpus = os.cpu_count() or 4
    workers = args.workers if args.workers > 0 else max(1, total_cpus - 1)
    packo_map, hill_map = load_reference_maps()

    schedule = protocol["interleaved_schedule"]
    screen_results: list[dict[str, Any]] = []
    screen_jobs: list[dict[str, Any]] = []

    for item in schedule:
        n = int(item["n"])
        arm = str(item["arm"])
        cached = R2_SCREEN_DIR / f"g5_round2_screen_60s_n{n}.json"
        if args.resume and cached.exists():
            rec = json.loads(cached.read_text(encoding="utf-8"))
            screen_results.append(rec)
            continue
        p_str = packo_map[n]
        p_frac = Fraction(p_str)
        if n in hill_map:
            h_frac, h_12d = hill_map[n]
            tgt_frac = max(p_frac, h_frac)
        else:
            h_12d = ""
            tgt_frac = p_frac
        screen_jobs.append(
            {
                "n": n,
                "priority": f"round2_{arm}",
                "start_mode": "from_n",
                "budget_sec": args.screen_sec,
                "seed": 2026120600 + n,
                "split_tag": "g5_round2_screen_60s",
                "out_dir": R2_SCREEN_DIR.as_posix(),
                "packo_12d_str": p_str,
                "hill_12d_str": h_12d,
                "target_exact_str": f"{tgt_frac.numerator}/{tgt_frac.denominator}",
                "target_12d_str": f"{float(tgt_frac):.12f}",
            }
        )

    print(
        f"ROUND2 START: jobs={len(screen_jobs)} (cached={len(screen_results)}), "
        f"workers={workers}, sec={args.screen_sec}",
        flush=True,
    )
    mp_ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
        # 交互順を保って順番に投入
        futs = {pool.submit(screen_single_row_worker, j): j for j in screen_jobs}
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            screen_results.append(rec)
            tag = "HIT!" if rec["is_hit"] else "miss"
            print(
                f"[R2 {tag:4s} N={rec['n']:4d}] {rec['priority']:15s} "
                f"vs_tgt={rec['margin_vs_target']:+.6f} "
                f"vs_off50d={rec['gain_vs_official_50d']:+.6f} att={rec['attempts_total']}",
                flush=True,
            )

    # 群別集計とフィッシャーの正確検定
    sched_meta = {int(s["n"]): s for s in schedule}
    for r in screen_results:
        sm = sched_meta[int(r["n"])]
        r["arm"] = sm["arm"]
        r["order_idx"] = sm["order_idx"]
        r["r_frontier"] = sm["r_frontier"]
        r["detrended_harmonic_resid"] = sm["detrended_harmonic_resid"]
    screen_results.sort(key=lambda r: (r["arm"], r["n"]))

    t_rows = [r for r in screen_results if r["arm"] == "targeted"]
    r_rows = [r for r in screen_results if r["arm"] == "random"]
    k_t = sum(1 for r in t_rows if r["is_hit"])
    k_r = sum(1 for r in r_rows if r["is_hit"])
    n_t = len(t_rows)
    n_r = len(r_rows)
    table_2x2 = [[k_t, n_t - k_t], [k_r, n_r - k_r]]

    fe_two = stats.fisher_exact(table_2x2, alternative="two-sided")
    fe_gt = stats.fisher_exact(table_2x2, alternative="greater")
    ok_c, cnt_c, msg_c = verify_chain_integrity(G5_LEDGER_PATH)

    comp_payload = {
        "gate": "G5_ROUND2_CONTROLLED_COMPARISON_RESULTS",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "ledger_prereg_seq": int(prereg_rec["seq"]),
        "ledger_prereg_hash": str(prereg_rec["record_hash"]),
        "workers_used": workers,
        "budget_sec_per_row": args.screen_sec,
        "contingency_table_2x2": {
            "rows": ["targeted", "random"],
            "cols": ["hit", "miss"],
            "counts": table_2x2,
        },
        "targeted": {
            "n": n_t,
            "hits": k_t,
            "hit_rate": k_t / n_t if n_t else 0.0,
            "hit_ns": [r["n"] for r in t_rows if r["is_hit"]],
        },
        "random": {
            "n": n_r,
            "hits": k_r,
            "hit_rate": k_r / n_r if n_r else 0.0,
            "hit_ns": [r["n"] for r in r_rows if r["is_hit"]],
        },
        "fisher_exact_two_sided": {
            "odds_ratio": float(fe_two.statistic),
            "p_value": float(fe_two.pvalue),
        },
        "fisher_exact_one_sided_targeted_gt_random": {
            "odds_ratio": float(fe_gt.statistic),
            "p_value": float(fe_gt.pvalue),
        },
        "g5_ledger_integrity": {"valid": ok_c, "records": cnt_c, "msg": msg_c},
        "python_version": platform.python_version(),
        "rows": screen_results,
    }
    comp_json = OUTPUT_DIR / "g5_round2_comparison.json"
    comp_json.write_text(
        json.dumps(comp_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    comp_csv = OUTPUT_DIR / "g5_round2_comparison.csv"
    if screen_results:
        with comp_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(screen_results[0].keys()))
            w.writeheader()
            w.writerows(screen_results)

    print(
        f"\nROUND2 FISHER RESULT: targeted={k_t}/{n_t} ({100*k_t/n_t:.1f}%) vs "
        f"random={k_r}/{n_r} ({100*k_r/n_r:.1f}%), "
        f"OR={float(fe_two.statistic):.3f}, p_two={float(fe_two.pvalue):.4f}, "
        f"p_one(T>R)={float(fe_gt.pvalue):.4f}",
        flush=True,
    )

    # 当たった全行を 15 分延長
    all_hits = sorted(
        [r for r in screen_results if r["is_hit"]],
        key=lambda r: r["margin_vs_target"],
        reverse=True,
    )
    if args.skip_extend or not all_hits:
        print(f"ROUND2 EXTEND SKIPPED (skip={args.skip_extend}, hits={len(all_hits)})", flush=True)
        return

    ext_jobs: list[dict[str, Any]] = []
    ext_results: list[dict[str, Any]] = []
    for row in all_hits:
        n = int(row["n"])
        cached = R2_EXTEND_DIR / f"g5_round2_extend_n{n}.json"
        if args.resume and cached.exists():
            ext_results.append(json.loads(cached.read_text(encoding="utf-8")))
            continue
        p_str = packo_map[n]
        p_frac = Fraction(p_str)
        if n in hill_map:
            h_frac, h_12d = hill_map[n]
            tgt_frac = max(p_frac, h_frac)
        else:
            h_12d = ""
            tgt_frac = p_frac
        ext_jobs.append(
            {
                "n": n,
                "priority": row["priority"],
                "start_mode": "from_n",
                "budget_sec": args.extend_sec,
                "seed": 2026120699 + n,
                "split_tag": "g5_round2_extend",
                "out_dir": R2_EXTEND_DIR.as_posix(),
                "packo_12d_str": p_str,
                "hill_12d_str": h_12d,
                "target_exact_str": f"{tgt_frac.numerator}/{tgt_frac.denominator}",
                "target_12d_str": f"{float(tgt_frac):.12f}",
                "resume_a_prime_path": row["saved_a_prime_path"],
            }
        )

    print(
        f"ROUND2 EXTEND START: {len(ext_jobs)} hits x {args.extend_sec}s on {workers} workers",
        flush=True,
    )
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
        futs = {pool.submit(screen_single_row_worker, j): j["n"] for j in ext_jobs}
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            rec["arm"] = sched_meta[int(rec["n"])]["arm"]
            ext_results.append(rec)
            print(
                f"[R2 EXTEND DONE N={rec['n']:4d}] arm={rec['arm']:8s} hit={rec['is_hit']} "
                f"vs_tgt={rec['margin_vs_target']:+.6f} "
                f"vs_off50d={rec['gain_vs_official_50d']:+.6f} att={rec['attempts_total']}",
                flush=True,
            )

    ext_results.sort(key=lambda r: r["n"])
    ok_e, cnt_e, msg_e = verify_chain_integrity(G5_LEDGER_PATH)
    ext_payload = {
        "gate": "G5_ROUND2_EXTEND_RESULTS",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "workers_used": workers,
        "budget_sec_per_row": args.extend_sec,
        "extended_count": len(ext_results),
        "hit_count": sum(1 for r in ext_results if r["is_hit"]),
        "g5_ledger_integrity": {"valid": ok_e, "records": cnt_e, "msg": msg_e},
        "rows": ext_results,
    }
    ext_json = OUTPUT_DIR / "g5_round2_extend_results.json"
    ext_json.write_text(
        json.dumps(ext_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    ext_csv = OUTPUT_DIR / "g5_round2_extend_results.csv"
    if ext_results:
        with ext_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(ext_results[0].keys()))
            w.writeheader()
            w.writerows(ext_results)

    print(
        f"\nROUND2 EXTEND COMPLETE: hits={ext_payload['hit_count']}/{len(ext_results)}, "
        f"ledger_valid={ok_e} ({cnt_e} records)",
        flush=True,
    )


if __name__ == "__main__":
    main()
