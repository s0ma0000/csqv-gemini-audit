"""事後探索的分析 (1): 補遺 (b) の切り分け分析（Arm0′ + 条件付き CCP-SLP 救済）を eval 15 行で実行する。

注記:
    本スクリプトは事前登録補遺 (b) に基づく事後探索的分析であり、
    事前登録の主判定（eval 15 行・1 回限り: 12/15, p=0.017578）および凍結コードは一切変更しない。
"""

from __future__ import annotations

import hashlib
import json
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

from src.arm0_prime_solver import (
    Arm0PrimeResult,
    make_shrunk_artifact_a_prime,
    maximize_radii_lp,
    optimize_local_patch_lbfgsb,
    optimize_local_patch_slsqp,
    polish_and_verify_50d,
    relax_all_circles_sparse_alm,
    select_local_patch,
)
from src.arm0_solver import (
    _reports_agree,
    enumerate_apollonian_voids,
    round_to_12d_tier2_format,
    run_arm0_for_row,
)
from src.arm1_variants import ccp_slp_finish
from src.kkt_diagnostics import diagnose_kkt_packing
from src.verifier_fractions import parse_packomania_txt, verify_circles_fractions
from src.verifier_mpmath import verify_circles_mpmath

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("outputs")
INTERIM_DIR = Path("data/interim/eval_ablation_arm0p_slp")
LOG_DIR = Path("logs")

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
# 行ごとの規模偏り・熱偏りを抑えるため、昇順端・降順端を交互に入れ替えた実行順
INTERLEAVED_EXEC_ORDER: tuple[int, ...] = (
    636,
    1411,
    687,
    1157,
    749,
    1091,
    762,
    1027,
    842,
    962,
    903,
    957,
    942,
    953,
    949,
)
BASE_SEED = 20261205
TIME_BUDGET_SEC = 60.0
TAU_DEC = Decimal("0.05")
EXPLORATORY_NOTICE = (
    "事後の探索的分析（補遺 (b) アブレーション）であり、"
    "事前登録の主判定（eval 15 行: 12/15, p=0.017578）は変更しない。"
)

FROZEN_CODE_SHA256: dict[str, str] = {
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


def verify_frozen_code_hashes() -> None:
    """凍結済みコード 7 ファイルの SHA-256 不変を検証する。"""
    for rel, exp in FROZEN_CODE_SHA256.items():
        got = sha256_file(Path(rel))
        if got != exp:
            raise RuntimeError(f"凍結コードのハッシュ変化を検出 ({rel}): {got} != {exp}")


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


def run_arm0_prime_plus_slp_for_row(
    n: int,
    parent_circles_str: list[tuple[str, str, str]],
    record_sum_n_str: str,
    parent_sum_str: str,
    *,
    seed: int,
    time_budget_sec: float = 60.0,
) -> Arm0PrimeResult:
    """凍結 Arm0′ と完全同一のパッチ選択・乱数スケジュールに条件付き CCP-SLP 救済だけを加えた版。"""
    t0 = time.perf_counter()
    deadline = t0 + time_budget_sec
    parent_n = n - 1
    rng = np.random.default_rng(seed)

    base = run_arm0_for_row(
        n=n,
        parent_circles_str=parent_circles_str,
        record_sum_n_str=record_sum_n_str,
        parent_sum_str=parent_sum_str,
        time_budget_sec=min(time_budget_sec, 120.0),
    )
    if (
        not base.achieved_tier1_and_3n
        or base.high_prec_circles_50d is None
        or base.rounded_circles_12d is None
        or base.inserted_circle_50d is None
    ):
        raise RuntimeError(f"N={n}: 初期 Arm0 が失敗しました ({base.stop_reason})。")

    static_r_gap_str = base.inserted_circle_50d[2]
    static_r_gap_f = float(static_r_gap_str)
    base_a_prime = make_shrunk_artifact_a_prime(base.high_prec_circles_50d)
    base_ap_f = verify_circles_fractions(base_a_prime, brute_force=False)
    base_ap_m = verify_circles_mpmath(base_a_prime, brute_force=False)
    if not _reports_agree(base_ap_f, base_ap_m):
        raise RuntimeError(f"N={n}: 反復 0 で 2 実装不一致")
    if not (base_ap_f.pass_unshrunk_zero_tol and base_ap_f.meets_3n_contacts):
        raise RuntimeError(f"N={n}: 反復 0 の (a′) 検査不合格")

    static_sum_shrunk_str = base_ap_f.sum_radii_unshrunk_40d
    static_sum_shrunk_dec = Decimal(static_sum_shrunk_str)

    static_50d = list(base.high_prec_circles_50d)
    best_50d = list(base.high_prec_circles_50d)
    best_a_prime = list(base_a_prime)
    best_12d = list(base.rounded_circles_12d)
    best_rep_ap_f = base_ap_f
    best_rep_ap_m = base_ap_m
    best_sum_sh_dec = static_sum_shrunk_dec
    best_source = "iter0_static_arm0"

    p_xs = np.array([float(c[0]) for c in parent_circles_str], dtype=np.float64)
    p_ys = np.array([float(c[1]) for c in parent_circles_str], dtype=np.float64)
    p_rs = np.array([float(c[2]) for c in parent_circles_str], dtype=np.float64)
    voids = enumerate_apollonian_voids(p_xs, p_ys, p_rs)
    top_voids = voids[: min(8, len(voids))]

    restarts = 0
    tier1_hits = 1
    restart_logs: list[dict[str, Any]] = []

    while time.perf_counter() < deadline:
        restarts += 1
        t_r0 = time.perf_counter()

        # Arm0′ と完全同一の乱数パッチ選択（KKT 誘導・機構追跡・大円分裂は一切なし）
        if restarts % 2 == 1 and len(top_voids) > 0:
            v_idx = int(rng.integers(0, len(top_voids)))
            v = top_voids[v_idx]
            xs = np.array([float(c[0]) for c in static_50d[:parent_n]] + [v.x], dtype=np.float64)
            ys = np.array([float(c[1]) for c in static_50d[:parent_n]] + [v.y], dtype=np.float64)
            rs = np.array([float(c[2]) for c in static_50d[:parent_n]] + [v.r], dtype=np.float64)
            center_idx = parent_n
            init_mode = f"void_{v_idx}"
        else:
            xs = np.array([float(c[0]) for c in best_50d], dtype=np.float64)
            ys = np.array([float(c[1]) for c in best_50d], dtype=np.float64)
            rs = np.array([float(c[2]) for c in best_50d], dtype=np.float64)
            if restarts % 4 == 0:
                small_pool = np.argsort(rs)[: min(10, n)]
                center_idx = int(rng.choice(small_pool))
            else:
                center_idx = parent_n
            init_mode = f"incumbent_c{center_idx}"

        patch_size = int(rng.choice([10, 15, 22]))
        free_idx = select_local_patch(xs, ys, center_idx, patch_size)

        sigma = float(rng.uniform(0.05, 0.30)) * max(static_r_gap_f, 1e-4)
        xs[free_idx] = np.clip(xs[free_idx] + rng.normal(0.0, sigma, size=len(free_idx)), -0.499, 0.499)
        ys[free_idx] = np.clip(ys[free_idx] + rng.normal(0.0, sigma, size=len(free_idx)), -0.499, 0.499)

        xs, ys, rs = optimize_local_patch_lbfgsb(xs, ys, rs, free_idx, penalty_weight=120.0, maxiter=80)
        rs_lp = maximize_radii_lp(xs, ys, rs, free_idx, safety_margin=1e-9)
        if rs_lp is not None:
            rs = rs_lp
        if time.perf_counter() >= deadline:
            break
        xs, ys, rs, _ = optimize_local_patch_slsqp(xs, ys, rs, free_idx, maxiter=90, ftol=1e-12)
        if time.perf_counter() >= deadline:
            break
        xs, ys, rs = relax_all_circles_sparse_alm(xs, ys, rs, deadline=deadline)
        if time.perf_counter() >= deadline:
            break

        cand_50d, cand_ap, rep_f, rep_m, agree, status = polish_and_verify_50d(xs, ys, rs)
        used_slp = False
        # v6_mech_slp_rescue と同一条件でのみ CCP-SLP 救済を追加
        if (
            cand_50d is None
            and float(np.sum(rs)) >= float(best_sum_sh_dec) - 0.05 * static_r_gap_f
            and time.perf_counter() < deadline - 0.8
        ):
            used_slp = True
            xr, yr, rr = ccp_slp_finish(xs, ys, rs, max_iters=5, init_box=4.0e-4, deadline=deadline)
            if time.perf_counter() < deadline:
                cand_50d, cand_ap, rep_f, rep_m, agree, status = polish_and_verify_50d(xr, yr, rr)
                status = f"{status}+slp"

        improved = False
        cand_sum_sh_str = ""
        if (
            cand_50d is not None
            and cand_ap is not None
            and rep_f is not None
            and rep_m is not None
            and agree
        ):
            tier1_hits += 1
            cand_sum_sh_str = rep_f.sum_radii_unshrunk_40d
            cand_sum_sh_dec = Decimal(cand_sum_sh_str)
            if cand_sum_sh_dec > best_sum_sh_dec:
                best_50d = cand_50d
                best_a_prime = cand_ap
                best_12d = round_to_12d_tier2_format(cand_50d)
                best_rep_ap_f = rep_f
                best_rep_ap_m = rep_m
                best_sum_sh_dec = cand_sum_sh_dec
                best_source = f"restart_{restarts}_{init_mode}_m{patch_size}{'+slp' if used_slp else ''}"
                improved = True

        restart_logs.append(
            {
                "restart": restarts,
                "init_mode": init_mode,
                "patch_size": patch_size,
                "used_slp": used_slp,
                "status": status,
                "improved": improved,
                "cand_sum_shrunk": cand_sum_sh_str,
                "elapsed_restart_sec": round(time.perf_counter() - t_r0, 4),
            }
        )

    rep_12_f = verify_circles_fractions(best_12d, brute_force=False)
    rep_12_m = verify_circles_mpmath(best_12d, brute_force=False)
    agree_12 = _reports_agree(rep_12_f, rep_12_m)

    with localcontext() as ctx:
        ctx.prec = 80
        gain_over_static = best_sum_sh_dec - static_sum_shrunk_dec
        sum_12_dec = Decimal(rep_12_f.sum_radii_unshrunk_40d)
        best_unshrunk_a_sum = sum((Decimal(c[2]) for c in best_50d), Decimal(0))

    return Arm0PrimeResult(
        n=n,
        parent_n=parent_n,
        seed=seed,
        time_budget_sec=time_budget_sec,
        elapsed_sec=round(time.perf_counter() - t0, 4),
        restarts_completed=restarts,
        verified_tier1_hits=tier1_hits,
        static_arm0_r_gap=static_r_gap_str,
        static_arm0_sum_shrunk=static_sum_shrunk_str,
        best_sum_shrunk_40d=best_rep_ap_f.sum_radii_unshrunk_40d,
        best_sum_unshrunk_40d=f"{best_unshrunk_a_sum:.40f}",
        best_gain_over_static_arm0=f"{gain_over_static:.15f}",
        best_contacts_50d=best_rep_ap_f.contacts_lt_3e12,
        best_tier1_pass=best_rep_ap_f.pass_unshrunk_zero_tol,
        best_tier2_12d_pass=rep_12_f.pass_tier2_empirical,
        best_sum_12d=f"{sum_12_dec:.12f}",
        best_impl_agree_50d=_reports_agree(best_rep_ap_f, best_rep_ap_m),
        best_impl_agree_12d=agree_12,
        best_source=best_source,
        best_high_prec_50d=best_50d,
        best_shrunk_a_prime_50d=best_a_prime,
        best_rounded_12d=best_12d,
        best_report_a_prime_f=best_rep_ap_f,
        best_report_a_prime_m=best_rep_ap_m,
        restart_logs=restart_logs,
    )


def main() -> None:
    """Arm0′+SLP を eval 15 行で実行し、頑健化と局所解脱出の分解表を保存する。"""
    verify_frozen_code_hashes()
    out_json = OUTPUT_DIR / "exp1_eval_ablation_arm0p_slp.json"
    out_csv = OUTPUT_DIR / "exp1_eval_ablation_arm0p_slp.csv"
    if out_json.exists():
        raise FileExistsError(f"既存ファイルの上書き禁止: {out_json.as_posix()}")

    primary = json.loads((OUTPUT_DIR / "g3_eval_15rows_results.json").read_text(encoding="utf-8"))
    prim_by_n = {int(r["n"]): r for r in primary["rows"]}

    audit_df = pl.read_csv(
        OUTPUT_DIR / "audit_csqv_table.csv",
        schema_overrides={"sum_radii_html_str": pl.String, "sum_radii_txt_str": pl.String},
    )
    sum_by_n = dict(
        zip(audit_df["n"].to_list(), audit_df["sum_radii_html_str"].to_list(), strict=True)
    )

    parents_by_n: dict[int, list[tuple[str, str, str]]] = {}
    with tarfile.open(RAW_DIR / "csqv_coords.tar.gz", "r:gz") as tf:
        for n in EVAL_ROWS_ORDERED:
            fh = tf.extractfile(tf.getmember(f"csqv{n - 1}.txt"))
            if fh is None:
                raise RuntimeError(f"csqv{n - 1}.txt が読み込めません。")
            parents_by_n[n] = parse_packomania_txt(fh.read().decode("ascii"))

    t_all = time.perf_counter()
    results_by_n: dict[int, dict[str, Any]] = {}

    for exec_seq, n in enumerate(INTERLEAVED_EXEC_ORDER, start=1):
        seed = BASE_SEED + n
        res = run_arm0_prime_plus_slp_for_row(
            n=n,
            parent_circles_str=parents_by_n[n],
            record_sum_n_str=sum_by_n[n],
            parent_sum_str=sum_by_n[n - 1],
            seed=seed,
            time_budget_sec=TIME_BUDGET_SEC,
        )
        if not (res.best_impl_agree_50d and res.best_impl_agree_12d):
            raise RuntimeError(f"N={n}: Arm0′+SLP 2 実装不一致（即停止）")

        ap_path = INTERIM_DIR / f"csqv{n}_arm0_prime_slp_a_prime_50d.txt"
        write_circles_txt_no_overwrite(
            ap_path,
            res.best_shrunk_a_prime_50d,
            f"Exploratory Ablation Arm0'+SLP (a') for eval N={n} seed={seed}",
        )
        disk_c = parse_packomania_txt(ap_path.read_text(encoding="ascii"))
        rf = verify_circles_fractions(disk_c, brute_force=False)
        rm = verify_circles_mpmath(disk_c, brute_force=False)
        if not _reports_agree(rf, rm):
            raise RuntimeError(f"N={n}: ディスク再読込で 2 実装不一致（即停止）")
        if not (rf.pass_unshrunk_zero_tol and rf.meets_3n_contacts):
            raise RuntimeError(f"N={n}: ディスク再読込後の (a′) 検査不合格")

        pr = prim_by_n[n]
        with localcontext() as ctx:
            ctx.prec = 80
            s_static = Decimal(str(pr["static_arm0_sum_shrunk_40d"]))
            s_a0 = Decimal(str(pr["arm0_prime_sum_shrunk_40d"]))
            s_a0_slp = Decimal(rf.sum_radii_unshrunk_40d)
            s_a1 = Decimal(str(pr["arm1_sum_shrunk_40d"]))
            r_gap = Decimal(str(pr["static_arm0_r_gap"]))
            robust_gain = (s_a0_slp - s_a0) / r_gap
            escape_gain = (s_a1 - s_a0_slp) / r_gap
            total_gain = (s_a1 - s_a0) / r_gap
            a0_slp_vs_static = (s_a0_slp - s_static) / r_gap

        kkt = diagnose_kkt_packing(res.best_high_prec_50d, n=n)
        slp_triggers = sum(1 for rlog in res.restart_logs if rlog.get("used_slp"))

        rec = {
            "analysis_type": "post_hoc_exploratory_ablation_does_not_alter_primary",
            "row_pos": int(pr["row_pos"]),
            "exec_seq": exec_seq,
            "n": n,
            "seed": seed,
            "arm0_prime_vs_static": float(pr["arm0_prime_vs_static_over_rgap"]),
            "arm0_prime_slp_vs_static": round(float(a0_slp_vs_static), 8),
            "arm1_vs_static": float(pr["arm1_vs_static_over_rgap"]),
            "robustness_arm0p_slp_minus_arm0p": round(float(robust_gain), 8),
            "escape_arm1_minus_arm0p_slp": round(float(escape_gain), 8),
            "total_arm1_minus_arm0p": round(float(total_gain), 8),
            "robustness_ge_tau": bool(robust_gain >= TAU_DEC),
            "escape_ge_tau": bool(escape_gain >= TAU_DEC),
            "arm0_prime_slp_sum_shrunk_40d": rf.sum_radii_unshrunk_40d,
            "arm0_prime_slp_contacts_a_prime": rf.contacts_lt_3e12,
            "arm0_prime_slp_restarts_finished": len(res.restart_logs),
            "arm0_prime_slp_triggers": slp_triggers,
            "arm0_prime_slp_kkt_res_l2": kkt.nnls_residual_l2,
            "arm0_prime_slp_source": res.best_source,
            "a_prime_path": ap_path.as_posix(),
            "a_prime_sha256": sha256_file(ap_path),
        }
        results_by_n[n] = rec
        print(
            f"[seq={exec_seq:2d}/15] N={n:4d} | A0={rec['arm0_prime_vs_static']:+.4f} "
            f"A0+SLP={rec['arm0_prime_slp_vs_static']:+.4f} A1={rec['arm1_vs_static']:+.4f} | "
            f"robust(A0+SLP-A0)={rec['robustness_arm0p_slp_minus_arm0p']:+.4f}({rec['robustness_ge_tau']}) | "
            f"escape(A1-(A0+SLP))={rec['escape_arm1_minus_arm0p_slp']:+.4f}({rec['escape_ge_tau']}) | "
            f"rst={len(res.restart_logs):2d}(slp={slp_triggers:2d})",
            flush=True,
        )

    verify_frozen_code_hashes()
    ordered_rows = [results_by_n[n] for n in EVAL_ROWS_ORDERED]
    rob_ge_tau = sum(1 for r in ordered_rows if r["robustness_ge_tau"])
    esc_ge_tau = sum(1 for r in ordered_rows if r["escape_ge_tau"])
    rob_vals = [float(r["robustness_arm0p_slp_minus_arm0p"]) for r in ordered_rows]
    esc_vals = [float(r["escape_arm1_minus_arm0p_slp"]) for r in ordered_rows]

    payload = {
        "exploratory_notice": EXPLORATORY_NOTICE,
        "gate": "EXP1_EVAL_ABLATION_ARM0P_SLP",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "verification_status": "自己検証のみ（独立 2 実装一致；最終責任者の独立検証待ち）",
        "tau": float(TAU_DEC),
        "elapsed_total_sec": round(time.perf_counter() - t_all, 4),
        "robustness_ge_tau_count": rob_ge_tau,
        "escape_ge_tau_count": esc_ge_tau,
        "robustness_mean": round(float(np.mean(rob_vals)), 8),
        "robustness_median": round(float(np.median(rob_vals)), 8),
        "escape_mean": round(float(np.mean(esc_vals)), 8),
        "escape_median": round(float(np.median(esc_vals)), 8),
        "rows": ordered_rows,
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pl.DataFrame(ordered_rows).write_csv(out_csv)

    log_entry = {
        "timestamp_utc": payload["timestamp_utc"],
        "gate": payload["gate"],
        "command": "uv run python -m src.exploratory_eval_ablation",
        "elapsed_sec": payload["elapsed_total_sec"],
        "robustness_ge_tau_count": rob_ge_tau,
        "escape_ge_tau_count": esc_ge_tau,
        "robustness_mean": payload["robustness_mean"],
        "escape_mean": payload["escape_mean"],
        "python_version": platform.python_version(),
        "libraries": {
            "polars": pl.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "mpmath": mpmath.__version__,
        },
        "inputs": ["outputs/g3_eval_15rows_results.json", "data/raw/csqv_coords.tar.gz"],
        "outputs": [out_json.as_posix(), out_csv.as_posix()],
        "output_sha256": sha256_file(out_json),
    }
    with (LOG_DIR / "experiment_runs.jsonl").open("a", encoding="utf-8") as lf:
        lf.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    print(
        f"\n=== EXP1 ABLATION COMPLETE ===\n"
        f"robustness (Arm0'+SLP - Arm0') >= 0.05: {rob_ge_tau}/15 (mean={payload['robustness_mean']:+.4f}, med={payload['robustness_median']:+.4f})\n"
        f"escape (Arm1 - (Arm0'+SLP)) >= 0.05:    {esc_ge_tau}/15 (mean={payload['escape_mean']:+.4f}, med={payload['escape_median']:+.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
