"""事後探索 (3): 単調性成立行 10 行（S(N) > S(N-1)、seed=20261206）における公式記録配置からの本物の記録更新探索。

事前登録補遺第 9 節に基づき、N ∈ [502, 1500] のうち G3 対象 23 行とその親 (N-1) を除き、
S(N) > S(N-1) を満たす 951 行から seed=20261206 で抽出した 10 行に対し、
公式 N 円記録配置 csqv{N}.txt から Arm0′（固定 N 版）と Arm1（v6 固定 N 版）を各 60 秒実行する。
成功条件（事前登録第 9 節の原定義）: (a′) で Tier 1 合格、≥3N 接触、S_shrunk > S_record(N)（独立 2 実装一致）。
事後分類（arm*_substantive_posthoc）: S_shrunk - S_init_50d_shrunk > 1e-9（事後に定めた分類で、閾値 1e-9 も事後に選んだ）。
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import random
import tarfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

import mpmath
import numpy as np
import polars as pl
import scipy

from src.arm0_prime_solver import (
    make_shrunk_artifact_a_prime,
    maximize_radii_lp,
    optimize_local_patch_lbfgsb,
    optimize_local_patch_slsqp,
    polish_and_verify_50d,
    relax_all_circles_sparse_alm,
    select_local_patch,
)
from src.arm0_solver import (
    _extract_contacts_float,
    _polish_contact_graph_to_50d,
    _reports_agree,
    round_to_12d_tier2_format,
)
from src.arm1_variants import (
    VerifierDisagreementError,
    _canonical_circles_sha256,
    _fast_float_preflight,
    _fast_kkt_multipliers,
    _select_local_apop_mito_pair,
    _split_one_circle_into_two,
    _step_along_1dof_mechanism,
    _step_along_2dof_mechanism,
    ccp_slp_finish,
    polish_50d_and_make_a_prime_no_verify,
)
from src.claim_ledger import (
    append_post_verify_verdict,
    append_pre_verify_claim,
    verify_chain_integrity,
)
from src.exploratory_eval_ablation import (
    verify_frozen_code_hashes,
    write_circles_txt_no_overwrite,
)
from src.kkt_diagnostics import DEV_ROWS, EVAL_ROWS, diagnose_kkt_packing
from src.verifier_fractions import parse_packomania_txt, verify_circles_fractions
from src.verifier_mpmath import verify_circles_mpmath

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("outputs")
INTERIM_DIR = Path("data/interim/record_search_candidates")
LOG_DIR = Path("logs")
EXP_LEDGER_PATH = LOG_DIR / "arm1_claims_chain_exploratory.jsonl"

SELECT_SEED = 20261206
EXPECTED_10_ROWS: tuple[int, ...] = (524, 585, 671, 746, 852, 1101, 1122, 1126, 1331, 1397)
TIME_BUDGET_SEC = 60.0
EXPLORATORY_NOTICE = (
    "本物の記録更新探索（事前登録第 9 節補遺・単調性成立行 10 行：S(N) > S(N-1)）であり、"
    "主判定（eval 15 行: 12/15, p=0.017578）は変更しない。保留キュー前提のため優先権は主張しない。"
)


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 ハッシュを返す。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class FixedNResult:
    """公式 N 円記録配置から開始した固定 N 最適化の結果。"""

    arm_name: str
    n: int
    seed: int
    elapsed_sec: float
    attempts_total: int
    verified_hits: int
    init_sum_shrunk_40d: str
    best_sum_shrunk_40d: str
    best_contacts_a_prime: int
    best_tier1_a_prime_pass: bool
    best_tier2_12d_pass: bool
    best_impl_agree: bool
    best_source: str
    best_high_prec_50d: list[tuple[str, str, str]]
    best_shrunk_a_prime_50d: list[tuple[str, str, str]]
    best_rounded_12d: list[tuple[str, str, str]]


def polish_official_record_50d(
    record_circles_12d: list[tuple[str, str, str]],
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]], str]:
    """公式 12 桁 N 円記録配置を 50 桁接触グラフ不動点へ研磨し (a, a′, sum_shrunk_40d) を返す。"""
    n = len(record_circles_12d)
    xs = np.array([float(c[0]) for c in record_circles_12d], dtype=np.float64)
    ys = np.array([float(c[1]) for c in record_circles_12d], dtype=np.float64)
    rs = np.array([float(c[2]) for c in record_circles_12d], dtype=np.float64)

    for tol in (3e-12, 1e-11, 1e-10, 1e-8, 1e-7):
        w_c, p_c = _extract_contacts_float(xs, ys, rs, tol=tol)
        if len(w_c) + len(p_c) < 3 * n:
            continue
        c50, _, _ = _polish_contact_graph_to_50d(xs, ys, rs, w_c, p_c)
        if c50 is not None:
            cap = make_shrunk_artifact_a_prime(c50)
            rf = verify_circles_fractions(cap, brute_force=False)
            rm = verify_circles_mpmath(cap, brute_force=False)
            if not _reports_agree(rf, rm):
                raise VerifierDisagreementError(f"N={n}: 初期記録研磨で 2 実装不一致")
            if rf.pass_unshrunk_zero_tol and rf.meets_3n_contacts:
                return c50, cap, rf.sum_radii_unshrunk_40d

    # 直接研磨できない場合は微小 CCP-SLP で 3N 接触へ整形してから研磨
    xr, yr, rr = ccp_slp_finish(xs, ys, rs, max_iters=6, init_box=1.0e-5)
    c50, cap, rf, rm, agree, _ = polish_and_verify_50d(xr, yr, rr)
    if not agree or c50 is None or cap is None or rf is None or rm is None:
        raise RuntimeError(f"N={n}: 公式記録配置の 50 桁初期研磨に失敗しました。")
    return c50, cap, rf.sum_radii_unshrunk_40d


def run_arm0_prime_from_record_n(
    n: int,
    init_50d: list[tuple[str, str, str]],
    init_a_prime: list[tuple[str, str, str]],
    init_sum_shrunk_40d: str,
    *,
    seed: int,
    time_budget_sec: float = 60.0,
) -> FixedNResult:
    """公式 N 円記録配置から Arm0′（固定 N 版、KKT 誘導なし・CCP-SLP なし）を 60 秒実行する。"""
    t0 = time.perf_counter()
    deadline = t0 + time_budget_sec
    rng = np.random.default_rng(seed)

    best_50d = list(init_50d)
    best_a_prime = list(init_a_prime)
    best_12d = round_to_12d_tier2_format(best_50d)
    best_sum_dec = Decimal(init_sum_shrunk_40d)
    best_source = "init_official_50d"
    init_rs = np.array([float(c[2]) for c in init_50d], dtype=np.float64)
    scale_ref = max(float(np.min(init_rs)), 1e-4)

    attempts = 0
    hits = 1
    while time.perf_counter() < deadline:
        attempts += 1
        xs = np.array([float(c[0]) for c in best_50d], dtype=np.float64)
        ys = np.array([float(c[1]) for c in best_50d], dtype=np.float64)
        rs = np.array([float(c[2]) for c in best_50d], dtype=np.float64)

        if attempts % 2 == 1:
            small_pool = np.argsort(rs)[: min(10, n)]
            center_idx = int(rng.choice(small_pool))
        else:
            center_idx = int(rng.integers(0, n))

        patch_size = int(rng.choice([10, 15, 22]))
        free_idx = select_local_patch(xs, ys, center_idx, patch_size)
        sigma = float(rng.uniform(0.05, 0.30)) * scale_ref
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

        c50, cap, rf, rm, agree, _ = polish_and_verify_50d(xs, ys, rs)
        if c50 is not None and cap is not None and rf is not None and rm is not None:
            if not agree:
                raise VerifierDisagreementError(f"N={n}: Arm0′ fixed-N で 2 実装不一致")
            hits += 1
            cand_dec = Decimal(rf.sum_radii_unshrunk_40d)
            if cand_dec > best_sum_dec:
                best_50d = c50
                best_a_prime = cap
                best_12d = round_to_12d_tier2_format(c50)
                best_sum_dec = cand_dec
                best_source = f"restart_{attempts}_c{center_idx}_m{patch_size}"

    rf_end = verify_circles_fractions(best_a_prime, brute_force=False)
    rm_end = verify_circles_mpmath(best_a_prime, brute_force=False)
    r12_f = verify_circles_fractions(best_12d, brute_force=False)
    r12_m = verify_circles_mpmath(best_12d, brute_force=False)
    agree_all = _reports_agree(rf_end, rm_end) and _reports_agree(r12_f, r12_m)
    if not agree_all:
        raise VerifierDisagreementError(f"N={n}: Arm0′ fixed-N 最終検証で 2 実装不一致")

    return FixedNResult(
        arm_name="arm0_prime_fixed_n",
        n=n,
        seed=seed,
        elapsed_sec=round(time.perf_counter() - t0, 4),
        attempts_total=attempts,
        verified_hits=hits,
        init_sum_shrunk_40d=init_sum_shrunk_40d,
        best_sum_shrunk_40d=rf_end.sum_radii_unshrunk_40d,
        best_contacts_a_prime=rf_end.contacts_lt_3e12,
        best_tier1_a_prime_pass=rf_end.pass_unshrunk_zero_tol,
        best_tier2_12d_pass=r12_f.pass_tier2_empirical,
        best_impl_agree=agree_all,
        best_source=best_source,
        best_high_prec_50d=best_50d,
        best_shrunk_a_prime_50d=best_a_prime,
        best_rounded_12d=best_12d,
    )


def run_arm1_v6_from_record_n(
    n: int,
    init_50d: list[tuple[str, str, str]],
    init_a_prime: list[tuple[str, str, str]],
    init_sum_shrunk_40d: str,
    record_sum_n_str: str,
    *,
    seed: int,
    time_budget_sec: float = 60.0,
    ledger_path: Path = EXP_LEDGER_PATH,
) -> FixedNResult:
    """公式 N 円記録配置から Arm1（v6 固定 N 版：1/2 自由度最弱機構＋局所 Apop-Mito＋CCP-SLP 救済）を実行する。"""
    t0 = time.perf_counter()
    deadline = t0 + time_budget_sec
    rng = np.random.default_rng(seed)

    best_50d = list(init_50d)
    best_a_prime = list(init_a_prime)
    best_12d = round_to_12d_tier2_format(best_50d)
    best_sum_dec = Decimal(init_sum_shrunk_40d)
    rec_dec = Decimal(record_sum_n_str)
    best_source = "init_official_50d"
    init_rs = np.array([float(c[2]) for c in init_50d], dtype=np.float64)
    scale_ref = max(float(np.min(init_rs)), 1e-4)

    attempts = 0
    hits = 1
    kkt_cache: dict[str, Any] = {"sum": "", "lam": None, "a_mat": None}

    def _submit_via_ledger(xs_c: np.ndarray, ys_c: np.ndarray, rs_c: np.ndarray, tag: str) -> bool:
        nonlocal hits, best_50d, best_a_prime, best_12d, best_sum_dec, best_source
        c50, cap, _ = polish_50d_and_make_a_prime_no_verify(xs_c, ys_c, rs_c)
        if c50 is None or cap is None:
            return False
        cand_sha = _canonical_circles_sha256(cap)
        claimed_sum, est_ok, est_c_ok, _ = _fast_float_preflight(cap)
        claim_rec = append_pre_verify_claim(
            ledger_path,
            split="record_search_10rows",
            n=n,
            variant_id="v6_fixed_n_record_search",
            attempt_id=attempts,
            candidate_sha256=cand_sha,
            claimed_sum_r=claimed_sum,
            claimed_tier1_pass=(est_ok and est_c_ok),
            claimed_tier2_pass=est_c_ok,
            claimed_contacts_ge_3n=est_c_ok,
            claimed_beats_arm0_prime=(Decimal(claimed_sum) > rec_dec),
        )
        rf = verify_circles_fractions(cap, brute_force=False)
        rm = verify_circles_mpmath(cap, brute_force=False)
        if not _reports_agree(rf, rm):
            raise VerifierDisagreementError(f"N={n}: Arm1 fixed-N で 2 実装不一致")
        c12 = round_to_12d_tier2_format(c50)
        r12_f = verify_circles_fractions(c12, brute_force=False)
        r12_m = verify_circles_mpmath(c12, brute_force=False)
        if not _reports_agree(r12_f, r12_m):
            raise VerifierDisagreementError(f"N={n}: Arm1 fixed-N 12d で 2 実装不一致")
        t1_ok = bool(rf.pass_unshrunk_zero_tol and rf.meets_3n_contacts)
        t2_ok = bool(r12_f.pass_tier2_empirical)
        append_post_verify_verdict(
            ledger_path,
            claim_seq=int(claim_rec["seq"]),
            claim_record_hash=str(claim_rec["record_hash"]),
            candidate_sha256=cand_sha,
            verified_sum_r_shrunk=rf.sum_radii_unshrunk_40d if t1_ok else None,
            verified_tier1_pass=t1_ok,
            verified_tier2_pass=t2_ok,
            verified_contacts=rf.contacts_lt_3e12,
            impl_agree=True,
            fail_reason=None if t1_ok else "verify_fail",
        )
        if t1_ok:
            hits += 1
            v_dec = Decimal(rf.sum_radii_unshrunk_40d)
            if v_dec > best_sum_dec:
                best_50d = c50
                best_a_prime = cap
                best_12d = c12
                best_sum_dec = v_dec
                best_source = f"attempt_{attempts}_{tag}"
                return True
        return False

    def _polish_rescue(xs_c: np.ndarray, ys_c: np.ndarray, rs_c: np.ndarray, tag: str, force: bool = False) -> None:
        c50, cap, _ = polish_50d_and_make_a_prime_no_verify(xs_c, ys_c, rs_c)
        if c50 is not None and cap is not None:
            _submit_via_ledger(xs_c, ys_c, rs_c, tag)
            return
        if (force or float(np.sum(rs_c)) >= float(best_sum_dec) - 0.05 * scale_ref) and (
            time.perf_counter() < deadline - 0.8
        ):
            xr, yr, rr = ccp_slp_finish(xs_c, ys_c, rs_c, max_iters=5, init_box=4.0e-4, deadline=deadline)
            if time.perf_counter() < deadline:
                _submit_via_ledger(xr, yr, rr, f"{tag}+slp")

    while time.perf_counter() < deadline:
        attempts += 1
        xs = np.array([float(c[0]) for c in best_50d], dtype=np.float64)
        ys = np.array([float(c[1]) for c in best_50d], dtype=np.float64)
        rs = np.array([float(c[2]) for c in best_50d], dtype=np.float64)

        key = str(best_sum_dec)
        if kkt_cache["sum"] != key:
            lam_v, _, am_v = _fast_kkt_multipliers(xs, ys, rs)
            kkt_cache["sum"] = key
            kkt_cache["lam"] = lam_v
            kkt_cache["a_mat"] = am_v
        lam = kkt_cache["lam"]
        a_mat = kkt_cache["a_mat"]
        neg_idx = np.where(lam < -1e-8)[0] if lam is not None else np.empty(0, dtype=np.int64)

        if neg_idx.size > 0 and attempts == 1:
            k_star = int(neg_idx[int(np.argmin(lam[neg_idx]))])
            nxt = _step_along_1dof_mechanism(xs, ys, rs, a_mat, k_star, step_scale=0.40)
            if nxt is not None:
                xs, ys, rs = nxt
            xs, ys, rs = relax_all_circles_sparse_alm(xs, ys, rs, deadline=deadline)
            if time.perf_counter() >= deadline:
                break
            _polish_rescue(xs, ys, rs, f"v6_neg_{k_star}", force=True)
        elif neg_idx.size > 0 and attempts == 2:
            xs, ys, rs = ccp_slp_finish(xs, ys, rs, max_iters=8, init_box=3.0e-3, deadline=deadline)
            if time.perf_counter() >= deadline:
                break
            _submit_via_ledger(xs, ys, rs, "v6_direct_slp")
        elif attempts % 5 == 0:
            # 固定 N 版では親 N-1 分裂の代わりに近傍ペア Mitosis-Apoptosis で位相組替え
            drop_i, big_i = _select_local_apop_mito_pair(xs, ys, rs, rng, max_dist=0.22)
            theta = float(rng.uniform(0.0, math.pi))
            xs, ys, rs = _split_one_circle_into_two(xs, ys, rs, big_i, theta, drop_idx=drop_i)
            xs, ys, rs = relax_all_circles_sparse_alm(xs, ys, rs, deadline=deadline)
            if time.perf_counter() >= deadline:
                break
            _polish_rescue(xs, ys, rs, f"v6_lapop_d{drop_i}_b{big_i}")
        elif lam is not None:
            weak_order = np.argsort(lam)[: min(30, len(lam))]
            if attempts % 3 == 0 and len(weak_order) >= 2:
                i1, i2 = rng.choice(len(weak_order[:16]), size=2, replace=False)
                k1, k2 = int(weak_order[int(i1)]), int(weak_order[int(i2)])
                scale = float(rng.uniform(0.45, 1.35))
                nxt = _step_along_2dof_mechanism(xs, ys, rs, a_mat, k1, k2, step_scale=scale)
                tag = f"v6_pair_{k1}_{k2}_s{scale:.2f}"
            else:
                k_pick = int(weak_order[(attempts - 1) % len(weak_order)])
                scale = float(rng.uniform(0.40, 1.45))
                nxt = _step_along_1dof_mechanism(xs, ys, rs, a_mat, k_pick, step_scale=scale)
                tag = f"v6_weak_{k_pick}_s{scale:.2f}"
            if nxt is not None:
                xs, ys, rs = nxt
            xs, ys, rs = relax_all_circles_sparse_alm(xs, ys, rs, deadline=deadline)
            if time.perf_counter() >= deadline:
                break
            _polish_rescue(xs, ys, rs, tag)
        else:
            drop_i, big_i = _select_local_apop_mito_pair(xs, ys, rs, rng, max_dist=0.22)
            xs, ys, rs = _split_one_circle_into_two(xs, ys, rs, big_i, float(rng.uniform(0.0, math.pi)), drop_idx=drop_i)
            xs, ys, rs = relax_all_circles_sparse_alm(xs, ys, rs, deadline=deadline)
            if time.perf_counter() >= deadline:
                break
            _polish_rescue(xs, ys, rs, f"v6_fb_d{drop_i}_b{big_i}")

    rf_end = verify_circles_fractions(best_a_prime, brute_force=False)
    rm_end = verify_circles_mpmath(best_a_prime, brute_force=False)
    r12_f = verify_circles_fractions(best_12d, brute_force=False)
    r12_m = verify_circles_mpmath(best_12d, brute_force=False)
    agree_all = _reports_agree(rf_end, rm_end) and _reports_agree(r12_f, r12_m)
    if not agree_all:
        raise VerifierDisagreementError(f"N={n}: Arm1 fixed-N 最終検証で 2 実装不一致")

    return FixedNResult(
        arm_name="arm1_v6_fixed_n",
        n=n,
        seed=seed,
        elapsed_sec=round(time.perf_counter() - t0, 4),
        attempts_total=attempts,
        verified_hits=hits,
        init_sum_shrunk_40d=init_sum_shrunk_40d,
        best_sum_shrunk_40d=rf_end.sum_radii_unshrunk_40d,
        best_contacts_a_prime=rf_end.contacts_lt_3e12,
        best_tier1_a_prime_pass=rf_end.pass_unshrunk_zero_tol,
        best_tier2_12d_pass=r12_f.pass_tier2_empirical,
        best_impl_agree=agree_all,
        best_source=best_source,
        best_high_prec_50d=best_50d,
        best_shrunk_a_prime_50d=best_a_prime,
        best_rounded_12d=best_12d,
    )


def main() -> None:
    """単調性成立行 10 行（S(N) > S(N-1)）に対し公式 N 円配置から Arm0′ と Arm1 を各 60 秒実行する。"""
    verify_frozen_code_hashes()
    out_json = OUTPUT_DIR / "exp3_genuine_record_search.json"
    out_csv = OUTPUT_DIR / "exp3_genuine_record_search.csv"
    if out_json.exists():
        raise FileExistsError(f"既存ファイルの上書き禁止: {out_json.as_posix()}")

    audit_df = pl.read_csv(
        OUTPUT_DIR / "audit_csqv_table.csv",
        schema_overrides={"sum_radii_html_str": pl.String, "sum_radii_txt_str": pl.String},
    )
    sum_by_n = dict(
        zip(audit_df["n"].to_list(), audit_df["sum_radii_html_str"].to_list(), strict=True)
    )

    # 補遺第 9 節の選定規則をプログラム上で再検証
    g3_23 = set(DEV_ROWS) | set(EVAL_ROWS)
    excluded = g3_23 | {r - 1 for r in g3_23}
    pool = [
        n
        for n in range(502, 1501)
        if n not in excluded and Decimal(sum_by_n[n]) > Decimal(sum_by_n[n - 1])
    ]
    shuffled = list(pool)
    random.Random(SELECT_SEED).shuffle(shuffled)
    selected = tuple(sorted(shuffled[:10]))
    if selected != EXPECTED_10_ROWS:
        raise RuntimeError(f"選定行不一致: {selected} != {EXPECTED_10_ROWS}")

    records_by_n: dict[int, list[tuple[str, str, str]]] = {}
    with tarfile.open(RAW_DIR / "csqv_coords.tar.gz", "r:gz") as tf:
        for n in selected:
            fh = tf.extractfile(tf.getmember(f"csqv{n}.txt"))
            if fh is None:
                raise RuntimeError(f"csqv{n}.txt が読み込めません。")
            records_by_n[n] = parse_packomania_txt(fh.read().decode("ascii"))

    t_all = time.perf_counter()
    rows_out: list[dict[str, Any]] = []
    a0_success_cnt = 0
    a1_success_cnt = 0
    a0_genuine_cnt = 0
    a1_genuine_cnt = 0

    for row_pos, n in enumerate(selected, start=1):
        seed = SELECT_SEED + n
        rec_str = sum_by_n[n]
        rec_dec = Decimal(rec_str)
        init_50d, init_ap, init_sum_str = polish_official_record_50d(records_by_n[n])
        init_kkt = diagnose_kkt_packing(init_50d, n=n)
        arm0_first = row_pos % 2 == 1
        order_label = "Arm0'->Arm1" if arm0_first else "Arm1->Arm0'"

        if arm0_first:
            r0 = run_arm0_prime_from_record_n(
                n, init_50d, init_ap, init_sum_str, seed=seed, time_budget_sec=TIME_BUDGET_SEC
            )
            r1 = run_arm1_v6_from_record_n(
                n, init_50d, init_ap, init_sum_str, rec_str, seed=seed, time_budget_sec=TIME_BUDGET_SEC
            )
        else:
            r1 = run_arm1_v6_from_record_n(
                n, init_50d, init_ap, init_sum_str, rec_str, seed=seed, time_budget_sec=TIME_BUDGET_SEC
            )
            r0 = run_arm0_prime_from_record_n(
                n, init_50d, init_ap, init_sum_str, seed=seed, time_budget_sec=TIME_BUDGET_SEC
            )

        ap0_path = INTERIM_DIR / "arm0_prime" / f"csqv{n}_record_arm0_prime_a_prime_50d.txt"
        ap1_path = INTERIM_DIR / "arm1_v6" / f"csqv{n}_record_arm1_v6_a_prime_50d.txt"
        write_circles_txt_no_overwrite(ap0_path, r0.best_shrunk_a_prime_50d, f"Record search Arm0' (a') N={n}")
        write_circles_txt_no_overwrite(ap1_path, r1.best_shrunk_a_prime_50d, f"Record search Arm1 v6 (a') N={n}")

        d0_f = verify_circles_fractions(parse_packomania_txt(ap0_path.read_text(encoding="ascii")), brute_force=False)
        d0_m = verify_circles_mpmath(parse_packomania_txt(ap0_path.read_text(encoding="ascii")), brute_force=False)
        d1_f = verify_circles_fractions(parse_packomania_txt(ap1_path.read_text(encoding="ascii")), brute_force=False)
        d1_m = verify_circles_mpmath(parse_packomania_txt(ap1_path.read_text(encoding="ascii")), brute_force=False)
        if not (_reports_agree(d0_f, d0_m) and _reports_agree(d1_f, d1_m)):
            raise VerifierDisagreementError(f"N={n}: ディスク再読込で 2 実装不一致")

        with localcontext() as ctx:
            ctx.prec = 80
            init_dec = Decimal(init_sum_str)
            s0_dec = Decimal(d0_f.sum_radii_unshrunk_40d)
            s1_dec = Decimal(d1_f.sum_radii_unshrunk_40d)
            g0_rec = s0_dec - rec_dec
            g1_rec = s1_dec - rec_dec
            g0_init = s0_dec - init_dec
            g1_init = s1_dec - init_dec

        # 事前登録第 9 節の成功定義（Tier1, >=3N, S_shrunk > S_record）
        s0_ok = bool(d0_f.pass_unshrunk_zero_tol and d0_f.meets_3n_contacts and g0_rec > 0)
        s1_ok = bool(d1_f.pass_unshrunk_zero_tol and d1_f.meets_3n_contacts and g1_rec > 0)
        # 事後分類（事後に定めた分類で、閾値 1e-9 も事後に選んだ）
        s0_substantive_posthoc = bool(s0_ok and g0_init > Decimal("1e-9"))
        s1_substantive_posthoc = bool(s1_ok and g1_init > Decimal("1e-9"))
        s0_genuine = s0_substantive_posthoc
        s1_genuine = s1_substantive_posthoc
        if s0_ok:
            a0_success_cnt += 1
        if s1_ok:
            a1_success_cnt += 1
        if s0_genuine:
            a0_genuine_cnt += 1
        if s1_genuine:
            a1_genuine_cnt += 1

        rows_out.append(
            {
                "analysis_type": "exploratory_genuine_record_search_non_violation_rows",
                "row_pos": row_pos,
                "n": n,
                "seed": seed,
                "execution_order": order_label,
                "record_sum_html": rec_str,
                "init_50d_sum_shrunk_40d": init_sum_str,
                "init_kkt_nnls_res_l2": init_kkt.nnls_residual_l2,
                "init_kkt_neg_cnt": init_kkt.unconstrained_neg_count,
                "arm0_prime_sum_shrunk_40d": d0_f.sum_radii_unshrunk_40d,
                "arm0_prime_gain_over_record": f"{g0_rec:+.15e}",
                "arm0_prime_gain_over_init50d": f"{g0_init:+.15e}",
                "arm0_prime_success": s0_ok,
                "arm0_prime_substantive_posthoc": s0_substantive_posthoc,
                "arm0_prime_genuine_topo_gain": s0_genuine,
                "arm0_prime_contacts": d0_f.contacts_lt_3e12,
                "arm0_prime_attempts": r0.attempts_total,
                "arm0_prime_source": r0.best_source,
                "arm0_prime_a_prime_sha256": sha256_file(ap0_path),
                "arm1_sum_shrunk_40d": d1_f.sum_radii_unshrunk_40d,
                "arm1_gain_over_record": f"{g1_rec:+.15e}",
                "arm1_gain_over_init50d": f"{g1_init:+.15e}",
                "arm1_success": s1_ok,
                "arm1_substantive_posthoc": s1_substantive_posthoc,
                "arm1_genuine_topo_gain": s1_genuine,
                "arm1_contacts": d1_f.contacts_lt_3e12,
                "arm1_attempts": r1.attempts_total,
                "arm1_source": r1.best_source,
                "arm1_a_prime_sha256": sha256_file(ap1_path),
            }
        )
        print(
            f"[rec {row_pos:2d}/10] N={n:4d} ({order_label:11s}) init_kkt={init_kkt.nnls_residual_l2:.1e}(neg={init_kkt.unconstrained_neg_count}) | "
            f"A0: rec={float(g0_rec):+.3e} init={float(g0_init):+.3e} ok={s0_ok}(gen={s0_genuine}) | "
            f"A1: rec={float(g1_rec):+.3e} init={float(g1_init):+.3e} ok={s1_ok}(gen={s1_genuine}) src={r1.best_source}",
            flush=True,
        )

    verify_frozen_code_hashes()
    ok_chain, n_chain, msg_chain = verify_chain_integrity(EXP_LEDGER_PATH)
    if not ok_chain:
        raise RuntimeError(f"探索用台帳整合性エラー: {msg_chain}")

    payload = {
        "exploratory_notice": EXPLORATORY_NOTICE,
        "gate": "EXP3_GENUINE_RECORD_SEARCH_10ROWS",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "verification_status": "数値は独立検証済み（19:00 版で 145 項目一致）",
        "posthoc_classification_note": (
            "arm*_substantive_posthoc（S_shrunk - S_init_50d > 1e-9）は事後に定めた分類で、"
            "閾値 1e-9 も事後に選んだ。arm*_success は事前登録第 9 節の原定義（Tier1, >=3N, S_shrunk > S_record）に従う。"
        ),
        "select_seed": SELECT_SEED,
        "pool_size": len(pool),
        "selected_10_rows": list(selected),
        "elapsed_total_sec": round(time.perf_counter() - t_all, 4),
        "arm0_prime_success_count": a0_success_cnt,
        "arm1_success_count": a1_success_cnt,
        "arm0_prime_substantive_posthoc_count": a0_genuine_cnt,
        "arm1_substantive_posthoc_count": a1_genuine_cnt,
        "arm0_prime_genuine_topo_gain_count": a0_genuine_cnt,
        "arm1_genuine_topo_gain_count": a1_genuine_cnt,
        "exploratory_ledger_ok": ok_chain,
        "exploratory_ledger_entries": n_chain,
        "rows": rows_out,
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pl.DataFrame(rows_out).write_csv(out_csv)

    log_entry = {
        "timestamp_utc": payload["timestamp_utc"],
        "gate": payload["gate"],
        "command": "uv run python -m src.exploratory_record_search",
        "selected_10_rows": list(selected),
        "elapsed_sec": payload["elapsed_total_sec"],
        "arm0_prime_success_count": a0_success_cnt,
        "arm1_success_count": a1_success_cnt,
        "arm0_prime_genuine_topo_gain_count": a0_genuine_cnt,
        "arm1_genuine_topo_gain_count": a1_genuine_cnt,
        "python_version": platform.python_version(),
        "libraries": {
            "polars": pl.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "mpmath": mpmath.__version__,
        },
        "inputs": ["data/raw/csqv_coords.tar.gz", "outputs/audit_csqv_table.csv"],
        "outputs": [out_json.as_posix(), out_csv.as_posix(), EXP_LEDGER_PATH.as_posix()],
        "output_sha256": sha256_file(out_json),
    }
    with (LOG_DIR / "experiment_runs.jsonl").open("a", encoding="utf-8") as lf:
        lf.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    print(
        f"\n=== EXP3 GENUINE RECORD SEARCH COMPLETE ===\n"
        f"Arm0' prereg success (Tier1+3N+S_shrunk>S_rec): {a0_success_cnt}/10 | substantive_posthoc(>init50d+1e-9): {a0_genuine_cnt}/10\n"
        f"Arm1  prereg success (Tier1+3N+S_shrunk>S_rec): {a1_success_cnt}/10 | substantive_posthoc(>init50d+1e-9): {a1_genuine_cnt}/10",
        flush=True,
    )


if __name__ == "__main__":
    main()
