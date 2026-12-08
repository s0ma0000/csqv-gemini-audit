"""G5 並列実行オーケストレータ:
1) 現行 11 行の 30 分 (1800 秒) v6 研磨（最優先）
2) 空いたコアでの G5 段階 B/C 候補 60 秒スクリーニング
3) 当たった G5 候補の 10〜30 分延長研磨（--mode extend）

規則遵守:
- 既存の凍結コード 7 ファイル、主台帳 `logs/arm1_claims_chain.jsonl`、commitment v1〜v3 は一切変更しない。
- G5 専用ハッシュ連鎖台帳 `logs/g5_claims_chain.jsonl` を `fcntl.flock` で排他制御し、検証前に予想を記録する。
- CPU コア数を自動計測し、1 コアを残して並列実行（各ワーカーは BLAS 1 スレッド固定）。
- 現行値（または超えるべき値 max(Packo, Hill)）を 1e-9 より大きく上回った場合のみ新しい `(a′)` を保存する。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import fcntl
import hashlib
import json
import math
import os
import platform
import tarfile
import time
from datetime import UTC, datetime
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any

# マルチプロセス起動前に BLAS スレッド数を 1 に固定（コア競合防止）
for _env_key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_key] = "1"

import mpmath  # noqa: F401
import numpy as np
import polars as pl

from src.arm0_prime_solver import (
    make_shrunk_artifact_a_prime,
    polish_and_verify_50d,
    relax_all_circles_sparse_alm,
)
from src.arm0_solver import (
    _extract_contacts_float,
    _polish_contact_graph_to_50d,
    _reports_agree,
    enumerate_apollonian_voids,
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
from src.exploratory_eval_ablation import verify_frozen_code_hashes
from src.prepare_packomania_submission_12d import INDEP_VERIFIED_8, PENDING_VERIFY_3
from src.verifier_fractions import parse_packomania_txt, verify_circles_fractions
from src.verifier_mpmath import verify_circles_mpmath

OUTPUT_DIR = Path("outputs")
LOG_DIR = Path("logs")
RAW_TAR = Path("data/raw/csqv_coords.tar.gz")
HILLENBRAND_CSV = Path("data/interim/hillenbrand_results_2026-12-01.csv")
G5_LEDGER_PATH = LOG_DIR / "g5_claims_chain.jsonl"
G5_LOCK_PATH = LOG_DIR / ".g5_claims_chain.lock"

POLISH_DIR = Path("data/interim/g5_polish_11rows")
SCREEN_DIR = Path("data/interim/g5_screen_hits")
EXTEND_DIR = Path("data/interim/g5_extend_hits")

IMPROVE_THRESHOLD = Decimal("1e-9")


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 を返す。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_circles_txt(path: Path, circles: list[tuple[str, str, str]]) -> None:
    """`(x, y, r)` 列を Packomania 4 列形式（1 始まり連番）で書き出す。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{idx} {x} {y} {r}" for idx, (x, y, r) in enumerate(circles, start=1)]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def locked_append_pre_claim(**kwargs: Any) -> dict[str, Any]:
    """ファイルロック下で G5 台帳へ検証前申告を追記する。"""
    G5_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with G5_LOCK_PATH.open("a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        try:
            return append_pre_verify_claim(G5_LEDGER_PATH, **kwargs)
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


def locked_append_post_verdict(**kwargs: Any) -> dict[str, Any]:
    """ファイルロック下で G5 台帳へ検証後実判定を追記する。"""
    G5_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with G5_LOCK_PATH.open("a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        try:
            return append_post_verify_verdict(G5_LEDGER_PATH, **kwargs)
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


def recover_unshrunk_50d_from_circles(
    circles: list[tuple[str, str, str]],
) -> list[tuple[str, str, str]]:
    """`(a′)` または 12 桁公式配置から無縮小 50 桁接触グラフ不動点を復元する。"""
    n = len(circles)
    xs = np.array([float(c[0]) for c in circles], dtype=np.float64)
    ys = np.array([float(c[1]) for c in circles], dtype=np.float64)
    rs = np.array([float(c[2]) for c in circles], dtype=np.float64)

    for tol in (3e-12, 1e-11, 1e-10, 1e-8, 1e-7):
        w_c, p_c = _extract_contacts_float(xs, ys, rs, tol=tol)
        if len(w_c) + len(p_c) < 3 * n:
            continue
        c50, _, _ = _polish_contact_graph_to_50d(xs, ys, rs, w_c, p_c)
        if c50 is not None:
            return c50

    xr, yr, rr = ccp_slp_finish(xs, ys, rs, max_iters=6, init_box=1.0e-5)
    c50, _, _ = polish_50d_and_make_a_prime_no_verify(xr, yr, rr)
    if c50 is not None:
        return c50
    return list(circles)


def read_official_tar_circles(n: int) -> list[tuple[str, str, str]]:
    """`data/raw/csqv_coords.tar.gz` から `csqv{n}.txt` の座標を読み出す。"""
    target_name = f"csqv{n}.txt"
    with tarfile.open(RAW_TAR, "r:gz") as tf:
        try:
            member = tf.getmember(target_name)
        except KeyError as exc:
            raise FileNotFoundError(f"tar 内に {target_name} がありません") from exc
        fobj = tf.extractfile(member)
        if fobj is None:
            raise FileNotFoundError(f"tar 内 {target_name} の抽出に失敗しました")
        text = fobj.read().decode("ascii", errors="replace")
    return parse_packomania_txt(text)


def build_initial_packing_for_g5(
    n: int,
    start_mode: str,
    deadline: float,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]], str, str]:
    """G5 探索用の初期配置 (init_50d, init_a_prime, init_sum_40d, init_note) を構築する。"""
    if start_mode == "from_n":
        c12 = read_official_tar_circles(n)
        c50 = recover_unshrunk_50d_from_circles(c12)
        cap = make_shrunk_artifact_a_prime(c50)
        rf = verify_circles_fractions(cap, brute_force=False)
        rm = verify_circles_mpmath(cap, brute_force=False)
        if not _reports_agree(rf, rm):
            raise VerifierDisagreementError(f"N={n}: from_n 初期研磨で 2 実装不一致")
        if rf.pass_unshrunk_zero_tol and rf.meets_3n_contacts:
            return c50, cap, rf.sum_radii_unshrunk_40d, "from_official_n_50d"
        xs = np.array([float(c[0]) for c in c12], dtype=np.float64)
        ys = np.array([float(c[1]) for c in c12], dtype=np.float64)
        rs = np.array([float(c[2]) for c in c12], dtype=np.float64)
        xr, yr, rr = ccp_slp_finish(xs, ys, rs, max_iters=6, init_box=2.0e-4, deadline=deadline)
        c50_2, cap_2, rf2, _rm2, agree2, _ = polish_and_verify_50d(xr, yr, rr)
        if agree2 and c50_2 is not None and cap_2 is not None and rf2 is not None:
            return c50_2, cap_2, rf2.sum_radii_unshrunk_40d, "from_official_n_slp50d"
        raise RuntimeError(f"N={n}: from_n 初期配置の 50 桁化に失敗")

    if start_mode == "from_n_minus_1":
        c_prev = read_official_tar_circles(n - 1)
        xs = np.array([float(c[0]) for c in c_prev], dtype=np.float64)
        ys = np.array([float(c[1]) for c in c_prev], dtype=np.float64)
        rs = np.array([float(c[2]) for c in c_prev], dtype=np.float64)
        voids = enumerate_apollonian_voids(xs, ys, rs, feas_tol=1e-10)
        if not voids:
            raise RuntimeError(f"N={n}: 親 N-1 に有効空隙が見つかりません")
        v0 = voids[0]
        xs_n = np.append(xs, v0.x)
        ys_n = np.append(ys, v0.y)
        rs_n = np.append(rs, v0.r)
        c50, cap, rf, _rm, agree, _ = polish_and_verify_50d(xs_n, ys_n, rs_n)
        if agree and c50 is not None and cap is not None and rf is not None:
            return c50, cap, rf.sum_radii_unshrunk_40d, "from_n_minus_1_void_50d"
        xr, yr, rr = relax_all_circles_sparse_alm(xs_n, ys_n, rs_n, deadline=deadline)
        xr, yr, rr = ccp_slp_finish(xr, yr, rr, max_iters=6, init_box=4.0e-4, deadline=deadline)
        c50, cap, rf, _rm, agree, _ = polish_and_verify_50d(xr, yr, rr)
        if agree and c50 is not None and cap is not None and rf is not None:
            return c50, cap, rf.sum_radii_unshrunk_40d, "from_n_minus_1_void_alm_slp"
        raise RuntimeError(f"N={n}: from_n_minus_1 初期配置の 50 桁化に失敗")

    if start_mode == "from_n_plus_1_drop_min":
        c_next = read_official_tar_circles(n + 1)
        rs_next = np.array([float(c[2]) for c in c_next], dtype=np.float64)
        drop_idx = int(np.argmin(rs_next))
        kept = [c for i, c in enumerate(c_next) if i != drop_idx]
        xs = np.array([float(c[0]) for c in kept], dtype=np.float64)
        ys = np.array([float(c[1]) for c in kept], dtype=np.float64)
        rs = np.array([float(c[2]) for c in kept], dtype=np.float64)
        xr, yr, rr = relax_all_circles_sparse_alm(xs, ys, rs, deadline=deadline)
        xr, yr, rr = ccp_slp_finish(xr, yr, rr, max_iters=6, init_box=4.0e-4, deadline=deadline)
        c50, cap, rf, _rm, agree, _ = polish_and_verify_50d(xr, yr, rr)
        if agree and c50 is not None and cap is not None and rf is not None:
            return c50, cap, rf.sum_radii_unshrunk_40d, "from_n_plus_1_drop_min_50d"
        raise RuntimeError(f"N={n}: from_n_plus_1_drop_min 初期配置の 50 桁化に失敗")

    raise ValueError(f"未対応の start_mode: {start_mode}")


def run_v6_fixed_n_core(
    *,
    n: int,
    split_tag: str,
    variant_id: str,
    init_50d: list[tuple[str, str, str]],
    init_a_prime: list[tuple[str, str, str]],
    init_sum_shrunk_40d: str,
    target_sum_str: str,
    seed: int,
    time_budget_sec: float,
) -> dict[str, Any]:
    """固定 N 上で凍結 v6 部品を実行し、改善候補を G5 台帳経由で 2 実装検証する。"""
    t0 = time.perf_counter()
    deadline = t0 + time_budget_sec
    rng = np.random.default_rng(seed)

    best_50d = list(init_50d)
    best_a_prime = list(init_a_prime)
    best_sum_dec = Decimal(init_sum_shrunk_40d)
    init_sum_dec = Decimal(init_sum_shrunk_40d)
    target_dec = Decimal(target_sum_str)
    best_source = "init"

    init_rs = np.array([float(c[2]) for c in init_50d], dtype=np.float64)
    scale_ref = max(float(np.min(init_rs)), 1e-4)

    attempts = 0
    claims_submitted = 0
    verified_improvements = 0
    kkt_cache: dict[str, Any] = {"sum": "", "lam": None, "a_mat": None}

    def _verify_and_record(
        c50: list[tuple[str, str, str]],
        cap: list[tuple[str, str, str]],
        tag: str,
    ) -> bool:
        nonlocal claims_submitted, verified_improvements, best_50d, best_a_prime, best_sum_dec, best_source
        claimed_sum, est_ok, est_c_ok, _ = _fast_float_preflight(cap)
        # 現行最良値を上回る見込みがある場合のみ台帳記録＋厳密 2 実装検証へ回す
        if Decimal(claimed_sum) <= best_sum_dec:
            return False

        cand_sha = _canonical_circles_sha256(cap)
        claims_submitted += 1
        claim_rec = locked_append_pre_claim(
            split=split_tag,
            n=n,
            variant_id=variant_id,
            attempt_id=attempts,
            candidate_sha256=cand_sha,
            claimed_sum_r=claimed_sum,
            claimed_tier1_pass=(est_ok and est_c_ok),
            claimed_tier2_pass=est_c_ok,
            claimed_contacts_ge_3n=est_c_ok,
            claimed_beats_arm0_prime=(Decimal(claimed_sum) > target_dec),
            note=tag,
        )

        rf = verify_circles_fractions(cap, brute_force=False)
        rm = verify_circles_mpmath(cap, brute_force=False)
        if not _reports_agree(rf, rm):
            raise VerifierDisagreementError(f"N={n}: G5 {split_tag} で 2 実装不一致")
        c12 = round_to_12d_tier2_format(c50)
        r12_f = verify_circles_fractions(c12, brute_force=False)
        r12_m = verify_circles_mpmath(c12, brute_force=False)
        if not _reports_agree(r12_f, r12_m):
            raise VerifierDisagreementError(f"N={n}: G5 {split_tag} 12d で 2 実装不一致")

        t1_ok = bool(rf.pass_unshrunk_zero_tol and rf.meets_3n_contacts)
        t2_ok = bool(r12_f.pass_tier2_empirical)
        locked_append_post_verdict(
            claim_seq=int(claim_rec["seq"]),
            claim_record_hash=str(claim_rec["record_hash"]),
            candidate_sha256=cand_sha,
            verified_sum_r_shrunk=rf.sum_radii_unshrunk_40d if t1_ok else None,
            verified_tier1_pass=t1_ok,
            verified_tier2_pass=t2_ok,
            verified_contacts=rf.contacts_lt_3e12,
            impl_agree=True,
            fail_reason="" if t1_ok else "verify_fail",
        )
        if t1_ok:
            v_dec = Decimal(rf.sum_radii_unshrunk_40d)
            if v_dec > best_sum_dec:
                best_50d = c50
                best_a_prime = cap
                best_sum_dec = v_dec
                best_source = f"attempt_{attempts}_{tag}"
                verified_improvements += 1
                return True
        return False

    def _polish_and_rescue(
        xs_c: np.ndarray, ys_c: np.ndarray, rs_c: np.ndarray, tag: str, force: bool = False
    ) -> None:
        c50, cap, _ = polish_50d_and_make_a_prime_no_verify(xs_c, ys_c, rs_c)
        if c50 is not None and cap is not None:
            _verify_and_record(c50, cap, tag)
            return
        if (force or float(np.sum(rs_c)) >= float(best_sum_dec) - 0.05 * scale_ref) and (
            time.perf_counter() < deadline - 1.0
        ):
            xr, yr, rr = ccp_slp_finish(
                xs_c, ys_c, rs_c, max_iters=5, init_box=4.0e-4, deadline=deadline
            )
            if time.perf_counter() < deadline:
                c50_r, cap_r, _ = polish_50d_and_make_a_prime_no_verify(xr, yr, rr)
                if c50_r is not None and cap_r is not None:
                    _verify_and_record(c50_r, cap_r, f"{tag}+slp")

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
            _polish_and_rescue(xs, ys, rs, f"v6_neg_{k_star}", force=True)
        elif neg_idx.size > 0 and attempts == 2:
            xs, ys, rs = ccp_slp_finish(
                xs, ys, rs, max_iters=8, init_box=3.0e-3, deadline=deadline
            )
            if time.perf_counter() >= deadline:
                break
            c50_d, cap_d, _ = polish_50d_and_make_a_prime_no_verify(xs, ys, rs)
            if c50_d is not None and cap_d is not None:
                _verify_and_record(c50_d, cap_d, "v6_direct_slp")
        elif attempts % 5 == 0:
            drop_i, big_i = _select_local_apop_mito_pair(xs, ys, rs, rng, max_dist=0.22)
            theta = float(rng.uniform(0.0, math.pi))
            xs, ys, rs = _split_one_circle_into_two(xs, ys, rs, big_i, theta, drop_idx=drop_i)
            xs, ys, rs = relax_all_circles_sparse_alm(xs, ys, rs, deadline=deadline)
            if time.perf_counter() >= deadline:
                break
            _polish_and_rescue(xs, ys, rs, f"v6_lapop_d{drop_i}_b{big_i}")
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
            _polish_and_rescue(xs, ys, rs, tag)
        else:
            drop_i, big_i = _select_local_apop_mito_pair(xs, ys, rs, rng, max_dist=0.22)
            xs, ys, rs = _split_one_circle_into_two(
                xs, ys, rs, big_i, float(rng.uniform(0.0, math.pi)), drop_idx=drop_i
            )
            xs, ys, rs = relax_all_circles_sparse_alm(xs, ys, rs, deadline=deadline)
            if time.perf_counter() >= deadline:
                break
            _polish_and_rescue(xs, ys, rs, f"v6_fb_d{drop_i}_b{big_i}")

    rf_end = verify_circles_fractions(best_a_prime, brute_force=False)
    rm_end = verify_circles_mpmath(best_a_prime, brute_force=False)
    if not _reports_agree(rf_end, rm_end):
        raise VerifierDisagreementError(f"N={n}: 最終検証で 2 実装不一致")

    end_dec = Decimal(rf_end.sum_radii_unshrunk_40d)
    gain_over_init = end_dec - init_sum_dec
    return {
        "n": n,
        "seed": seed,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "attempts_total": attempts,
        "claims_submitted": claims_submitted,
        "verified_improvements": verified_improvements,
        "init_sum_shrunk_40d": init_sum_shrunk_40d,
        "best_sum_shrunk_40d": rf_end.sum_radii_unshrunk_40d,
        "gain_over_init": float(gain_over_init),
        "gain_over_init_gt_1e9": bool(gain_over_init > IMPROVE_THRESHOLD),
        "best_contacts_a_prime": int(rf_end.contacts_lt_3e12),
        "best_tier1_a_prime_pass": bool(rf_end.pass_unshrunk_zero_tol),
        "best_meets_3n": bool(rf_end.meets_3n_contacts),
        "best_impl_agree": True,
        "best_source": best_source,
        "best_a_prime_circles": best_a_prime,
    }


def polish_single_row_worker(job: dict[str, Any]) -> dict[str, Any]:
    """ワーカー関数: 現行 11 行の 1 行を 30 分 v6 で研磨する。"""
    n = int(job["n"])
    src_path = Path(job["src_a_prime_path"])
    budget_sec = float(job["budget_sec"])
    seed = int(job["seed"])
    hill_exact_str = str(job["hill_exact_str"])
    hill_12d_str = str(job["hill_12d_str"])
    packo_12d_str = str(job["packo_12d_str"])

    init_a_prime = parse_packomania_txt(src_path.read_text(encoding="utf-8"))
    rf0 = verify_circles_fractions(init_a_prime, brute_force=False)
    rm0 = verify_circles_mpmath(init_a_prime, brute_force=False)
    if not _reports_agree(rf0, rm0):
        raise VerifierDisagreementError(f"N={n}: 初期 (a′) で 2 実装不一致")
    init_sum_40d = rf0.sum_radii_unshrunk_40d
    init_50d = recover_unshrunk_50d_from_circles(init_a_prime)

    core = run_v6_fixed_n_core(
        n=n,
        split_tag="g5_polish_11rows",
        variant_id="v6_fixed_n_polish_30m",
        init_50d=init_50d,
        init_a_prime=init_a_prime,
        init_sum_shrunk_40d=init_sum_40d,
        target_sum_str=init_sum_40d,
        seed=seed,
        time_budget_sec=budget_sec,
    )

    saved_new = False
    new_rel_path: str | None = None
    new_sha256: str | None = None
    if core["gain_over_init_gt_1e9"] and core["best_tier1_a_prime_pass"] and core["best_meets_3n"]:
        out_p = POLISH_DIR / f"csqv{n}_g5_polished_a_prime_50d.txt"
        write_circles_txt(out_p, core["best_a_prime_circles"])
        saved_new = True
        new_rel_path = out_p.as_posix()
        new_sha256 = sha256_file(out_p)

    hill_frac = Fraction(hill_exact_str)
    with localcontext() as ctx:
        ctx.prec = 80
        hill_dec = Decimal(hill_frac.numerator) / Decimal(hill_frac.denominator)
        prev_dec = Decimal(init_sum_40d)
        final_dec = Decimal(core["best_sum_shrunk_40d"]) if saved_new else prev_dec
        diff_vs_hill_prev = float(prev_dec - hill_dec)
        diff_vs_hill_final = float(final_dec - hill_dec)
        delta_final_vs_prev = float(final_dec - prev_dec)

    rec = {
        "job_type": "polish_11rows",
        "n": n,
        "source_tag": job["source_tag"],
        "seed": seed,
        "budget_sec": budget_sec,
        "elapsed_sec": core["elapsed_sec"],
        "attempts_total": core["attempts_total"],
        "claims_submitted": core["claims_submitted"],
        "verified_improvements": core["verified_improvements"],
        "packomania_2026_11_17": packo_12d_str,
        "hillenbrand_2026_12_01_12d": hill_12d_str,
        "prev_sum_shrunk_40d": init_sum_40d,
        "raw_best_sum_shrunk_40d": core["best_sum_shrunk_40d"],
        "final_adopted_sum_shrunk_40d": core["best_sum_shrunk_40d"] if saved_new else init_sum_40d,
        "raw_gain_over_prev": core["gain_over_init"],
        "adopted_gain_over_prev": delta_final_vs_prev,
        "improved_gt_1e9_saved": saved_new,
        "diff_vs_hillenbrand_prev": diff_vs_hill_prev,
        "diff_vs_hillenbrand_final": diff_vs_hill_final,
        "best_contacts_a_prime": core["best_contacts_a_prime"],
        "best_tier1_pass": core["best_tier1_a_prime_pass"],
        "best_meets_3n": core["best_meets_3n"],
        "best_source": core["best_source"],
        "prev_a_prime_path": src_path.as_posix(),
        "prev_a_prime_sha256": sha256_file(src_path),
        "new_a_prime_path": new_rel_path,
        "new_a_prime_sha256": new_sha256,
        "finished_utc": datetime.now(UTC).isoformat(),
    }
    POLISH_DIR.mkdir(parents=True, exist_ok=True)
    (POLISH_DIR / f"result_n{n}.json").write_text(
        json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return rec


def screen_single_row_worker(job: dict[str, Any]) -> dict[str, Any]:
    """ワーカー関数: G5 新規行を 60 秒（または延長時間）v6 で探索する。"""
    n = int(job["n"])
    start_mode = str(job["start_mode"])
    priority = str(job["priority"])
    budget_sec = float(job["budget_sec"])
    seed = int(job["seed"])
    split_tag = str(job["split_tag"])
    out_dir = Path(job["out_dir"])
    target_exact_str = str(job["target_exact_str"])
    target_12d_str = str(job["target_12d_str"])
    packo_12d_str = str(job["packo_12d_str"])
    hill_12d_str = str(job["hill_12d_str"])
    resume_a_prime_path = job.get("resume_a_prime_path")

    t_start = time.perf_counter()
    deadline = t_start + budget_sec

    # 公式 N 円配置の 50 桁基準値（単なる再研磨と区別するため）
    official_c12 = read_official_tar_circles(n)
    official_c50 = recover_unshrunk_50d_from_circles(official_c12)
    official_cap = make_shrunk_artifact_a_prime(official_c50)
    rf_off = verify_circles_fractions(official_cap, brute_force=False)
    rm_off = verify_circles_mpmath(official_cap, brute_force=False)
    if not _reports_agree(rf_off, rm_off):
        raise VerifierDisagreementError(f"N={n}: 公式配置初期検証で 2 実装不一致")
    official_init_50d_sum = rf_off.sum_radii_unshrunk_40d

    if resume_a_prime_path:
        rp = Path(resume_a_prime_path)
        init_a_prime = parse_packomania_txt(rp.read_text(encoding="utf-8"))
        rf_r = verify_circles_fractions(init_a_prime, brute_force=False)
        rm_r = verify_circles_mpmath(init_a_prime, brute_force=False)
        if not _reports_agree(rf_r, rm_r):
            raise VerifierDisagreementError(f"N={n}: 延長開始配置で 2 実装不一致")
        init_sum_40d = rf_r.sum_radii_unshrunk_40d
        init_50d = recover_unshrunk_50d_from_circles(init_a_prime)
        init_note = f"resume_from_{rp.name}"
    else:
        init_50d, init_a_prime, init_sum_40d, init_note = build_initial_packing_for_g5(
            n, start_mode, deadline=deadline
        )

    remaining = max(5.0, deadline - time.perf_counter())
    core = run_v6_fixed_n_core(
        n=n,
        split_tag=split_tag,
        variant_id=f"v6_g5_{start_mode}",
        init_50d=init_50d,
        init_a_prime=init_a_prime,
        init_sum_shrunk_40d=init_sum_40d,
        target_sum_str=target_12d_str,
        seed=seed,
        time_budget_sec=remaining,
    )

    target_frac = Fraction(target_exact_str)
    with localcontext() as ctx:
        ctx.prec = 80
        target_dec = Decimal(target_frac.numerator) / Decimal(target_frac.denominator)
        best_dec = Decimal(core["best_sum_shrunk_40d"])
        off_dec = Decimal(official_init_50d_sum)
        margin_vs_target = best_dec - target_dec
        gain_vs_official_50d = best_dec - off_dec

    is_hit = bool(
        core["best_tier1_a_prime_pass"]
        and core["best_meets_3n"]
        and margin_vs_target > IMPROVE_THRESHOLD
        and gain_vs_official_50d > IMPROVE_THRESHOLD
    )

    saved_path: str | None = None
    saved_sha256: str | None = None
    if is_hit:
        out_p = out_dir / f"csqv{n}_{split_tag}_a_prime_50d.txt"
        write_circles_txt(out_p, core["best_a_prime_circles"])
        saved_path = out_p.as_posix()
        saved_sha256 = sha256_file(out_p)

    rec = {
        "job_type": split_tag,
        "n": n,
        "priority": priority,
        "start_mode": start_mode,
        "init_note": init_note,
        "seed": seed,
        "budget_sec": budget_sec,
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "attempts_total": core["attempts_total"],
        "claims_submitted": core["claims_submitted"],
        "verified_improvements": core["verified_improvements"],
        "packomania_2026_11_17": packo_12d_str,
        "hillenbrand_2026_12_01_12d": hill_12d_str,
        "target_12d": target_12d_str,
        "official_init_50d_sum_40d": official_init_50d_sum,
        "start_init_sum_40d": init_sum_40d,
        "best_sum_shrunk_40d": core["best_sum_shrunk_40d"],
        "margin_vs_target": float(margin_vs_target),
        "gain_vs_official_50d": float(gain_vs_official_50d),
        "is_hit": is_hit,
        "best_contacts_a_prime": core["best_contacts_a_prime"],
        "best_tier1_pass": core["best_tier1_a_prime_pass"],
        "best_meets_3n": core["best_meets_3n"],
        "best_source": core["best_source"],
        "saved_a_prime_path": saved_path,
        "saved_a_prime_sha256": saved_sha256,
        "finished_utc": datetime.now(UTC).isoformat(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{split_tag}_n{n}.json").write_text(
        json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return rec


def load_reference_maps() -> tuple[dict[int, str], dict[int, tuple[Fraction, str]]]:
    """公式 Packomania 12 桁和マップと Hillenbrand 厳密和マップを読み込む。"""
    audit_df = pl.read_csv(
        OUTPUT_DIR / "audit_csqv_table.csv",
        schema_overrides={"sum_radii_html_str": pl.String, "sum_radii_txt_str": pl.String},
    )
    packo_map = {
        int(r[0]): str(r[1]).strip()
        for r in audit_df.select(["n", "sum_radii_html_str"]).iter_rows()
    }
    hill_map: dict[int, tuple[Fraction, str]] = {}
    with HILLENBRAND_CSV.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            hill_map[int(row["N"])] = (
                Fraction(row["radius_sum_exact"]),
                row["radius_sum_12dp"].strip(),
            )
    return packo_map, hill_map


def parse_args() -> argparse.Namespace:
    """コマンドライン引数を解析する。"""
    p = argparse.ArgumentParser(description="G5 11行30分研磨＋空きコア60秒スクリーニング／延長")
    p.add_argument(
        "--mode",
        choices=("polish_and_screen", "screen_only", "extend"),
        default="polish_and_screen",
    )
    p.add_argument("--workers", type=int, default=0, help="0 の場合は (論理コア数 - 1)")
    p.add_argument("--polish-sec", type=float, default=1800.0)
    p.add_argument("--screen-sec", type=float, default=60.0)
    p.add_argument("--screen-limit", type=int, default=60, help="スクリーニング対象の最大行数")
    p.add_argument("--extend-sec", type=float, default=900.0)
    p.add_argument("--extend-limit", type=int, default=21)
    p.add_argument("--resume", action="store_true", help="完了済み JSON がある行をスキップ")
    return p.parse_args()


def main() -> None:
    """指定モードで G5 並列最適化を実行し、結果 JSON/CSV と台帳整合を出力する。"""
    args = parse_args()
    verify_frozen_code_hashes()

    total_cpus = os.cpu_count() or 4
    workers = args.workers if args.workers > 0 else max(1, total_cpus - 1)
    print(
        f"G5 START mode={args.mode} cpus={total_cpus} workers={workers} "
        f"polish_sec={args.polish_sec} screen_sec={args.screen_sec}",
        flush=True,
    )

    packo_map, hill_map = load_reference_maps()
    ctx = concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, mp_context=__import__("multiprocessing").get_context("spawn")
    )

    polish_results: list[dict[str, Any]] = []
    screen_results: list[dict[str, Any]] = []

    if args.mode == "polish_and_screen":
        # 1. 現行 11 行（大 N から投入して Wave 1 / Wave 2 のバランスを取る）
        all_11 = sorted(
            list(INDEP_VERIFIED_8) + list(PENDING_VERIFY_3),
            key=lambda item: item[0],
            reverse=True,
        )
        polish_jobs: list[dict[str, Any]] = []
        for n, source_tag, rel_path in all_11:
            cached = POLISH_DIR / f"result_n{n}.json"
            if args.resume and cached.exists():
                polish_results.append(json.loads(cached.read_text(encoding="utf-8")))
                continue
            h_frac, h_12d = hill_map[n]
            polish_jobs.append(
                {
                    "n": n,
                    "source_tag": source_tag,
                    "src_a_prime_path": rel_path,
                    "budget_sec": args.polish_sec,
                    "seed": 20261207 + n,
                    "packo_12d_str": packo_map[n],
                    "hill_exact_str": f"{h_frac.numerator}/{h_frac.denominator}",
                    "hill_12d_str": h_12d,
                }
            )

        # 2. G5 スクリーニング対象キュー読込
        queue_data = json.loads(
            (OUTPUT_DIR / "g5_target_queue.json").read_text(encoding="utf-8")
        )
        screen_jobs: list[dict[str, Any]] = []
        for entry in queue_data["entries"][: args.screen_limit]:
            n = int(entry["n"])
            cached = SCREEN_DIR / f"g5_screen_60s_n{n}.json"
            if args.resume and cached.exists():
                screen_results.append(json.loads(cached.read_text(encoding="utf-8")))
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
                    "priority": entry["priority"],
                    "start_mode": entry["start_mode"],
                    "budget_sec": args.screen_sec,
                    "seed": 202612070 + n,
                    "split_tag": "g5_screen_60s",
                    "out_dir": SCREEN_DIR.as_posix(),
                    "packo_12d_str": p_str,
                    "hill_12d_str": h_12d,
                    "target_exact_str": f"{tgt_frac.numerator}/{tgt_frac.denominator}",
                    "target_12d_str": f"{float(tgt_frac):.12f}",
                }
            )

        with ctx as pool:
            # 11 行の 30 分研磨を最優先で全件投入 → 続いて空いたコアに 60 秒スクリーニングを自動供給
            futs: dict[concurrent.futures.Future[dict[str, Any]], tuple[str, int]] = {}
            for pj in polish_jobs:
                futs[pool.submit(polish_single_row_worker, pj)] = ("polish", pj["n"])
            for sj in screen_jobs:
                futs[pool.submit(screen_single_row_worker, sj)] = ("screen", sj["n"])

            for fut in concurrent.futures.as_completed(futs):
                kind, n = futs[fut]
                rec = fut.result()
                if kind == "polish":
                    polish_results.append(rec)
                    print(
                        f"[POLISH DONE N={n:4d}] saved={rec['improved_gt_1e9_saved']} "
                        f"gain={rec['raw_gain_over_prev']:+.3e} "
                        f"vs_Hill={rec['diff_vs_hillenbrand_final']:+.6f} "
                        f"att={rec['attempts_total']} t={rec['elapsed_sec']:.1f}s",
                        flush=True,
                    )
                else:
                    screen_results.append(rec)
                    if rec["is_hit"]:
                        print(
                            f"[SCREEN HIT! N={n:4d}] {rec['priority']} "
                            f"vs_tgt={rec['margin_vs_target']:+.6f} "
                            f"vs_off50d={rec['gain_vs_official_50d']:+.6f} "
                            f"att={rec['attempts_total']}",
                            flush=True,
                        )
                    else:
                        print(
                            f"[screen miss N={n:4d}] {rec['priority']} "
                            f"vs_tgt={rec['margin_vs_target']:+.6f} att={rec['attempts_total']}",
                            flush=True,
                        )

        polish_results.sort(key=lambda r: r["n"])
        screen_results.sort(key=lambda r: r["n"])

        ok_chain, chain_len, chain_msg = verify_chain_integrity(G5_LEDGER_PATH)
        polish_payload = {
            "gate": "G5_POLISH_11ROWS_30MIN",
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "cpus_detected": total_cpus,
            "workers_used": workers,
            "budget_sec_per_row": args.polish_sec,
            "improved_gt_1e9_count": sum(
                1 for r in polish_results if r["improved_gt_1e9_saved"]
            ),
            "total_rows": len(polish_results),
            "g5_ledger_integrity": {"valid": ok_chain, "records": chain_len, "msg": chain_msg},
            "python_version": platform.python_version(),
            "rows": polish_results,
        }
        p_json = OUTPUT_DIR / "g5_polish_11rows_results.json"
        p_json.write_text(
            json.dumps(polish_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        p_csv = OUTPUT_DIR / "g5_polish_11rows_results.csv"
        if polish_results:
            with p_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(polish_results[0].keys()))
                w.writeheader()
                w.writerows(polish_results)

        hits_only = sorted(
            [r for r in screen_results if r["is_hit"]],
            key=lambda r: r["margin_vs_target"],
            reverse=True,
        )
        screen_payload = {
            "gate": "G5_SCREEN_60S_RESULTS",
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "workers_used": workers,
            "budget_sec_per_row": args.screen_sec,
            "screened_count": len(screen_results),
            "hit_count": len(hits_only),
            "hit_ns": [r["n"] for r in hits_only],
            "g5_ledger_integrity": {"valid": ok_chain, "records": chain_len, "msg": chain_msg},
            "rows": screen_results,
        }
        s_json = OUTPUT_DIR / "g5_screen_60s_results.json"
        s_json.write_text(
            json.dumps(screen_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        s_csv = OUTPUT_DIR / "g5_screen_60s_results.csv"
        if screen_results:
            with s_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(screen_results[0].keys()))
                w.writeheader()
                w.writerows(screen_results)

        print(
            f"\nG5 POLISH+SCREEN COMPLETE: polish_improved={polish_payload['improved_gt_1e9_count']}/11, "
            f"screen_hits={len(hits_only)}/{len(screen_results)}, "
            f"ledger_valid={ok_chain} ({chain_len} records)",
            flush=True,
        )
        return

    if args.mode == "extend":
        screen_data = json.loads(
            (OUTPUT_DIR / "g5_screen_60s_results.json").read_text(encoding="utf-8")
        )
        hit_rows = sorted(
            [r for r in screen_data["rows"] if r["is_hit"]],
            key=lambda r: r["margin_vs_target"],
            reverse=True,
        )[: args.extend_limit]
        ext_jobs: list[dict[str, Any]] = []
        ext_results: list[dict[str, Any]] = []
        for row in hit_rows:
            n = int(row["n"])
            cached = EXTEND_DIR / f"g5_extend_n{n}.json"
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
                    "start_mode": row["start_mode"],
                    "budget_sec": args.extend_sec,
                    "seed": 202612079 + n,
                    "split_tag": "g5_extend",
                    "out_dir": EXTEND_DIR.as_posix(),
                    "packo_12d_str": p_str,
                    "hill_12d_str": h_12d,
                    "target_exact_str": f"{tgt_frac.numerator}/{tgt_frac.denominator}",
                    "target_12d_str": f"{float(tgt_frac):.12f}",
                    "resume_a_prime_path": row["saved_a_prime_path"],
                }
            )
        with ctx as pool:
            futs = {pool.submit(screen_single_row_worker, j): j["n"] for j in ext_jobs}
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                ext_results.append(rec)
                print(
                    f"[EXTEND DONE N={rec['n']:4d}] hit={rec['is_hit']} "
                    f"vs_tgt={rec['margin_vs_target']:+.6f} "
                    f"vs_off50d={rec['gain_vs_official_50d']:+.6f} "
                    f"att={rec['attempts_total']} t={rec['elapsed_sec']:.1f}s",
                    flush=True,
                )
        ext_results.sort(key=lambda r: r["n"])
        ok_chain, chain_len, chain_msg = verify_chain_integrity(G5_LEDGER_PATH)
        ext_payload = {
            "gate": "G5_EXTEND_RESULTS",
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "workers_used": workers,
            "budget_sec_per_row": args.extend_sec,
            "extended_count": len(ext_results),
            "hit_count": sum(1 for r in ext_results if r["is_hit"]),
            "g5_ledger_integrity": {"valid": ok_chain, "records": chain_len, "msg": chain_msg},
            "rows": ext_results,
        }
        e_json = OUTPUT_DIR / "g5_extend_results.json"
        e_json.write_text(
            json.dumps(ext_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        e_csv = OUTPUT_DIR / "g5_extend_results.csv"
        if ext_results:
            with e_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(ext_results[0].keys()))
                w.writeheader()
                w.writerows(ext_results)
        print(
            f"\nG5 EXTEND COMPLETE: hits={ext_payload['hit_count']}/{len(ext_results)}, "
            f"ledger_valid={ok_chain} ({chain_len} records)",
            flush=True,
        )


if __name__ == "__main__":
    main()
