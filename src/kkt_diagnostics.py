"""KKT 一次最適性診断モジュール（dev 行専用、eval 行実行禁止）。

最大化する目的関数 f(z) = Σ r_i と不等式制約 g_k(z) <= 0（壁・円間非重複）に対し、
活性制約集合 A 上で ∇f = Σ_{k in A} λ_k ∇g_k（λ_k >= 0）の非負最小二乗問題（NNLS）
および制約なし線形方程式 A λ_unc = ∇f を解き、一次の改善方向の有無を診断する。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import tarfile
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mpmath
import numpy as np
import polars as pl
import scipy
from scipy import sparse
from scipy.optimize import lsq_linear, nnls
from scipy.sparse.linalg import lsqr, spsolve

from src.arm0_solver import (
    WALL_BOTTOM,
    WALL_LEFT,
    WALL_RIGHT,
    WALL_TOP,
    _extract_contacts_float,
    run_arm0_for_row,
)
from src.verifier_fractions import parse_packomania_txt

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("outputs")
LOG_DIR = Path("logs")

# 事前登録の dev / eval 固定分割（seed=20261205、変更禁止）
DEV_ROWS: tuple[int, ...] = (741, 743, 785, 823, 881, 960, 967, 1014)
EVAL_ROWS: frozenset[int] = frozenset(
    {636, 687, 749, 762, 842, 903, 942, 949, 953, 957, 962, 1027, 1091, 1157, 1411}
)

WALL_LABELS = {
    WALL_RIGHT: "WALL_RIGHT(+x)",
    WALL_LEFT: "WALL_LEFT(-x)",
    WALL_TOP: "WALL_TOP(+y)",
    WALL_BOTTOM: "WALL_BOTTOM(-y)",
}


def assert_dev_only(n: int) -> None:
    """dev フェーズのコードへ eval 行が渡された場合に即座に例外を投げる。"""
    assert n not in EVAL_ROWS, f"禁止事項違反: eval 集合の行 N={n} が dev コードに渡されました。"
    assert n in DEV_ROWS, f"想定外の行 N={n}: dev 8 行 {DEV_ROWS} のみ許可されています。"


@dataclass(frozen=True)
class ContactSpec:
    """活性制約 1 本の識別情報。"""

    kind: str  # "wall" or "pair"
    i: int
    j: int | str  # kind=="wall" の場合は壁ID文字列、kind=="pair" の場合は円インデックス
    label: str
    gap: float


@dataclass(frozen=True)
class KKTDiagnosis:
    """単一配置に対する KKT 診断結果。"""

    n: int
    n_vars: int
    n_active_contacts: int
    n_active_walls: int
    n_active_pairs: int
    contacts_match_tight_tol: bool
    n_active_tight_tol: int
    unconstrained_residual_l2: float
    unconstrained_residual_linf: float
    unconstrained_min_lambda: float
    unconstrained_max_lambda: float
    unconstrained_neg_count: int
    nnls_method: str
    nnls_residual_l2: float
    nnls_residual_linf: float
    nnls_min_lambda: float
    nnls_max_lambda: float
    nnls_zero_count: int
    nnls_dual_max_atd: float
    nnls_comp_slack: float
    ascent_dir_grad_dot_d: float
    inserted_circle_idx: int
    inserted_circle_neg_contacts: list[dict[str, Any]]
    most_negative_contacts: list[dict[str, Any]]
    top_ascent_circles: list[dict[str, Any]]
    elapsed_sec: float


def build_active_constraint_matrix(
    xs: np.ndarray,
    ys: np.ndarray,
    rs: np.ndarray,
    *,
    contact_tol: float = 3e-12,
) -> tuple[sparse.csc_matrix, np.ndarray, list[ContactSpec]]:
    """活性制約ヤコビアン転置 A (3N x m) と目的勾配 ∇f (3N,) を構築する。

    目的関数 f(z) = Σ r_i の最大化、制約 g_k(z) <= 0 の規約に従うため、
    KKT 停留条件は A λ = ∇f, λ >= 0（A の第 k 列が ∇g_k）となる。
    """
    n = len(rs)
    n_vars = 3 * n
    wall_c, pair_c = _extract_contacts_float(xs, ys, rs, tol=contact_tol)

    specs: list[ContactSpec] = []
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    col = 0
    for i, w in wall_c:
        xi, yi, ri = float(xs[i]), float(ys[i]), float(rs[i])
        if w == WALL_RIGHT:
            gap = 0.5 - (xi + ri)
            rows.extend((3 * i, 3 * i + 2))
            cols.extend((col, col))
            vals.extend((1.0, 1.0))
        elif w == WALL_LEFT:
            gap = 0.5 - (-xi + ri)
            rows.extend((3 * i, 3 * i + 2))
            cols.extend((col, col))
            vals.extend((-1.0, 1.0))
        elif w == WALL_TOP:
            gap = 0.5 - (yi + ri)
            rows.extend((3 * i + 1, 3 * i + 2))
            cols.extend((col, col))
            vals.extend((1.0, 1.0))
        else:
            gap = 0.5 - (-yi + ri)
            rows.extend((3 * i + 1, 3 * i + 2))
            cols.extend((col, col))
            vals.extend((-1.0, 1.0))
        specs.append(ContactSpec("wall", i, w, f"c{i}-{WALL_LABELS[w]}", gap))
        col += 1

    for i, j in pair_c:
        dx = float(xs[i] - xs[j])
        dy = float(ys[i] - ys[j])
        d = math.hypot(dx, dy)
        ux, uy = dx / d, dy / d
        gap = d - float(rs[i] + rs[j])
        # g_ij = (r_i + r_j) - ||c_i - c_j|| <= 0
        # ∂g/∂c_i = -u, ∂g/∂r_i = +1, ∂g/∂c_j = +u, ∂g/∂r_j = +1
        rows.extend((3 * i, 3 * i + 1, 3 * i + 2, 3 * j, 3 * j + 1, 3 * j + 2))
        cols.extend((col, col, col, col, col, col))
        vals.extend((-ux, -uy, 1.0, ux, uy, 1.0))
        specs.append(ContactSpec("pair", i, j, f"c{i}-c{j}", gap))
        col += 1

    m = col
    a_mat = sparse.csc_matrix((vals, (rows, cols)), shape=(n_vars, m), dtype=np.float64)
    grad_f = np.zeros(n_vars, dtype=np.float64)
    grad_f[2::3] = 1.0
    return a_mat, grad_f, specs


def diagnose_kkt_packing(
    circles_str: list[tuple[str, str, str]],
    *,
    n: int,
    contact_tol: float = 3e-12,
    tight_tol: float = 1e-13,
    neg_tol: float = 1e-10,
) -> KKTDiagnosis:
    """与えられた配置に対して制約なし線形解と非負最小二乗（NNLS）の KKT 診断を実行する。"""
    t0 = time.perf_counter()
    xs = np.array([float(c[0]) for c in circles_str], dtype=np.float64)
    ys = np.array([float(c[1]) for c in circles_str], dtype=np.float64)
    rs = np.array([float(c[2]) for c in circles_str], dtype=np.float64)
    n_circles = len(rs)
    n_vars = 3 * n_circles

    a_mat, grad_f, specs = build_active_constraint_matrix(xs, ys, rs, contact_tol=contact_tol)
    w_tight, p_tight = _extract_contacts_float(xs, ys, rs, tol=tight_tol)
    n_tight = len(w_tight) + len(p_tight)

    m = a_mat.shape[1]
    n_walls = sum(1 for s in specs if s.kind == "wall")
    n_pairs = m - n_walls

    # 1) 制約なし線形解 A λ_unc = ∇f
    if m == n_vars:
        lam_unc = spsolve(a_mat, grad_f)
        if not np.all(np.isfinite(lam_unc)):
            lam_unc = lsqr(a_mat, grad_f, atol=1e-15, btol=1e-15)[0]
    else:
        lam_unc = lsqr(a_mat, grad_f, atol=1e-15, btol=1e-15)[0]
    res_unc = a_mat @ lam_unc - grad_f
    res_unc_l2 = float(np.linalg.norm(res_unc))
    res_unc_linf = float(np.max(np.abs(res_unc)))
    min_lam_unc = float(np.min(lam_unc)) if m > 0 else 0.0
    max_lam_unc = float(np.max(lam_unc)) if m > 0 else 0.0
    neg_indices = np.where(lam_unc < -neg_tol)[0]

    # 2) 非負最小二乗 min_{λ >= 0} ||A λ - ∇f||_2
    # 正方・全ランクで制約なし解が既に非負かつ残差ゼロなら厳密大域解として即確定、それ以外は真の NNLS を解く
    if m == n_vars and res_unc_l2 < 1e-11 and min_lam_unc >= -1e-12:
        lam_nnls = np.maximum(lam_unc, 0.0)
        nnls_method = "exact_lu_nonneg"
    else:
        # まず高精度疎 TRF を試し、双対残差や規模に応じて厳密密 NNLS で検証・上書きする
        res_trf = lsq_linear(
            a_mat,
            grad_f,
            bounds=(0.0, np.inf),
            method="trf",
            lsmr_tol=1e-14,
            tol=1e-13,
            max_iter=500,
        )
        lam_nnls = res_trf.x
        nnls_method = f"lsq_linear_trf(status={res_trf.status})"
        d_chk = grad_f - a_mat @ lam_nnls
        atd_chk = a_mat.T @ d_chk
        # 厳密活性集合 NNLS の双対条件 max(A^T d) <= 1e-9 を満たさなければ密 NNLS にフォールバック
        if float(np.max(atd_chk)) > 1e-9 or abs(float(lam_nnls @ atd_chk)) > 1e-8:
            lam_dense, _ = nnls(a_mat.toarray(), grad_f)
            lam_nnls = lam_dense
            nnls_method = "scipy_dense_nnls"

    d_vec = grad_f - a_mat @ lam_nnls  # 一次の実行可能上昇方向候補 d = ∇f - A λ_nnls
    res_nnls_l2 = float(np.linalg.norm(d_vec))
    res_nnls_linf = float(np.max(np.abs(d_vec)))
    at_d = a_mat.T @ d_vec
    dual_max_atd = float(np.max(at_d)) if m > 0 else 0.0
    comp_slack = float(abs(lam_nnls @ at_d)) if m > 0 else 0.0
    ascent_dot = float(grad_f @ d_vec)

    # 負の制約なし乗数を持つ接触の上位一覧
    inserted_idx = n_circles - 1
    sorted_neg = sorted(neg_indices.tolist(), key=lambda idx: float(lam_unc[idx]))
    most_neg_list: list[dict[str, Any]] = []
    ins_neg_list: list[dict[str, Any]] = []
    for k in sorted_neg[:20]:
        sp = specs[k]
        dist_to_ins = math.hypot(xs[sp.i] - xs[inserted_idx], ys[sp.i] - ys[inserted_idx])
        if sp.kind == "pair":
            dist_j = math.hypot(xs[sp.j] - xs[inserted_idx], ys[sp.j] - ys[inserted_idx])
            dist_to_ins = min(dist_to_ins, dist_j)
        entry = {
            "contact_idx": int(k),
            "label": sp.label,
            "kind": sp.kind,
            "i": int(sp.i),
            "j": int(sp.j) if sp.kind == "pair" else str(sp.j),
            "lambda_unc": float(lam_unc[k]),
            "lambda_nnls": float(lam_nnls[k]),
            "at_d_slack": float(at_d[k]),
            "dist_to_inserted": round(dist_to_ins, 6),
        }
        most_neg_list.append(entry)
    for k in sorted_neg:
        sp = specs[k]
        if sp.i == inserted_idx or (sp.kind == "pair" and sp.j == inserted_idx):
            ins_neg_list.append(
                {
                    "contact_idx": int(k),
                    "label": sp.label,
                    "lambda_unc": float(lam_unc[k]),
                    "lambda_nnls": float(lam_nnls[k]),
                    "at_d_slack": float(at_d[k]),
                }
            )

    # 上昇方向 d のノルムが大きい円トップ 15
    circle_d_norms = np.array(
        [math.sqrt(d_vec[3 * i] ** 2 + d_vec[3 * i + 1] ** 2 + d_vec[3 * i + 2] ** 2) for i in range(n_circles)]
    )
    top_c_idx = np.argsort(-circle_d_norms)[:15]
    top_ascent_circles = [
        {
            "circle_idx": int(idx),
            "d_norm": float(circle_d_norms[idx]),
            "dx": float(d_vec[3 * idx]),
            "dy": float(d_vec[3 * idx + 1]),
            "dr": float(d_vec[3 * idx + 2]),
            "r": float(rs[idx]),
            "dist_to_inserted": round(
                math.hypot(xs[idx] - xs[inserted_idx], ys[idx] - ys[inserted_idx]), 6
            ),
        }
        for idx in top_c_idx
        if float(circle_d_norms[idx]) > 1e-12
    ]

    return KKTDiagnosis(
        n=n,
        n_vars=n_vars,
        n_active_contacts=m,
        n_active_walls=n_walls,
        n_active_pairs=n_pairs,
        contacts_match_tight_tol=(m == n_tight),
        n_active_tight_tol=n_tight,
        unconstrained_residual_l2=res_unc_l2,
        unconstrained_residual_linf=res_unc_linf,
        unconstrained_min_lambda=min_lam_unc,
        unconstrained_max_lambda=max_lam_unc,
        unconstrained_neg_count=len(neg_indices),
        nnls_method=nnls_method,
        nnls_residual_l2=res_nnls_l2,
        nnls_residual_linf=res_nnls_linf,
        nnls_min_lambda=float(np.min(lam_nnls)) if m > 0 else 0.0,
        nnls_max_lambda=float(np.max(lam_nnls)) if m > 0 else 0.0,
        nnls_zero_count=int(np.sum(lam_nnls <= 1e-12)),
        nnls_dual_max_atd=dual_max_atd,
        nnls_comp_slack=comp_slack,
        ascent_dir_grad_dot_d=ascent_dot,
        inserted_circle_idx=inserted_idx,
        inserted_circle_neg_contacts=ins_neg_list,
        most_negative_contacts=most_neg_list,
        top_ascent_circles=top_ascent_circles,
        elapsed_sec=round(time.perf_counter() - t0, 4),
    )


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 ハッシュを返す。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_dev_kkt_rows(rows: list[int], out_json: Path, gate_name: str) -> list[KKTDiagnosis]:
    """指定した dev 行群に対して静的 Arm0 挿入後配置（50 桁研磨済み）の KKT 診断を実行する。"""
    for n in rows:
        assert_dev_only(n)

    audit_df = pl.read_csv(
        OUTPUT_DIR / "audit_csqv_table.csv",
        schema_overrides={"sum_radii_html_str": pl.String, "sum_radii_txt_str": pl.String},
    )
    sum_by_n = dict(
        zip(audit_df["n"].to_list(), audit_df["sum_radii_html_str"].to_list(), strict=True)
    )

    results: list[KKTDiagnosis] = []
    t_all = time.perf_counter()
    with tarfile.open(RAW_DIR / "csqv_coords.tar.gz", "r:gz") as tf:
        for n in rows:
            assert_dev_only(n)
            parent_n = n - 1
            fh = tf.extractfile(tf.getmember(f"csqv{parent_n}.txt"))
            if fh is None:
                raise RuntimeError(f"csqv{parent_n}.txt が読み込めません。")
            parent_circles = parse_packomania_txt(fh.read().decode("ascii"))
            arm0_res = run_arm0_for_row(
                n=n,
                parent_circles_str=parent_circles,
                record_sum_n_str=sum_by_n[n],
                parent_sum_str=sum_by_n[parent_n],
                time_budget_sec=120.0,
            )
            if not arm0_res.achieved_tier1_and_3n or arm0_res.high_prec_circles_50d is None:
                raise RuntimeError(f"N={n}: 静的 Arm0 が Tier 1 + 3N に到達しませんでした。")
            diag = diagnose_kkt_packing(arm0_res.high_prec_circles_50d, n=n)
            results.append(diag)

    payload = {
        "gate": gate_name,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "rows": rows,
        "elapsed_total_sec": round(time.perf_counter() - t_all, 4),
        "diagnoses": [asdict(d) for d in results],
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    log_entry = {
        "timestamp_utc": payload["timestamp_utc"],
        "gate": gate_name,
        "command": f"uv run python -m src.kkt_diagnostics --rows {','.join(str(r) for r in rows)}",
        "rows": rows,
        "elapsed_sec": payload["elapsed_total_sec"],
        "python_version": platform.python_version(),
        "libraries": {
            "polars": pl.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "mpmath": mpmath.__version__,
        },
        "inputs": ["data/raw/csqv_coords.tar.gz", "outputs/audit_csqv_table.csv"],
        "outputs": [out_json.as_posix()],
        "output_sha256": sha256_file(out_json),
    }
    with (LOG_DIR / "experiment_runs.jsonl").open("a", encoding="utf-8") as lf:
        lf.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    return results


def main() -> None:
    """CLI エントリポイント。"""
    parser = argparse.ArgumentParser(description="dev 行の挿入後配置に対する KKT 一次最適性診断")
    parser.add_argument(
        "--rows",
        type=str,
        default="1014",
        help="診断対象の dev 行（カンマ区切り、例: 1014 または all）",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="outputs/step0_kkt_dev1014.json",
        help="出力 JSON パス（相対パス）",
    )
    parser.add_argument(
        "--gate",
        type=str,
        default="STEP0_KKT_DIAG_DEV1014",
        help="ログ用ゲート名",
    )
    args = parser.parse_args()

    rows = list(DEV_ROWS) if args.rows.strip().lower() == "all" else [int(x) for x in args.rows.split(",")]
    for n in rows:
        assert_dev_only(n)

    results = run_dev_kkt_rows(rows, Path(args.out), args.gate)
    for d in results:
        print(
            f"N={d.n} | vars={d.n_vars} | active={d.n_active_contacts} "
            f"(wall={d.n_active_walls}, pair={d.n_active_pairs}, tight_match={d.contacts_match_tight_tol}) | "
            f"unc_res={d.unconstrained_residual_l2:.3e} min_lam_unc={d.unconstrained_min_lambda:.6e} "
            f"neg_cnt={d.unconstrained_neg_count} | "
            f"nnls({d.nnls_method}) res_l2={d.nnls_residual_l2:.6e} res_linf={d.nnls_residual_linf:.6e} "
            f"min_lam_nnls={d.nnls_min_lambda:.6e} zero_cnt={d.nnls_zero_count} "
            f"dual_max={d.nnls_dual_max_atd:.3e} comp={d.nnls_comp_slack:.3e} | "
            f"elapsed={d.elapsed_sec:.2f}s"
        )


if __name__ == "__main__":
    main()
