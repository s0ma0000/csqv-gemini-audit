"""dev N=881（および比較用の親 N=880）の接触行列に対する特異値・条件数診断（eval 非接触）。"""

from __future__ import annotations

import hashlib
import json
import platform
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path

import mpmath
import numpy as np
import polars as pl
import scipy
from scipy.linalg import svdvals

from src.arm0_solver import run_arm0_for_row
from src.kkt_diagnostics import assert_dev_only, build_active_constraint_matrix
from src.verifier_fractions import parse_packomania_txt

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("outputs")
LOG_DIR = Path("logs")


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 ハッシュを返す。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def analyze_matrix_svd(circles: list[tuple[str, str, str]]) -> dict[str, float | int]:
    """活性制約行列 A の全特異値を厳密密 SVD で計算し、条件数・最小特異値等を返す。"""
    xs = np.array([float(c[0]) for c in circles], dtype=np.float64)
    ys = np.array([float(c[1]) for c in circles], dtype=np.float64)
    rs = np.array([float(c[2]) for c in circles], dtype=np.float64)
    a_mat, _, _ = build_active_constraint_matrix(xs, ys, rs, contact_tol=3e-12)
    svals = svdvals(a_mat.toarray())
    s_max = float(svals[0])
    s_min = float(svals[-1])
    cond_2 = s_max / s_min if s_min > 0.0 else float("inf")
    return {
        "n_vars": int(a_mat.shape[0]),
        "n_active_contacts": int(a_mat.shape[1]),
        "sigma_max": s_max,
        "sigma_min": s_min,
        "sigma_second_min": float(svals[-2]) if len(svals) >= 2 else s_min,
        "cond_2": cond_2,
        "smallest_5_singular_values": [float(v) for v in svals[-5:][::-1]],
    }


def main() -> None:
    """N=881 挿入後 50 桁配置および親 N=880 配置の接触行列特異値・条件数を算出する。"""
    n = 881
    assert_dev_only(n)
    t0 = time.perf_counter()

    audit_df = pl.read_csv(
        OUTPUT_DIR / "audit_csqv_table.csv",
        schema_overrides={"sum_radii_html_str": pl.String, "sum_radii_txt_str": pl.String},
    )
    sum_by_n = dict(
        zip(audit_df["n"].to_list(), audit_df["sum_radii_html_str"].to_list(), strict=True)
    )

    with tarfile.open(RAW_DIR / "csqv_coords.tar.gz", "r:gz") as tf:
        fh = tf.extractfile(tf.getmember("csqv880.txt"))
        if fh is None:
            raise RuntimeError("csqv880.txt が読み込めません。")
        parent_880 = parse_packomania_txt(fh.read().decode("ascii"))

    arm0_res = run_arm0_for_row(
        n=n,
        parent_circles_str=parent_880,
        record_sum_n_str=sum_by_n[n],
        parent_sum_str=sum_by_n[n - 1],
        time_budget_sec=120.0,
    )
    if not arm0_res.achieved_tier1_and_3n or arm0_res.high_prec_circles_50d is None:
        raise RuntimeError("N=881 の静的 Arm0 配置取得に失敗しました。")

    svd_881 = analyze_matrix_svd(arm0_res.high_prec_circles_50d)
    svd_880 = analyze_matrix_svd(parent_880)

    payload = {
        "gate": "DIAG_N881_CONTACT_MATRIX_SVD",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "n881_inserted_50d": svd_881,
        "n880_parent_12d_reference": svd_880,
    }
    out_path = OUTPUT_DIR / "diag_n881_svd.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    log_entry = {
        "timestamp_utc": payload["timestamp_utc"],
        "gate": payload["gate"],
        "command": "uv run python -m src.diag_n881_svd",
        "dev_row_n": n,
        "elapsed_sec": payload["elapsed_sec"],
        "n881_cond_2": svd_881["cond_2"],
        "n881_sigma_min": svd_881["sigma_min"],
        "n880_cond_2": svd_880["cond_2"],
        "n880_sigma_min": svd_880["sigma_min"],
        "python_version": platform.python_version(),
        "libraries": {
            "polars": pl.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "mpmath": mpmath.__version__,
        },
        "inputs": ["data/raw/csqv_coords.tar.gz", "outputs/audit_csqv_table.csv"],
        "outputs": [out_path.as_posix()],
        "output_sha256": sha256_file(out_path),
    }
    with (LOG_DIR / "experiment_runs.jsonl").open("a", encoding="utf-8") as lf:
        lf.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
