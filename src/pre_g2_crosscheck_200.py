"""G2 前必須チェック: 固定シード層化抽出 200 行に対する fractions 版と G0 判定の 200/200 一致検証。"""

from __future__ import annotations

import hashlib
import json
import platform
import random
import sys
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from src.verifier_fractions import parse_packomania_txt, verify_circles_fractions

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("outputs")
LOG_DIR = Path("logs")
SEED = 20261205

# 全 5,112 行を網羅する 5 層（合計 200 行）
STRATA: list[tuple[str, int, int, int]] = [
    ("1..100", 1, 100, 25),
    ("101..500", 101, 500, 35),
    ("501..1000", 501, 1000, 45),
    ("1001..2500", 1001, 2500, 45),
    ("2501..10000", 2501, 10000, 50),
]


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 ハッシュを返す。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    """公式 200 行を層化抽出し、fractions 版の Tier 1/Tier 2 判定が G0 と 200/200 一致するか検証する。"""
    t0 = time.perf_counter()
    g0_df = pl.read_csv(OUTPUT_DIR / "g0_coord_audit.csv").sort("n")
    rng = random.Random(SEED)

    sampled_ns: list[int] = []
    stratum_map: dict[int, str] = {}
    stratum_counts: dict[str, dict[str, int]] = {}

    for label, lo, hi, k in STRATA:
        pool = g0_df.filter((pl.col("n") >= lo) & (pl.col("n") <= hi))["n"].to_list()
        chosen = sorted(rng.sample(pool, k))
        sampled_ns.extend(chosen)
        for n in chosen:
            stratum_map[n] = label
        stratum_counts[label] = {"pool_size": len(pool), "sampled": len(chosen)}

    sampled_ns.sort()
    if len(sampled_ns) != 200:
        raise RuntimeError(f"抽出行数が 200 ではありません: {len(sampled_ns)}")

    g0_by_n = {row["n"]: row for row in g0_df.filter(pl.col("n").is_in(sampled_ns)).to_dicts()}

    tier1_matches = 0
    tier2_matches = 0
    contacts_matches = 0
    tier1_mismatches: list[dict[str, Any]] = []
    tier2_mismatches: list[dict[str, Any]] = []
    contacts_mismatches: list[dict[str, Any]] = []
    tier1_pass_count = 0
    tier2_pass_count = 0

    with tarfile.open(RAW_DIR / "csqv_coords.tar.gz", "r:gz") as tf:
        for n in sampled_ns:
            fh = tf.extractfile(tf.getmember(f"csqv{n}.txt"))
            if fh is None:
                raise RuntimeError(f"csqv{n}.txt を読み込めませんでした。")
            circles = parse_packomania_txt(fh.read().decode("ascii"))
            rep = verify_circles_fractions(circles, brute_force=False)
            g0_row = g0_by_n[n]

            # G0 側の Tier 1・Tier 2 判定
            g0_t1 = bool(g0_row["pass_strict_shrink_1e12"])
            g0_t2_geom = bool(g0_row["pass_tol_3e12"]) and (
                float(g0_row["max_wall_violation_unshrunk"]) <= 0.0
            )
            g0_contacts = int(g0_row["contacts_lt_3e12"])
            g0_t2 = g0_t2_geom and (g0_contacts >= 3 * n if n >= 3 else True)

            if rep.pass_tier1_shrink_1e12:
                tier1_pass_count += 1
            if rep.pass_tier2_empirical:
                tier2_pass_count += 1

            if rep.pass_tier1_shrink_1e12 == g0_t1:
                tier1_matches += 1
            else:
                tier1_mismatches.append(
                    {"n": n, "fractions": rep.pass_tier1_shrink_1e12, "g0": g0_t1}
                )

            if rep.pass_tier2_empirical == g0_t2:
                tier2_matches += 1
            else:
                tier2_mismatches.append(
                    {"n": n, "fractions": rep.pass_tier2_empirical, "g0": g0_t2}
                )

            if rep.contacts_lt_3e12 == g0_contacts:
                contacts_matches += 1
            else:
                contacts_mismatches.append(
                    {"n": n, "fractions": rep.contacts_lt_3e12, "g0": g0_contacts}
                )

    elapsed = time.perf_counter() - t0
    all_matched = (
        tier1_matches == 200 and tier2_matches == 200 and contacts_matches == 200
    )

    result = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "gate": "PRE_G2_CROSSCHECK_200",
        "seed": SEED,
        "elapsed_sec": round(elapsed, 3),
        "sample_size": 200,
        "strata": stratum_counts,
        "sampled_ns_min": sampled_ns[0],
        "sampled_ns_max": sampled_ns[-1],
        "fractions_tier1_pass_count": tier1_pass_count,
        "fractions_tier2_pass_count": tier2_pass_count,
        "tier1_match_count": tier1_matches,
        "tier2_match_count": tier2_matches,
        "contacts_match_count": contacts_matches,
        "all_200_matched": all_matched,
        "tier1_mismatches": tier1_mismatches,
        "tier2_mismatches": tier2_mismatches,
        "contacts_mismatches": contacts_mismatches,
    }

    out_path = OUTPUT_DIR / "pre_g2_crosscheck_200.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    log_entry = {
        "timestamp_utc": result["timestamp_utc"],
        "gate": "PRE_G2_CROSSCHECK_200",
        "command": "uv run python -m src.pre_g2_crosscheck_200",
        "seed": SEED,
        "elapsed_sec": result["elapsed_sec"],
        "python_version": platform.python_version(),
        "libraries": {"polars": pl.__version__},
        "inputs": ["data/raw/csqv_coords.tar.gz", "outputs/g0_coord_audit.csv"],
        "outputs": [out_path.as_posix()],
        "output_sha256": sha256_file(out_path),
        "tier1_match_count": tier1_matches,
        "tier2_match_count": tier2_matches,
        "contacts_match_count": contacts_matches,
        "all_200_matched": all_matched,
    }
    with (LOG_DIR / "experiment_runs.jsonl").open("a", encoding="utf-8") as lf:
        lf.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not all_matched:
        sys.exit(1)


if __name__ == "__main__":
    main()
