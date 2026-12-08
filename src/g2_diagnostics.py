"""G2 追加診断スクリプト: 親和 3 種内訳（HTML和/12桁ファイル厳密和/研磨後親和）と実候補境界ミューテーション確認。"""

from __future__ import annotations

import hashlib
import json
import tarfile
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

import polars as pl

from src.verifier_fractions import parse_packomania_txt, verify_circles_fractions
from src.verifier_mpmath import verify_circles_mpmath

RAW_DIR = Path("data/raw")
INTERIM_DIR = Path("data/interim/g2_candidates")
OUTPUT_DIR = Path("outputs")


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 ハッシュを返す。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    """N=501, 546, 603 の親和 3 種内訳および実候補 50 桁版の +1e-13 境界ミューテーションを検証する。"""
    audit_df = pl.read_csv(
        OUTPUT_DIR / "audit_csqv_table.csv",
        schema_overrides={"sum_radii_html_str": pl.String, "sum_radii_txt_str": pl.String},
    )
    html_sum = dict(
        zip(audit_df["n"].to_list(), audit_df["sum_radii_html_str"].to_list(), strict=True)
    )
    g2_summary = json.loads((OUTPUT_DIR / "g2_summary.json").read_text(encoding="utf-8"))

    rows_out: list[dict[str, Any]] = []
    with tarfile.open(RAW_DIR / "csqv_coords.tar.gz", "r:gz") as tf, localcontext() as ctx:
        ctx.prec = 80
        for row in g2_summary["rows"]:
            n = int(row["n"])
            parent_n = n - 1

            # 1) HTML 和（sumradii.txt 完全一致）
            s_html = Decimal(html_sum[parent_n])

            # 2) 12 桁公式座標ファイル内の親半径の厳密和
            fh = tf.extractfile(tf.getmember(f"csqv{parent_n}.txt"))
            if fh is None:
                raise RuntimeError(f"csqv{parent_n}.txt が読み込めません。")
            parent_12d = parse_packomania_txt(fh.read().decode("ascii"))
            s_12d_exact = sum((Decimal(c[2]) for c in parent_12d), Decimal(0))

            # 3) 50 桁研磨後の親 N-1 円の厳密和と挿入円半径
            cand_50d = parse_packomania_txt(
                (INTERIM_DIR / f"csqv{n}_arm0_50d.txt").read_text(encoding="ascii")
            )
            s_polished_parent = sum((Decimal(c[2]) for c in cand_50d[:parent_n]), Decimal(0))
            r_inserted = Decimal(cand_50d[parent_n][2])
            s_polished_total = s_polished_parent + r_inserted

            # 内訳: (研磨後総和 - HTML和) - r_inserted = (12桁厳密和 - HTML和) + (研磨後親和 - 12桁厳密和)
            diff_12d_minus_html = s_12d_exact - s_html
            diff_polish_minus_12d = s_polished_parent - s_12d_exact
            diff_polish_minus_html = s_polished_parent - s_html

            # 実候補 50 桁版の境界ミューテーション:
            # 挿入円（壁に密着、r ≈ 0.006 なので相対 1e-12 縮小は 6e-15 < 1e-13）を壁方向へ +1e-13 移動
            touched = row["touched_objects"]
            mutated = list(cand_50d)
            ix, iy, ir = cand_50d[parent_n]
            shift = Decimal("1e-13")
            if "wall_top" in touched:
                mut_dir = "wall_top(+y 1e-13)"
                mutated[parent_n] = (ix, f"{Decimal(iy) + shift:.50f}", ir)
            elif "wall_bottom" in touched:
                mut_dir = "wall_bottom(-y 1e-13)"
                mutated[parent_n] = (ix, f"{Decimal(iy) - shift:.50f}", ir)
            elif "wall_left" in touched:
                mut_dir = "wall_left(-x 1e-13)"
                mutated[parent_n] = (f"{Decimal(ix) - shift:.50f}", iy, ir)
            else:
                mut_dir = "wall_right(+x 1e-13)"
                mutated[parent_n] = (f"{Decimal(ix) + shift:.50f}", iy, ir)

            rep_mf = verify_circles_fractions(mutated, brute_force=False)
            rep_mm = verify_circles_mpmath(mutated, brute_force=False)

            rows_out.append(
                {
                    "n": n,
                    "parent_n": parent_n,
                    "html_sum_parent": f"{s_html:.12f}",
                    "file_12d_exact_sum_parent": f"{s_12d_exact:.12f}",
                    "polished_50d_sum_parent": f"{s_polished_parent:.20f}",
                    "inserted_r_50d": f"{r_inserted:.20f}",
                    "polished_50d_sum_total": f"{s_polished_total:.20f}",
                    "diff_file12d_minus_html": f"{diff_12d_minus_html:+.15e}",
                    "diff_polished_parent_minus_file12d": f"{diff_polish_minus_12d:+.15e}",
                    "diff_polished_parent_minus_html": f"{diff_polish_minus_html:+.15e}",
                    "mutation_direction": mut_dir,
                    "mutation_tier1_fractions": rep_mf.pass_tier1_shrink_1e12,
                    "mutation_tier1_mpmath": rep_mm.pass_tier1_shrink_1e12,
                    "mutation_wall_fail_count": rep_mf.wall_fail_count_tier1,
                }
            )

    out_path = OUTPUT_DIR / "g2_diagnostics.json"
    out_obj = {"rows": rows_out}
    out_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out_obj, ensure_ascii=False, indent=2))
    print("SHA-256 outputs/g2_diagnostics.json:", sha256_file(out_path))


if __name__ == "__main__":
    main()
