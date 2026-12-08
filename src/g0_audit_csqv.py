"""G0 監査スクリプト: Packomania csqv 全行監査・座標有効桁数・厳密 1e-12 縮小合格率の算出。

本スクリプトは `data/raw/` の一次データを読み取り専用で参照し、以下を再現可能に出力する。
1. 全 5,112 行の HTML 表と `sumradii.txt` の突合および単調性違反 (11 / 127 / 182 件) の監査 CSV。
2. `csqv_coords.tar.gz` 内の全座標ファイルに対する有効桁数・小数桁数の実測。
3. 任意精度整数演算 (有理数 `fractions.Fraction` と数学的に厳密等価) による、
   「相対 1e-12 縮小の厳密検査」および無縮小・各種許容誤差での公式座標合格率の計測。
4. 入力・出力ファイルの SHA-256 ハッシュおよび相対パスのみの実行ログ記録。
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import tarfile
import time
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

# 相対パス定数（リポジトリルート基準・ホームディレクトリ非依存）
RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("outputs")
LOG_DIR = Path("logs")

SHRINK_NUM = 10**12 - 1
SHRINK_DEN = 10**12
CONTACT_TOL_PACKOMANIA = 3e-12


@dataclass(frozen=True)
class CoordCheckResult:
    """単一座標ファイルの厳密検査結果。

    Attributes:
        n: 円の個数 N。
        filename: アーカイブ内の相対ファイル名。
        row_count: 読み取った座標行数。
        row_count_matches_n: 座標行数が N と一致するか。
        min_dec_places: 座標・半径の最小小数桁数。
        max_dec_places: 座標・半径の最大小数桁数。
        min_sig_digits_r: 半径の最小有効数字桁数。
        max_sig_digits_r: 半径の最大有効数字桁数。
        min_radius_str: 最小半径の文字列表現。
        max_radius_str: 最大半径の文字列表現。
        sum_radii_exact_str: 座標ファイルから合算した正確な半径和。
        footer_sum_str: ファイル末尾コメント記載の半径和。
        footer_matches_sum: 合算値と末尾記載値が一致するか。
        pass_strict_shrink_1e12: 相対 1e-12 縮小の厳密検査（壁＋非重複）に合格したか。
        pass_wall_shrink_1e12: 相対 1e-12 縮小の壁制約に合格したか。
        pass_pair_shrink_1e12: 相対 1e-12 縮小の非重複制約に合格したか。
        pass_strict_zero_tol: 無縮小・許容誤差ゼロの厳密検査に合格したか。
        pass_tol_1e12: 絶対許容誤差 1e-12 以内で壁・非重複を満たすか。
        pass_tol_3e12: 絶対許容誤差 3e-12 以内で壁・非重複を満たすか。
        pass_tol_1e11: 絶対許容誤差 1e-11 以内で壁・非重複を満たすか。
        wall_fail_count_shrink: 相対 1e-12 縮小で壁制約違反した円の数。
        pair_fail_count_shrink: 相対 1e-12 縮小で重複違反したペア数。
        max_wall_violation_unshrunk: 無縮小時の最大壁超過量（0以下は余裕あり）。
        max_pair_violation_unshrunk: 無縮小時の最大ペア重複量（0以下は余裕あり）。
        max_wall_violation_shrink: 相対 1e-12 縮小時の最大壁超過量（0以下は余裕あり）。
        max_pair_violation_shrink: 相対 1e-12 縮小時の最大ペア重複量（0以下は余裕あり）。
        contacts_lt_3e12: 無縮小でギャップ < 3e-12 の接触総数（壁＋円間）。
    """

    n: int
    filename: str
    row_count: int
    row_count_matches_n: bool
    min_dec_places: int
    max_dec_places: int
    min_sig_digits_r: int
    max_sig_digits_r: int
    min_radius_str: str
    max_radius_str: str
    sum_radii_exact_str: str
    footer_sum_str: str
    footer_matches_sum: bool
    pass_strict_shrink_1e12: bool
    pass_wall_shrink_1e12: bool
    pass_pair_shrink_1e12: bool
    pass_strict_zero_tol: bool
    pass_tol_1e12: bool
    pass_tol_3e12: bool
    pass_tol_1e11: bool
    wall_fail_count_shrink: int
    pair_fail_count_shrink: int
    max_wall_violation_unshrunk: float
    max_pair_violation_unshrunk: float
    max_wall_violation_shrink: float
    max_pair_violation_shrink: float
    contacts_lt_3e12: int


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 ハッシュを16進文字列で返す。

    Args:
        path: ハッシュ計算対象のファイルパス。

    Returns:
        小文字64桁の SHA-256 ハッシュ文字列。
    """
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def parse_decimal_token_exact(token: str) -> tuple[int, int, int]:
    """十進数値文字列を誤差ゼロで (整数仮数, 小数桁数, 有効数字桁数) に分解する。

    標準の固定小数表記は文字列操作のみで厳密変換し、指数表記がある場合のみ
    `Decimal` にフォールバックする。

    Args:
        token: 符号付き十進数または指数表記の数値文字列。

    Returns:
        (scaled_int, dec_places, sig_digits) のタプル。元の値は `scaled_int / 10**dec_places`。
    """
    if "e" in token or "E" in token:
        dec = Decimal(token)
        tup = dec.as_tuple()
        exp = int(tup.exponent)
        digits = tup.digits
        if all(d == 0 for d in digits):
            sig_digits = 1
        else:
            first_nz = next(i for i, d in enumerate(digits) if d != 0)
            sig_digits = len(digits) - first_nz
        dec_places = -exp if exp < 0 else 0
        scaled_int = int(dec * (Decimal(10) ** dec_places))
        return scaled_int, dec_places, sig_digits

    s = token.strip()
    sign = -1 if s.startswith("-") else 1
    body = s[1:] if s[0] in "+-" else s
    if "." in body:
        int_part, frac_part = body.split(".", 1)
        dec_places = len(frac_part)
        raw_digits = int_part + frac_part
    else:
        dec_places = 0
        raw_digits = body
    stripped_lz = raw_digits.lstrip("0")
    sig_digits = len(stripped_lz) if stripped_lz else 1
    scaled_int = sign * int(raw_digits) if raw_digits else 0
    return scaled_int, dec_places, sig_digits


def parse_csqv_html(html_path: Path) -> pl.DataFrame:
    """Packomania `csqv.html` の Results 表を全行厳密パースする。

    Args:
        html_path: `data/raw/csqv.html` へのパス。

    Returns:
        N 昇順の Polars DataFrame（半径和は厳密比較用に文字列保持）。
    """
    text = html_path.read_text(encoding="latin-1")
    res_idx = text.find('<a name="Results"')
    upd_idx = text.find('<a name="Updates"')
    if res_idx == -1 or upd_idx == -1:
        raise ValueError("csqv.html から Results セクションを特定できませんでした。")

    results_html = text[res_idx:upd_idx]
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", results_html, re.DOTALL | re.IGNORECASE)

    records: list[dict[str, Any]] = []
    for row_html in rows:
        tds = re.findall(r"<td[^>]*>(.*?)(?=<td|</tr|$)", row_html, re.DOTALL | re.IGNORECASE)
        if not tds:
            continue
        clean = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", td)).strip() for td in tds]
        if not re.match(r"^\d+$", clean[0]):
            continue
        n = int(clean[0])
        is_proven_bold = bool(re.search(r"<(b|strong)\b", tds[1], re.IGNORECASE))
        records.append(
            {
                "n": n,
                "sum_radii_html_str": clean[1],
                "density_str": clean[2],
                "contacts_html": int(clean[3]) if clean[3].isdigit() else None,
                "boundary_count": int(clean[4]) if clean[4].isdigit() else None,
                "core_count": int(clean[5]) if clean[5].isdigit() else 0,
                "symmetry": clean[6],
                "reference_id": clean[7] if len(clean) > 7 else "",
                "is_proven_bold": is_proven_bold,
            }
        )

    return pl.DataFrame(records).sort("n")


def parse_sumradii_txt(txt_path: Path) -> pl.DataFrame:
    """公式 `sumradii.txt` を読み込む。

    Args:
        txt_path: `data/raw/sumradii.txt` へのパス。

    Returns:
        `n` と `sum_radii_txt_str` を持つ Polars DataFrame。
    """
    rows: list[dict[str, Any]] = []
    for line in txt_path.read_text(encoding="ascii").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if len(parts) != 2:
            raise ValueError(f"sumradii.txt に想定外の行形式があります: {line!r}")
        rows.append({"n": int(parts[0]), "sum_radii_txt_str": parts[1]})
    return pl.DataFrame(rows).sort("n")


def build_table_audit(html_df: pl.DataFrame, sum_df: pl.DataFrame) -> pl.DataFrame:
    """全行の単調性違反・接触数・理論上界比・HTML/TXT突合を計算する。

    Args:
        html_df: `parse_csqv_html` の出力 DataFrame。
        sum_df: `parse_sumradii_txt` の出力 DataFrame。

    Returns:
        監査指標を追加した全 5,112 行の Polars DataFrame。
    """
    # 結合前後で行数とキーの一意性を検証する
    if html_df.height != sum_df.height:
        raise ValueError(f"行数不一致: html={html_df.height}, sumradii.txt={sum_df.height}")
    merged = html_df.join(sum_df, on="n", how="inner")
    if merged.height != html_df.height:
        raise ValueError(f"N キー不一致: inner join 後行数={merged.height}")

    # Decimal による厳密比較（浮動小数点丸めを排除）
    n_list: list[int] = merged["n"].to_list()
    s_html_list: list[str] = merged["sum_radii_html_str"].to_list()
    s_txt_list: list[str] = merged["sum_radii_txt_str"].to_list()
    ref_list: list[str] = merged["reference_id"].to_list()
    contacts_list: list[int | None] = merged["contacts_html"].to_list()

    by_n_dec = {n: Decimal(s) for n, s in zip(n_list, s_html_list, strict=True)}
    by_n_ref = {n: r for n, r in zip(n_list, ref_list, strict=True)}

    audit_cols: list[dict[str, Any]] = []
    max_so_far = Decimal(-1)
    max_n_so_far = 0

    for n, s_html, s_txt, contacts in zip(n_list, s_html_list, s_txt_list, contacts_list, strict=True):
        s_dec = Decimal(s_html)
        html_matches_txt = s_html == s_txt

        # 連続比較 S(N) <= S(N-1)
        has_prev = (n - 1) in by_n_dec
        prev_dec = by_n_dec[n - 1] if has_prev else None
        prev_ref = by_n_ref[n - 1] if has_prev else ""
        diff_prev = (s_dec - prev_dec) if prev_dec is not None else None
        is_consec_viol = bool(prev_dec is not None and s_dec <= prev_dec)

        # 広義単調性比較 S(N) <= max_{k<N} S(k)
        is_global_viol = bool(max_n_so_far > 0 and s_dec <= max_so_far)
        best_prior_n = max_n_so_far if max_n_so_far > 0 else None
        best_prior_str = str(max_so_far) if max_n_so_far > 0 else ""
        diff_best_prior = (s_dec - max_so_far) if max_n_so_far > 0 else None
        if s_dec > max_so_far:
            max_so_far = s_dec
            max_n_so_far = n

        upper_bound = math.sqrt(n / math.pi)
        ratio_ub = float(s_dec) / upper_bound
        meets_3n = bool(contacts is not None and contacts >= 3 * n)

        audit_cols.append(
            {
                "n": n,
                "html_matches_sumradii_txt": html_matches_txt,
                "prev_n_exists": has_prev,
                "prev_reference_id": prev_ref,
                "diff_from_prev_str": str(diff_prev) if diff_prev is not None else "",
                "is_consec_violation": is_consec_viol,
                "best_prior_n": best_prior_n,
                "best_prior_sum_str": best_prior_str,
                "diff_from_best_prior_str": str(diff_best_prior) if diff_best_prior is not None else "",
                "is_global_violation": is_global_viol,
                "required_contacts_3n": 3 * n,
                "meets_3n_contacts": meets_3n,
                "upper_bound_sqrt_n_over_pi": upper_bound,
                "ratio_to_upper_bound": ratio_ub,
            }
        )

    audit_df = pl.DataFrame(audit_cols)
    return merged.join(audit_df, on="n", how="inner")


def verify_single_coord_text(filename: str, raw_text: str) -> CoordCheckResult:
    """単一座標ファイルの有効桁数と厳密 1e-12 縮小検査を実行する。

    数学的等価性:
        各座標・半径の十進文字列を最大小数桁数 d で整数スケーリング (scale = 10^d) し、
        任意精度 Python 整数で壁制約および非重複制約を判定する。
        空間グリッドによる近傍候補抽出では、必ず余裕 (+2*scale_unit 相当) を持たせるため
        違反ペアの見落としは理論上発生しない。

    Args:
        filename: tar アーカイブ内のファイル名 (例: `csqv26.txt`)。
        raw_text: ファイルの ASCII テキスト内容。

    Returns:
        有効桁数・厳密合否・最大違反量・接触数をまとめた `CoordCheckResult`。
    """
    m = re.search(r"csqv(\d+)\.txt$", filename)
    if not m:
        raise ValueError(f"想定外の座標ファイル名です: {filename}")
    n_expected = int(m.group(1))

    xs_str: list[str] = []
    ys_str: list[str] = []
    rs_str: list[str] = []
    footer_sum_str = ""

    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            if "sumradii" in stripped:
                m_sum = re.search(r"sumradii\s*=\s*([0-9.]+)", stripped)
                if m_sum:
                    footer_sum_str = m_sum.group(1)
            continue
        parts = stripped.split()
        if len(parts) != 4:
            raise ValueError(f"{filename}: 4列以外のデータ行を検出: {line!r}")
        xs_str.append(parts[1])
        ys_str.append(parts[2])
        rs_str.append(parts[3])

    row_count = len(rs_str)
    min_dec = 10**9
    max_dec = 0
    min_sig_r = 10**9
    max_sig_r = 0

    raw_x: list[tuple[int, int]] = []
    raw_y: list[tuple[int, int]] = []
    raw_r: list[tuple[int, int]] = []

    for xs, ys, rs in zip(xs_str, ys_str, rs_str, strict=True):
        vx, dx, _ = parse_decimal_token_exact(xs)
        vy, dy, _ = parse_decimal_token_exact(ys)
        vr, dr, sr = parse_decimal_token_exact(rs)
        local_min = min(dx, dy, dr)
        local_max = max(dx, dy, dr)
        min_dec = min(min_dec, local_min)
        max_dec = max(max_dec, local_max)
        min_sig_r = min(min_sig_r, sr)
        max_sig_r = max(max_sig_r, sr)
        raw_x.append((vx, dx))
        raw_y.append((vy, dy))
        raw_r.append((vr, dr))

    # 最大小数桁数 max_dec に基づく厳密整数スケーリング (10^max_dec)
    pow10 = [10**k for k in range(max_dec + 1)]
    scale = pow10[max_dec]
    scale_mult = 2 if scale % 2 != 0 else 1
    scale *= scale_mult
    half_box = scale // 2

    x_int = [v * pow10[max_dec - d] * scale_mult for v, d in raw_x]
    y_int = [v * pow10[max_dec - d] * scale_mult for v, d in raw_y]
    r_int = [v * pow10[max_dec - d] * scale_mult for v, d in raw_r]

    # 厳密な半径和と最小・最大半径（整数比較で誤差ゼロ）
    sum_r_dec = Decimal(sum(r_int)) / Decimal(scale)
    sum_r_fmt = f"{sum_r_dec:.{max_dec}f}"
    min_r_idx = min(range(row_count), key=lambda i: r_int[i])
    max_r_idx = max(range(row_count), key=lambda i: r_int[i])

    x_f = np.fromiter((float(s) for s in xs_str), dtype=np.float64, count=row_count)
    y_f = np.fromiter((float(s) for s in ys_str), dtype=np.float64, count=row_count)
    r_f = np.fromiter((float(s) for s in rs_str), dtype=np.float64, count=row_count)

    # 1. 壁制約の厳密検査（全円）
    # 相対 1e-12 縮小: |x_i| + r_i * (K1 / K) <= 1/2  <=>  (|x_i|*K + r_i*K1) <= half_box * K
    wall_fail_shrink = 0
    wall_fail_zero = 0
    max_wall_viol_unshrunk = -1.0
    max_wall_viol_shrink = -1.0
    wall_contacts = 0

    for i in range(row_count):
        xi = x_int[i]
        yi = y_int[i]
        ri = r_int[i]
        if ri <= 0:
            wall_fail_shrink += 1
            wall_fail_zero += 1

        # 4壁それぞれについてギャップと厳密違反を評価
        # 右壁: half_box - (xi + ri), 左壁: half_box - (-xi + ri), 上下も同様
        gaps_unshrunk_int = (
            half_box - (xi + ri),
            half_box - (-xi + ri),
            half_box - (yi + ri),
            half_box - (-yi + ri),
        )
        # 縮小版: half_box * K - (±xi * K + ri * K1)
        gaps_shrink_int = (
            half_box * SHRINK_DEN - (xi * SHRINK_DEN + ri * SHRINK_NUM),
            half_box * SHRINK_DEN - (-xi * SHRINK_DEN + ri * SHRINK_NUM),
            half_box * SHRINK_DEN - (yi * SHRINK_DEN + ri * SHRINK_NUM),
            half_box * SHRINK_DEN - (-yi * SHRINK_DEN + ri * SHRINK_NUM),
        )
        if min(gaps_shrink_int) < 0:
            wall_fail_shrink += 1
        if min(gaps_unshrunk_int) < 0:
            wall_fail_zero += 1

        for g_int in gaps_unshrunk_int:
            # 違反量 = -gap（正ならはみ出し）
            viol = -g_int / scale
            max_wall_viol_unshrunk = max(max_wall_viol_unshrunk, viol)
            # Packomania 接触判定: |gap| < 3e-12 かつ非重複側・微小超過も含む接触（gap < 3e-12）
            if (g_int / scale) < CONTACT_TOL_PACKOMANIA:
                wall_contacts += 1

        for gs_int in gaps_shrink_int:
            viol_s = -gs_int / (scale * SHRINK_DEN)
            max_wall_viol_shrink = max(max_wall_viol_shrink, viol_s)

    # 2. ペア非重複制約の厳密検査（x軸ソートによる厳密スイープ＆プルーン）
    # 円 i の右端 x_i + r_i + pad より右にある円 j (x_j - r_j >= x_i + r_i + pad) は
    # 接触 (<3e-12) でも重複でもあり得ない。pad=1e-9 は 3e-12 の 300 倍超の安全余裕。
    pad = 1e-9
    left_edge = x_f - r_f
    right_edge = x_f + r_f
    order = np.argsort(left_edge, kind="mergesort")

    ord_left = left_edge[order]
    ord_right = right_edge[order]
    ord_y = y_f[order]
    ord_r = r_f[order]

    # 各 i について right_edge[i] + pad を超える最初の位置を searchsorted で厳密特定
    # left_edge は昇順なので、j >= stop_idx では必ず x_j - r_j >= x_i + r_i + pad > x_i + r_i
    stop_indices = np.searchsorted(ord_left, ord_right + pad, side="right")

    pair_fail_shrink = 0
    pair_fail_zero = 0
    max_pair_viol_unshrunk = -1.0
    max_pair_viol_shrink = -1.0
    pair_contacts = 0

    den2 = SHRINK_DEN * SHRINK_DEN
    num2 = SHRINK_NUM * SHRINK_NUM

    for pos_i in range(row_count):
        stop_j = int(stop_indices[pos_i])
        if stop_j <= pos_i + 1:
            continue
        i = int(order[pos_i])
        yi_f = ord_y[pos_i]
        ri_f = ord_r[pos_i]

        # y軸バウンディングボックスによる安全な一次絞込み（pad=1e-9 余裕付き）
        cand_slice = slice(pos_i + 1, stop_j)
        dy_abs = np.abs(ord_y[cand_slice] - yi_f)
        r_sum_lim = ri_f + ord_r[cand_slice] + pad
        local_hits = np.flatnonzero(dy_abs <= r_sum_lim)
        if local_hits.size == 0:
            continue

        xi_i = x_int[i]
        yi_i = y_int[i]
        ri_i = r_int[i]

        for offset in local_hits:
            j = int(order[pos_i + 1 + int(offset)])
            dx_i = xi_i - x_int[j]
            dy_i = yi_i - y_int[j]
            rsum_i = ri_i + r_int[j]

            dist2_i = dx_i * dx_i + dy_i * dy_i
            rsum2_i = rsum_i * rsum_i

            # 無縮小・許容誤差ゼロの厳密判定
            if dist2_i < rsum2_i:
                pair_fail_zero += 1

            # 相対 1e-12 縮小の厳密判定: dist2 * K^2 >= rsum2 * K1^2
            if dist2_i * den2 < rsum2_i * num2:
                pair_fail_shrink += 1

            # 距離ギャップの算出（違反量と接触数カウント用）
            # 整数差から直接 math.hypot 相当を計算（dist2_i の平方根で丸めを最小化）
            dist_float = math.sqrt(dist2_i) / scale
            rsum_float = rsum_i / scale
            gap_unshrunk = dist_float - rsum_float
            viol_unshrunk = -gap_unshrunk
            max_pair_viol_unshrunk = max(max_pair_viol_unshrunk, viol_unshrunk)
            if gap_unshrunk < CONTACT_TOL_PACKOMANIA:
                pair_contacts += 1

            rsum_shrink_float = (rsum_i * SHRINK_NUM) / (scale * SHRINK_DEN)
            viol_shrink = rsum_shrink_float - dist_float
            max_pair_viol_shrink = max(max_pair_viol_shrink, viol_shrink)

    max_viol_unshrunk = max(max_wall_viol_unshrunk, max_pair_viol_unshrunk)
    pass_wall_shrink = wall_fail_shrink == 0
    pass_pair_shrink = pair_fail_shrink == 0

    return CoordCheckResult(
        n=n_expected,
        filename=filename,
        row_count=row_count,
        row_count_matches_n=(row_count == n_expected),
        min_dec_places=min_dec,
        max_dec_places=max_dec,
        min_sig_digits_r=min_sig_r,
        max_sig_digits_r=max_sig_r,
        min_radius_str=rs_str[min_r_idx],
        max_radius_str=rs_str[max_r_idx],
        sum_radii_exact_str=sum_r_fmt,
        footer_sum_str=footer_sum_str,
        footer_matches_sum=(bool(footer_sum_str) and Decimal(footer_sum_str) == sum_r_dec),
        pass_strict_shrink_1e12=(pass_wall_shrink and pass_pair_shrink),
        pass_wall_shrink_1e12=pass_wall_shrink,
        pass_pair_shrink_1e12=pass_pair_shrink,
        pass_strict_zero_tol=(wall_fail_zero == 0 and pair_fail_zero == 0),
        pass_tol_1e12=(max_viol_unshrunk <= 1e-12),
        pass_tol_3e12=(max_viol_unshrunk <= 3e-12),
        pass_tol_1e11=(max_viol_unshrunk <= 1e-11),
        wall_fail_count_shrink=wall_fail_shrink,
        pair_fail_count_shrink=pair_fail_shrink,
        max_wall_violation_unshrunk=max_wall_viol_unshrunk,
        max_pair_violation_unshrunk=max_pair_viol_unshrunk,
        max_wall_violation_shrink=max_wall_viol_shrink,
        max_pair_violation_shrink=max_pair_viol_shrink,
        contacts_lt_3e12=(wall_contacts + pair_contacts),
    )


def cross_check_with_fractions(raw_text: str) -> tuple[bool, bool]:
    """全ペア総当たりの `fractions.Fraction` 実装で単一ファイルをクロスチェックする。

    Args:
        raw_text: 座標ファイルのテキスト。

    Returns:
        (相対 1e-12 縮小合格, 無縮小ゼロ許容合格) のタプル。
    """
    pts: list[tuple[Fraction, Fraction, Fraction]] = []
    for line in raw_text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        _, xs, ys, rs = s.split()
        pts.append((Fraction(xs), Fraction(ys), Fraction(rs)))

    shrink = Fraction(SHRINK_NUM, SHRINK_DEN)
    half = Fraction(1, 2)
    ok_shrink = True
    ok_zero = True
    n = len(pts)

    for i in range(n):
        x, y, r = pts[i]
        rs = r * shrink
        if r <= 0:
            ok_shrink = False
            ok_zero = False
        if abs(x) + rs > half or abs(y) + rs > half:
            ok_shrink = False
        if abs(x) + r > half or abs(y) + r > half:
            ok_zero = False

    for i in range(n):
        xi, yi, ri = pts[i]
        ris = ri * shrink
        for j in range(i + 1, n):
            xj, yj, rj = pts[j]
            rjs = rj * shrink
            d2 = (xi - xj) ** 2 + (yi - yj) ** 2
            if d2 < (ris + rjs) ** 2:
                ok_shrink = False
            if d2 < (ri + rj) ** 2:
                ok_zero = False

    return ok_shrink, ok_zero


def run_g0_audit() -> None:
    """G0 の全工程を実行し、監査 CSV・要約 JSON・ハッシュ・実行ログを出力する。"""
    t0 = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    html_path = RAW_DIR / "csqv.html"
    sum_path = RAW_DIR / "sumradii.txt"
    tar_path = RAW_DIR / "csqv_coords.tar.gz"

    # 1. HTML と sumradii.txt の全 5,112 行監査
    html_df = parse_csqv_html(html_path)
    sum_df = parse_sumradii_txt(sum_path)
    audit_df = build_table_audit(html_df, sum_df)

    audit_csv_path = OUTPUT_DIR / "audit_csqv_table.csv"
    audit_df.write_csv(audit_csv_path)

    # 2. 全座標ファイルの有効桁数と厳密 1e-12 縮小合格率の計測
    coord_results: list[CoordCheckResult] = []
    cross_check_targets = {1, 2, 10, 26, 32, 50, 100, 101, 200, 500, 501, 545, 546}
    cross_check_mismatches: list[int] = []
    cross_checked_count = 0

    non_standard_members: list[str] = []
    with tarfile.open(tar_path, "r:gz") as tf:
        std_members: list[tuple[int, tarfile.TarInfo]] = []
        for member in tf.getmembers():
            if not member.isfile():
                continue
            m_name = re.search(r"csqv(\d+)\.txt$", member.name)
            if m_name is None:
                non_standard_members.append(member.name)
                continue
            std_members.append((int(m_name.group(1)), member))
        std_members.sort(key=lambda pair: pair[0])

        for _, member in std_members:
            fh = tf.extractfile(member)
            if fh is None:
                continue
            raw_text = fh.read().decode("ascii")
            res = verify_single_coord_text(member.name, raw_text)
            coord_results.append(res)

            # 一部の N について全ペア総当たり Fraction 実装と完全一致を確認する
            if res.n in cross_check_targets:
                ok_s, ok_z = cross_check_with_fractions(raw_text)
                cross_checked_count += 1
                if ok_s != res.pass_strict_shrink_1e12 or ok_z != res.pass_strict_zero_tol:
                    cross_check_mismatches.append(res.n)

    coord_df = pl.DataFrame([r.__dict__ for r in coord_results]).sort("n")
    coord_csv_path = OUTPUT_DIR / "g0_coord_audit.csv"
    coord_df.write_csv(coord_csv_path)

    # HTML との N 集合差分（5,113 vs 5,112 の原因特定）
    html_ns = set(audit_df["n"].to_list())
    coord_ns = set(coord_df["n"].to_list())
    only_in_tar = sorted(coord_ns - html_ns)
    only_in_html = sorted(html_ns - coord_ns)

    # 集計サマリの生成（他者座標や原表の丸写しを含まない集計結果のみ）
    total_files = coord_df.height
    n_le_831_df = audit_df.filter(pl.col("n") <= 831)
    consec_le_831 = n_le_831_df.filter(pl.col("is_consec_violation"))["n"].to_list()
    consec_all = audit_df.filter(pl.col("is_consec_violation"))["n"].to_list()
    global_all = audit_df.filter(pl.col("is_global_violation"))["n"].to_list()

    # 公式座標の有効桁数分布と各種検査合格率
    dec_dist = dict(Counter(zip(coord_df["min_dec_places"].to_list(), coord_df["max_dec_places"].to_list(), strict=True)))
    dec_dist_str = {f"{k[0]}..{k[1]}": v for k, v in sorted(dec_dist.items())}

    def rate_stats(df: pl.DataFrame) -> dict[str, Any]:
        tot = df.height
        if tot == 0:
            return {"total": 0}
        return {
            "total": tot,
            "pass_strict_shrink_1e12_count": int(df["pass_strict_shrink_1e12"].sum()),
            "pass_strict_shrink_1e12_rate": float(df["pass_strict_shrink_1e12"].mean()),
            "pass_wall_shrink_1e12_count": int(df["pass_wall_shrink_1e12"].sum()),
            "pass_pair_shrink_1e12_count": int(df["pass_pair_shrink_1e12"].sum()),
            "pass_strict_zero_tol_count": int(df["pass_strict_zero_tol"].sum()),
            "pass_strict_zero_tol_rate": float(df["pass_strict_zero_tol"].mean()),
            "pass_tol_1e12_count": int(df["pass_tol_1e12"].sum()),
            "pass_tol_1e12_rate": float(df["pass_tol_1e12"].mean()),
            "pass_tol_3e12_count": int(df["pass_tol_3e12"].sum()),
            "pass_tol_3e12_rate": float(df["pass_tol_3e12"].mean()),
            "pass_tol_1e11_count": int(df["pass_tol_1e11"].sum()),
            "pass_tol_1e11_rate": float(df["pass_tol_1e11"].mean()),
            "max_violation_unshrunk_median": float(
                df.select(pl.max_horizontal("max_wall_violation_unshrunk", "max_pair_violation_unshrunk"))
                .to_series()
                .median()
            ),
            "max_violation_unshrunk_p95": float(
                df.select(pl.max_horizontal("max_wall_violation_unshrunk", "max_pair_violation_unshrunk"))
                .to_series()
                .quantile(0.95)
            ),
            "max_violation_unshrunk_max": float(
                df.select(pl.max_horizontal("max_wall_violation_unshrunk", "max_pair_violation_unshrunk"))
                .to_series()
                .max()
            ),
        }

    # 対象11件およびその N-1 親配置の個別確認
    target_ns = sorted(set(consec_le_831) | {n - 1 for n in consec_le_831})
    target_coord_df = coord_df.filter(pl.col("n").is_in(target_ns))

    # 全入力・出力ファイルの SHA-256 ハッシュ（相対パスのみ）
    raw_files = [
        RAW_DIR / "csqv.html",
        RAW_DIR / "sumradii.txt",
        RAW_DIR / "csqv_coords.tar.gz",
        RAW_DIR / "hints.html",
        RAW_DIR / "packo_root.html",
        RAW_DIR / "pending-requests.html",
    ]
    hashes: dict[str, dict[str, Any]] = {}
    for p in raw_files + [audit_csv_path, coord_csv_path]:
        hashes[p.as_posix()] = {
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
        }

    elapsed_sec = time.perf_counter() - t0
    summary: dict[str, Any] = {
        "gate": "G0",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "elapsed_sec": round(elapsed_sec, 3),
        "table_audit": {
            "total_html_rows": audit_df.height,
            "total_sumradii_txt_rows": sum_df.height,
            "html_sumradii_exact_match_count": int(audit_df["html_matches_sumradii_txt"].sum()),
            "consec_violations_n_le_831_count": len(consec_le_831),
            "consec_violations_n_le_831_ns": consec_le_831,
            "consec_violations_all_count": len(consec_all),
            "global_violations_all_count": len(global_all),
            "contacts_lt_3n_ns": audit_df.filter(~pl.col("meets_3n_contacts"))["n"].to_list(),
            "proven_bold_count": int(audit_df["is_proven_bold"].sum()),
        },
        "coord_archive_audit": {
            "total_coord_files": total_files,
            "non_standard_members_excluded": sorted(non_standard_members),
            "only_in_tar_ns": only_in_tar,
            "only_in_html_ns": only_in_html,
            "row_count_matches_n_count": int(coord_df["row_count_matches_n"].sum()),
            "footer_matches_sum_count": int(coord_df["footer_matches_sum"].sum()),
            "decimal_places_distribution": dec_dist_str,
            "min_sig_digits_r_overall": int(coord_df["min_sig_digits_r"].min()),
            "max_sig_digits_r_overall": int(coord_df["max_sig_digits_r"].max()),
            "fraction_bruteforce_crosschecked_count": cross_checked_count,
            "fraction_bruteforce_mismatches": cross_check_mismatches,
            "pass_rates_all_files": rate_stats(coord_df),
            "pass_rates_n_le_100": rate_stats(coord_df.filter(pl.col("n") <= 100)),
            "pass_rates_n_101_to_831": rate_stats(
                coord_df.filter((pl.col("n") >= 101) & (pl.col("n") <= 831))
            ),
            "pass_rates_n_gt_831": rate_stats(coord_df.filter(pl.col("n") > 831)),
            "pass_rates_target_11_and_parents": rate_stats(target_coord_df),
        },
        "hashes": hashes,
    }

    summary_path = OUTPUT_DIR / "g0_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ハッシュ一覧にも summary JSON を追加して別保存
    hashes[summary_path.as_posix()] = {
        "sha256": sha256_file(summary_path),
        "bytes": summary_path.stat().st_size,
    }
    hashes_path = OUTPUT_DIR / "g0_hashes.json"
    hashes_path.write_text(json.dumps(hashes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 実行ログ（相対パスのみ・氏名やホームディレクトリを一切含めない）
    log_entry = {
        "timestamp_utc": summary["timestamp_utc"],
        "gate": "G0",
        "command": "uv run python src/g0_audit_csqv.py",
        "seed": None,
        "elapsed_sec": summary["elapsed_sec"],
        "python_version": platform.python_version(),
        "libraries": {
            "polars": pl.__version__,
            "numpy": np.__version__,
        },
        "inputs": [p.as_posix() for p in raw_files],
        "outputs": [
            audit_csv_path.as_posix(),
            coord_csv_path.as_posix(),
            summary_path.as_posix(),
            hashes_path.as_posix(),
        ],
        "crosscheck_mismatches": cross_check_mismatches,
    }
    log_path = LOG_DIR / "experiment_runs.jsonl"
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run_g0_audit()
