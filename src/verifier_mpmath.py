"""任意精度浮動小数 (`mpmath`, 80 桁) による独立検証器（実装 B）。

本モジュールは `mpmath` に基づく完全独立実装であり、`src/verifier_fractions.py` の
コードやデータ型 (`fractions`, `decimal`) を共有しない。
`mp.dps = 80` で `mp.hypot` による距離計算を行い、Tier 1・無縮小ゼロ許容・Tier 2 の
全項目を独立に判定する。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from mpmath import mp

# 固定精度（80 桁: 1e-12 比較に対して 68 桁以上の余裕）
MPMATH_DPS = 80


@dataclass(frozen=True)
class MpmathVerificationReport:
    """`mpmath` 独立実装による単一配置の検証結果。

    Attributes:
        implementation: 実装名 (`"mpmath_dps80"`)。
        n: 円の個数 N。
        all_radii_positive: すべての円半径が厳密に正か。
        pass_tier1_shrink_1e12: Tier 1（相対 1e-12 縮小後の壁・非重複）に合格したか。
        pass_tier1_wall: Tier 1 の壁制約に合格したか。
        pass_tier1_pair: Tier 1 のペア非重複制約に合格したか。
        pass_unshrunk_zero_tol: 無縮小・許容誤差ゼロに合格したか。
        pass_tier2_empirical: Tier 2（無縮小壁超過 <= 0、ペア重複 <= 3e-12、接触 >= 3N）に合格したか。
        pass_tier2_geometry: Tier 2 の幾何制約を満たすか。
        contacts_lt_3e12: 無縮小ギャップ < 3e-12 の接触総数。
        wall_contacts_lt_3e12: 壁との接触数。
        pair_contacts_lt_3e12: 円同士の接触数。
        meets_3n_contacts: 接触総数が 3N 以上か。
        wall_fail_count_tier1: Tier 1 で壁違反した円の数。
        pair_fail_count_tier1: Tier 1 で重複違反したペア数。
        max_wall_violation_unshrunk: 無縮小の最大壁超過量。
        max_pair_violation_unshrunk: 無縮小の最大ペア重複量。
        max_wall_violation_shrunk: 相対 1e-12 縮小後の最大壁超過量。
        max_pair_violation_shrunk: 相対 1e-12 縮小後の最大ペア重複量。
        sum_radii_unshrunk_40d: 無縮小半径和（小数 40 桁文字列）。
        sum_radii_shrunk_40d: 相対 1e-12 縮小後半径和（小数 40 桁文字列）。
    """

    implementation: str
    n: int
    all_radii_positive: bool
    pass_tier1_shrink_1e12: bool
    pass_tier1_wall: bool
    pass_tier1_pair: bool
    pass_unshrunk_zero_tol: bool
    pass_tier2_empirical: bool
    pass_tier2_geometry: bool
    contacts_lt_3e12: int
    wall_contacts_lt_3e12: int
    pair_contacts_lt_3e12: int
    meets_3n_contacts: bool
    wall_fail_count_tier1: int
    pair_fail_count_tier1: int
    max_wall_violation_unshrunk: float
    max_pair_violation_unshrunk: float
    max_wall_violation_shrunk: float
    max_pair_violation_shrunk: float
    sum_radii_unshrunk_40d: str
    sum_radii_shrunk_40d: str


def _parse_coords_independent(raw_text: str) -> list[tuple[str, str, str]]:
    """座標テキストから `(x, y, r)` 文字列列を独立に抽出する。"""
    out: list[tuple[str, str, str]] = []
    for line in raw_text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        cols = s.split()
        if len(cols) == 4:
            out.append((cols[1], cols[2], cols[3]))
        elif len(cols) == 3:
            out.append((cols[0], cols[1], cols[2]))
        else:
            raise ValueError(f"想定外の列数 ({len(cols)}): {line!r}")
    return out


def verify_circles_mpmath(
    circles_str: list[tuple[str, str, str]],
    *,
    brute_force: bool = False,
) -> MpmathVerificationReport:
    """`mpmath` (`mp.dps = 80`) による独立検証を実行する。

    Args:
        circles_str: `(x_str, y_str, r_str)` の十進文字列タプル列。
        brute_force: True の場合は全 N(N-1)/2 ペアを枝刈りせず総当たり検査する。

    Returns:
        `MpmathVerificationReport`。

    Raises:
        ValueError: 空入力、または NaN/Inf を含む不正な入力の場合。
    """
    n = len(circles_str)
    if n == 0:
        raise ValueError("円が 0 個の入力は検証できません。")

    with mp.workdps(MPMATH_DPS):
        half_box = mp.mpf("0.5")
        shrink_factor = mp.mpf("1") - mp.mpf("1e-12")
        pair_tol = mp.mpf("3e-12")
        contact_tol = mp.mpf("3e-12")
        sweep_pad = mp.mpf("1e-8")
        zero = mp.mpf("0")

        xs: list[mp.mpf] = []
        ys: list[mp.mpf] = []
        rs: list[mp.mpf] = []
        rs_shrunk: list[mp.mpf] = []

        for idx, (x_s, y_s, r_s) in enumerate(circles_str):
            x_m = mp.mpf(x_s)
            y_m = mp.mpf(y_s)
            r_m = mp.mpf(r_s)
            if not (mp.isfinite(x_m) and mp.isfinite(y_m) and mp.isfinite(r_m)):
                raise ValueError(f"円 {idx + 1} に非有限値が含まれています。")
            xs.append(x_m)
            ys.append(y_m)
            rs.append(r_m)
            rs_shrunk.append(r_m * shrink_factor)

        all_positive = all(r > zero for r in rs)

        # 1. 壁制約チェック
        wall_fail_tier1 = 0
        wall_fail_unshrunk = 0
        wall_contacts = 0
        max_wall_viol_un = mp.mpf("-10")
        max_wall_viol_sh = mp.mpf("-10")

        for i in range(n):
            xi, yi, ri, rsi = xs[i], ys[i], rs[i], rs_shrunk[i]
            # 各壁のギャップ = 0.5 - (±coord + r)（負ならはみ出し）
            gaps_un = (
                half_box - (xi + ri),
                half_box - (-xi + ri),
                half_box - (yi + ri),
                half_box - (-yi + ri),
            )
            gaps_sh = (
                half_box - (xi + rsi),
                half_box - (-xi + rsi),
                half_box - (yi + rsi),
                half_box - (-yi + rsi),
            )
            if any(g < zero for g in gaps_sh):
                wall_fail_tier1 += 1
            if any(g < zero for g in gaps_un):
                wall_fail_unshrunk += 1

            for g in gaps_un:
                viol = -g
                max_wall_viol_un = max(max_wall_viol_un, viol)
                if g < contact_tol:
                    wall_contacts += 1

            for gs in gaps_sh:
                viol_s = -gs
                max_wall_viol_sh = max(max_wall_viol_sh, viol_s)

        # 2. ペア非重複・接触チェック（mp.hypot による独立距離計算）
        pair_fail_tier1 = 0
        pair_fail_unshrunk = 0
        pair_fail_tier2 = 0
        pair_contacts = 0
        max_pair_viol_un = mp.mpf("-10")
        max_pair_viol_sh = mp.mpf("-10")

        def _check_pair(i: int, j: int) -> None:
            nonlocal pair_fail_tier1, pair_fail_unshrunk, pair_fail_tier2, pair_contacts
            nonlocal max_pair_viol_un, max_pair_viol_sh

            dist = mp.hypot(xs[i] - xs[j], ys[i] - ys[j])
            r_sum = rs[i] + rs[j]
            rs_sum = rs_shrunk[i] + rs_shrunk[j]

            gap_un = dist - r_sum
            gap_sh = dist - rs_sum

            if gap_sh < zero:
                pair_fail_tier1 += 1
            if gap_un < zero:
                pair_fail_unshrunk += 1
            if -gap_un > pair_tol:
                pair_fail_tier2 += 1
            if gap_un < contact_tol:
                pair_contacts += 1

            viol_un = -gap_un
            max_pair_viol_un = max(max_pair_viol_un, viol_un)
            viol_sh = -gap_sh
            max_pair_viol_sh = max(max_pair_viol_sh, viol_sh)

        if brute_force:
            for i in range(n):
                for j in range(i + 1, n):
                    _check_pair(i, j)
        else:
            # y 軸ではなく x 軸スイープで近傍候補を安全抽出（1e-8 余裕付き）
            order = sorted(range(n), key=lambda idx: xs[idx] - rs[idx])
            left_edges = [xs[idx] - rs[idx] for idx in order]
            for pos_i in range(n):
                i = order[pos_i]
                x_lim = xs[i] + rs[i] + sweep_pad
                yi = ys[i]
                ri = rs[i]
                for pos_j in range(pos_i + 1, n):
                    if left_edges[pos_j] > x_lim:
                        break
                    j = order[pos_j]
                    if abs(ys[j] - yi) > ri + rs[j] + sweep_pad:
                        continue
                    _check_pair(i, j)

        sum_un = mp.fsum(rs)
        sum_sh = mp.fsum(rs_shrunk)

        pass_tier1_wall = all_positive and (wall_fail_tier1 == 0)
        pass_tier1_pair = all_positive and (pair_fail_tier1 == 0)
        pass_tier1 = pass_tier1_wall and pass_tier1_pair
        pass_unshrunk = all_positive and (wall_fail_unshrunk == 0) and (pair_fail_unshrunk == 0)

        total_contacts = wall_contacts + pair_contacts
        meets_3n = total_contacts >= 3 * n
        pass_tier2_geom = all_positive and (wall_fail_unshrunk == 0) and (pair_fail_tier2 == 0)
        pass_tier2 = pass_tier2_geom and (meets_3n if n >= 3 else True)

        return MpmathVerificationReport(
            implementation="mpmath_dps80",
            n=n,
            all_radii_positive=all_positive,
            pass_tier1_shrink_1e12=pass_tier1,
            pass_tier1_wall=pass_tier1_wall,
            pass_tier1_pair=pass_tier1_pair,
            pass_unshrunk_zero_tol=pass_unshrunk,
            pass_tier2_empirical=pass_tier2,
            pass_tier2_geometry=pass_tier2_geom,
            contacts_lt_3e12=total_contacts,
            wall_contacts_lt_3e12=wall_contacts,
            pair_contacts_lt_3e12=pair_contacts,
            meets_3n_contacts=meets_3n,
            wall_fail_count_tier1=wall_fail_tier1,
            pair_fail_count_tier1=pair_fail_tier1,
            max_wall_violation_unshrunk=float(max_wall_viol_un),
            max_pair_violation_unshrunk=float(max_pair_viol_un),
            max_wall_violation_shrunk=float(max_wall_viol_sh),
            max_pair_violation_shrunk=float(max_pair_viol_sh),
            sum_radii_unshrunk_40d=mp.nstr(sum_un, 45),
            sum_radii_shrunk_40d=mp.nstr(sum_sh, 45),
        )


def verify_file_mpmath(path: Path, *, brute_force: bool = False) -> MpmathVerificationReport:
    """座標ファイルを読み込み `mpmath` 独立検証を実行する。

    Args:
        path: 座標ファイルへのパス。
        brute_force: 全ペア総当たりモードを有効にするか。

    Returns:
        `MpmathVerificationReport`。
    """
    circles = _parse_coords_independent(path.read_text(encoding="ascii"))
    return verify_circles_mpmath(circles, brute_force=brute_force)
