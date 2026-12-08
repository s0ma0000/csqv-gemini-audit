"""完全有理数 (`fractions.Fraction`) による独立検証器（実装 A）。

本モジュールは標準ライブラリ (`fractions`, `decimal`) のみに依存し、
`mpmath` や `numpy`/`scipy` を一切使用しない独立実装である。
Tier 1（相対 1e-12 縮小・厳密非重複）、無縮小ゼロ許容、および
Tier 2（公式データに基づく経験的許容 3e-12＋接触数 3N 以上）のすべてを
平方根近似なしの厳密有理数不等式で判定する。
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

# 固定定数（事前登録 docs/preregistration.md に準拠）
SHRINK_FACTOR = Fraction(10**12 - 1, 10**12)
HALF_BOX = Fraction(1, 2)
EMPIRICAL_PAIR_TOL = Fraction(3, 10**12)
CONTACT_TOL = Fraction(3, 10**12)
SWEEP_PAD = Fraction(1, 10**8)  # 3e-12 の 3,000 倍超の安全余裕（数学的に見落としゼロ）


@dataclass(frozen=True)
class VerificationReport:
    """単一配置に対する独立検証結果。

    Attributes:
        implementation: 実装名 (`"fractions"` など)。
        n: 円の個数 N。
        all_radii_positive: すべての円半径が厳密に正か。
        pass_tier1_shrink_1e12: Tier 1（相対 1e-12 縮小後の壁・非重複が誤差ゼロ）に合格したか。
        pass_tier1_wall: Tier 1 の壁制約に合格したか。
        pass_tier1_pair: Tier 1 のペア非重複制約に合格したか。
        pass_unshrunk_zero_tol: 無縮小・許容誤差ゼロの壁・非重複に合格したか。
        pass_tier2_empirical: Tier 2（無縮小壁超過 <= 0、ペア重複 <= 3e-12、接触 >= 3N）に合格したか。
        pass_tier2_geometry: Tier 2 の幾何制約（壁超過 <= 0 かつペア重複 <= 3e-12）を満たすか。
        contacts_lt_3e12: 無縮小ギャップ < 3e-12 の接触総数（壁＋円間）。
        wall_contacts_lt_3e12: 壁との接触数（ギャップ < 3e-12）。
        pair_contacts_lt_3e12: 円同士の接触数（ギャップ < 3e-12）。
        meets_3n_contacts: 接触総数が 3N 以上か（N <= 2 では参考値扱い）。
        wall_fail_count_tier1: Tier 1 で壁違反した円の数。
        pair_fail_count_tier1: Tier 1 で重複違反したペア数。
        max_wall_violation_unshrunk: 無縮小の最大壁超過量（正は超過、負または 0 は収容内）。
        max_pair_violation_unshrunk: 無縮小の最大ペア重複量（正は重複、負または 0 は非重複）。
        max_wall_violation_shrunk: 相対 1e-12 縮小後の最大壁超過量。
        max_pair_violation_shrunk: 相対 1e-12 縮小後の最大ペア重複量。
        sum_radii_unshrunk_40d: 無縮小半径和（小数 40 桁の文字列表現）。
        sum_radii_shrunk_40d: 相対 1e-12 縮小後半径和（小数 40 桁の文字列表現）。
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


def _fraction_to_decimal_str(val: Fraction, places: int = 40) -> str:
    """有理数を高精度十進文字列（指定小数桁数）へ変換する。"""
    with localcontext() as ctx:
        ctx.prec = max(60, places + 20)
        dec = Decimal(val.numerator) / Decimal(val.denominator)
        return f"{dec:.{places}f}"


def _fraction_sqrt_decimal(val: Fraction) -> Decimal:
    """非負有理数の平方根を高精度 Decimal (50 桁) で返す。"""
    with localcontext() as ctx:
        ctx.prec = 50
        if val <= 0:
            return Decimal(0)
        return (Decimal(val.numerator) / Decimal(val.denominator)).sqrt()


def _fraction_to_decimal(val: Fraction) -> Decimal:
    """有理数を高精度 Decimal (50 桁) で返す。"""
    with localcontext() as ctx:
        ctx.prec = 50
        return Decimal(val.numerator) / Decimal(val.denominator)


def parse_packomania_txt(raw_text: str) -> list[tuple[str, str, str]]:
    """Packomania 座標テキスト (`csqv{N}.txt`) から `(x, y, r)` 文字列列を抽出する。

    Args:
        raw_text: 座標ファイルのテキスト。

    Returns:
        `(x_str, y_str, r_str)` のリスト。
    """
    circles: list[tuple[str, str, str]] = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if len(parts) == 4:
            # 1列目がインデックスの Packomania 形式
            circles.append((parts[1], parts[2], parts[3]))
        elif len(parts) == 3:
            # x y r の 3 列形式（.pck 座標部）
            circles.append((parts[0], parts[1], parts[2]))
        else:
            raise ValueError(f"想定外の列数 ({len(parts)}) の行を検出しました: {line!r}")
    return circles


def verify_circles_fractions(
    circles_str: list[tuple[str, str, str]],
    *,
    brute_force: bool = False,
) -> VerificationReport:
    """`fractions.Fraction` による厳密検証を実行する。

    Args:
        circles_str: `(x_str, y_str, r_str)` の十進文字列タプル列。
        brute_force: True の場合は枝刈りせず全 N(N-1)/2 ペアを総当たり検査する。

    Returns:
        厳密判定と診断量を格納した `VerificationReport`。

    Raises:
        ValueError: 空入力、または非有限値（NaN/Inf）を含む不正な数値文字列の場合。
    """
    n = len(circles_str)
    if n == 0:
        raise ValueError("円が 0 個の入力は検証できません。")

    xs: list[Fraction] = []
    ys: list[Fraction] = []
    rs: list[Fraction] = []
    rs_shrunk: list[Fraction] = []

    for idx, (x_s, y_s, r_s) in enumerate(circles_str):
        # NaN / Inf 等の非有限値を明示的に拒否する
        for token in (x_s, y_s, r_s):
            low = token.strip().lower()
            if low in {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}:
                raise ValueError(f"円 {idx + 1} に非有限値が含まれています: {token!r}")
        x_f = Fraction(x_s)
        y_f = Fraction(y_s)
        r_f = Fraction(r_s)
        xs.append(x_f)
        ys.append(y_f)
        rs.append(r_f)
        rs_shrunk.append(r_f * SHRINK_FACTOR)

    all_positive = all(r > 0 for r in rs)

    # 1. 壁制約の厳密判定（全 4 壁）
    wall_fail_tier1 = 0
    wall_fail_unshrunk = 0
    wall_contacts = 0
    max_wall_viol_unshrunk = Fraction(-10)
    max_wall_viol_shrunk = Fraction(-10)

    for i in range(n):
        x_i, y_i, r_i, rs_i = xs[i], ys[i], rs[i], rs_shrunk[i]
        # 各壁への超過量 = (±coord + r) - 1/2（正ならはみ出し、負なら余裕）
        unshrunk_viols = (
            x_i + r_i - HALF_BOX,
            -x_i + r_i - HALF_BOX,
            y_i + r_i - HALF_BOX,
            -y_i + r_i - HALF_BOX,
        )
        shrunk_viols = (
            x_i + rs_i - HALF_BOX,
            -x_i + rs_i - HALF_BOX,
            y_i + rs_i - HALF_BOX,
            -y_i + rs_i - HALF_BOX,
        )
        if any(v > 0 for v in shrunk_viols):
            wall_fail_tier1 += 1
        if any(v > 0 for v in unshrunk_viols):
            wall_fail_unshrunk += 1

        for v in unshrunk_viols:
            max_wall_viol_unshrunk = max(max_wall_viol_unshrunk, v)
            # ギャップ = -v < 3e-12 <=> v > -3e-12
            if v > -CONTACT_TOL:
                wall_contacts += 1

        for vs in shrunk_viols:
            max_wall_viol_shrunk = max(max_wall_viol_shrunk, vs)

    # 2. ペア非重複・接触判定
    # 枝刈り時は左端 (x_i - r_i) 昇順に並べ、x_j - r_j > x_i + r_i + SWEEP_PAD 以降を打ち切る。
    # SWEEP_PAD = 1e-8 >> 3e-12 のため、重複・Tier2超過・接触ペアの見落としは数学的にゼロ。
    pair_fail_tier1 = 0
    pair_fail_unshrunk = 0
    pair_fail_tier2 = 0
    pair_contacts = 0
    max_pair_viol_unshrunk_dec = Decimal(-10)
    max_pair_viol_shrunk_dec = Decimal(-10)

    def _eval_pair(i: int, j: int) -> None:
        nonlocal pair_fail_tier1, pair_fail_unshrunk, pair_fail_tier2, pair_contacts
        nonlocal max_pair_viol_unshrunk_dec, max_pair_viol_shrunk_dec

        dx = xs[i] - xs[j]
        dy = ys[i] - ys[j]
        d2 = dx * dx + dy * dy
        r_sum = rs[i] + rs[j]
        rs_sum = rs_shrunk[i] + rs_shrunk[j]

        # すべて平方根なしの厳密有理数不等式で合否判定する
        if d2 < rs_sum * rs_sum:
            pair_fail_tier1 += 1
        if d2 < r_sum * r_sum:
            pair_fail_unshrunk += 1
        if r_sum > EMPIRICAL_PAIR_TOL:
            min_allowed = r_sum - EMPIRICAL_PAIR_TOL
            if d2 < min_allowed * min_allowed:
                pair_fail_tier2 += 1
        contact_lim = r_sum + CONTACT_TOL
        if d2 < contact_lim * contact_lim:
            pair_contacts += 1

        # 診断用の最大違反量のみ 50 桁 Decimal 平方根で算出（近傍ペアまたは総当たり時）
        if brute_force or d2 < (r_sum + SWEEP_PAD) * (r_sum + SWEEP_PAD):
            dist_dec = _fraction_sqrt_decimal(d2)
            v_un = _fraction_to_decimal(r_sum) - dist_dec
            max_pair_viol_unshrunk_dec = max(max_pair_viol_unshrunk_dec, v_un)
            v_sh = _fraction_to_decimal(rs_sum) - dist_dec
            max_pair_viol_shrunk_dec = max(max_pair_viol_shrunk_dec, v_sh)

    if brute_force:
        for i in range(n):
            for j in range(i + 1, n):
                _eval_pair(i, j)
    else:
        # 厳密有理数による x 軸スイープ＆プルーン
        order = sorted(range(n), key=lambda idx: xs[idx] - rs[idx])
        left_edges = [xs[idx] - rs[idx] for idx in order]
        for pos_i in range(n):
            i = order[pos_i]
            x_limit = xs[i] + rs[i] + SWEEP_PAD
            y_i = ys[i]
            r_i = rs[i]
            for pos_j in range(pos_i + 1, n):
                if left_edges[pos_j] > x_limit:
                    break
                j = order[pos_j]
                if abs(ys[j] - y_i) > r_i + rs[j] + SWEEP_PAD:
                    continue
                _eval_pair(i, j)

    # ペアが 1 組も近傍にない場合（N=1 等）でも安全値を設定
    sum_un = sum(rs, Fraction(0))
    sum_sh = sum(rs_shrunk, Fraction(0))

    pass_tier1_wall = all_positive and (wall_fail_tier1 == 0)
    pass_tier1_pair = all_positive and (pair_fail_tier1 == 0)
    pass_tier1 = pass_tier1_wall and pass_tier1_pair
    pass_unshrunk = all_positive and (wall_fail_unshrunk == 0) and (pair_fail_unshrunk == 0)

    total_contacts = wall_contacts + pair_contacts
    meets_3n = total_contacts >= 3 * n
    # Tier 2 幾何条件: r > 0、無縮小壁超過 <= 0、無縮小ペア重複 <= 3e-12
    pass_tier2_geom = all_positive and (wall_fail_unshrunk == 0) and (pair_fail_tier2 == 0)
    # 接触条件は N >= 3 で >= 3N を課す（N=1 は 4>=3、N=2 は幾何学的に最大 5 接触）
    pass_tier2 = pass_tier2_geom and (meets_3n if n >= 3 else True)

    return VerificationReport(
        implementation="fractions",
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
        max_wall_violation_unshrunk=float(max_wall_viol_unshrunk),
        max_pair_violation_unshrunk=float(max_pair_viol_unshrunk_dec),
        max_wall_violation_shrunk=float(max_wall_viol_shrunk),
        max_pair_violation_shrunk=float(max_pair_viol_shrunk_dec),
        sum_radii_unshrunk_40d=_fraction_to_decimal_str(sum_un, 40),
        sum_radii_shrunk_40d=_fraction_to_decimal_str(sum_sh, 40),
    )


def verify_file_fractions(path: Path, *, brute_force: bool = False) -> VerificationReport:
    """座標ファイルを読み込み `fractions.Fraction` 検証を実行する。

    Args:
        path: 座標ファイルへのパス。
        brute_force: 全ペア総当たりモードを有効にするか。

    Returns:
        `VerificationReport`。
    """
    circles = parse_packomania_txt(path.read_text(encoding="ascii"))
    return verify_circles_fractions(circles, brute_force=brute_force)
