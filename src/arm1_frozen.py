"""Step 5: dev 8 行探索で選定した最良 1 変種 (`v6_mech_slp_rescue`) の凍結エントリポイント。

本モジュールは `v6_mech_slp_rescue` を凍結変種として固定し、
`eval` 15 行（最終責任者の承認後・1 回限り実行予定）および検証テストから一貫して呼び出せる
インターフェースを提供する。デフォルトでは `dev_only_guard=True` を維持し、
`eval` 実行の明示許可があるまで `eval` 行への誤実行を遮断する。
"""

from __future__ import annotations

from pathlib import Path

from src.arm1_variants import Arm1Result, run_arm1_variant_for_row

FROZEN_ARM1_VARIANT_ID = "v6_mech_slp_rescue"


def run_frozen_arm1_for_row(
    n: int,
    parent_circles_str: list[tuple[str, str, str]],
    record_sum_n_str: str,
    parent_sum_str: str,
    *,
    seed: int,
    time_budget_sec: float = 60.0,
    ledger_path: Path = Path("logs/arm1_claims_chain.jsonl"),
    split_name: str = "dev",
    arm0_prime_ref_sum_shrunk: str | None = None,
    dev_only_guard: bool = True,
) -> Arm1Result:
    """凍結版 Arm1 (`v6_mech_slp_rescue`) を指定行 N に対して実行する。"""
    return run_arm1_variant_for_row(
        variant_id=FROZEN_ARM1_VARIANT_ID,
        n=n,
        parent_circles_str=parent_circles_str,
        record_sum_n_str=record_sum_n_str,
        parent_sum_str=parent_sum_str,
        seed=seed,
        time_budget_sec=time_budget_sec,
        ledger_path=ledger_path,
        split_name=split_name,
        arm0_prime_ref_sum_shrunk=arm0_prime_ref_sum_shrunk,
        dev_only_guard=dev_only_guard,
    )
