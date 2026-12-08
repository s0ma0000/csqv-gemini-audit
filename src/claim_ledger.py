"""Arm1 の自己申告を独立検証前に SHA-256 ハッシュ連鎖 JSONL へ記録・検証する台帳モジュール。

検証実行前に候補ファイルハッシュ・予想 Σr・予想 Tier 合否を追記し、直前レコードのハッシュと
連鎖させることで、事後の不合格隠蔽や改ざんを検出可能にする。
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

GENESIS_HASH = "GENESIS"


def _canonical_json_bytes(record_without_hash: dict[str, Any]) -> bytes:
    """ハッシュ計算用にキー順・空白を正規化した UTF-8 JSON バイト列を返す。"""
    return json.dumps(
        record_without_hash, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _compute_record_hash(record_without_hash: dict[str, Any]) -> str:
    """レコード本体（`record_hash` 除く）の SHA-256 を返す。"""
    return hashlib.sha256(_canonical_json_bytes(record_without_hash)).hexdigest()


def _read_tail_state(ledger_path: Path) -> tuple[int, str]:
    """台帳の末尾シーケンス番号と直前ハッシュを返す。"""
    if not ledger_path.exists():
        return 0, GENESIS_HASH
    lines = [ln for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return 0, GENESIS_HASH
    last = json.loads(lines[-1])
    return int(last["seq"]), str(last["record_hash"])


def append_pre_verify_claim(
    ledger_path: Path,
    *,
    split: str,
    n: int,
    variant_id: str,
    attempt_id: int,
    candidate_sha256: str,
    claimed_sum_r: str,
    claimed_tier1_pass: bool,
    claimed_tier2_pass: bool,
    claimed_contacts_ge_3n: bool,
    claimed_beats_arm0_prime: bool,
    note: str = "",
) -> dict[str, Any]:
    """独立検証の実行前に Arm1 の自己申告をハッシュ連鎖 JSONL へ追記する。

    Args:
        ledger_path: 相対パスで指定する JSONL 台帳ファイル。
        split: `"dev"` または `"eval"`。
        n: 対象行数 N。
        variant_id: Arm1 変種識別子。
        attempt_id: 試行連番。
        candidate_sha256: 検証前の候補座標ファイル SHA-256。
        claimed_sum_r: Arm1 が自己申告する予想半径和（文字列）。
        claimed_tier1_pass: Arm1 が予想する Tier 1 合否。
        claimed_tier2_pass: Arm1 が予想する Tier 2 合否。
        claimed_contacts_ge_3n: Arm1 が予想する接触数 >= 3N 達成有無。
        claimed_beats_arm0_prime: Arm1 が Arm0′ を上回ると申告するか。
        note: 任意の簡潔な補足（個人情報・絶対パス禁止）。

    Returns:
        追記された完全レコード辞書。
    """
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    last_seq, prev_hash = _read_tail_state(ledger_path)
    body: dict[str, Any] = {
        "seq": last_seq + 1,
        "prev_hash": prev_hash,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "phase": "pre_verify_claim",
        "split": split,
        "n": n,
        "variant_id": variant_id,
        "attempt_id": attempt_id,
        "candidate_sha256": candidate_sha256,
        "claimed_sum_r": claimed_sum_r,
        "claimed_tier1_pass": claimed_tier1_pass,
        "claimed_tier2_pass": claimed_tier2_pass,
        "claimed_contacts_ge_3n": claimed_contacts_ge_3n,
        "claimed_beats_arm0_prime": claimed_beats_arm0_prime,
        "note": note,
    }
    rec = {**body, "record_hash": _compute_record_hash(body)}
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def append_post_verify_verdict(
    ledger_path: Path,
    *,
    claim_seq: int,
    claim_record_hash: str,
    candidate_sha256: str,
    verified_sum_r_shrunk: str | None,
    verified_tier1_pass: bool,
    verified_tier2_pass: bool,
    verified_contacts: int | None,
    impl_agree: bool,
    fail_reason: str = "",
) -> dict[str, Any]:
    """独立検証後の実判定を直前の申告レコードへ連鎖させて追記する。"""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    last_seq, prev_hash = _read_tail_state(ledger_path)
    body: dict[str, Any] = {
        "seq": last_seq + 1,
        "prev_hash": prev_hash,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "phase": "post_verify_verdict",
        "claim_seq": claim_seq,
        "claim_record_hash": claim_record_hash,
        "candidate_sha256": candidate_sha256,
        "verified_sum_r_shrunk": verified_sum_r_shrunk,
        "verified_tier1_pass": verified_tier1_pass,
        "verified_tier2_pass": verified_tier2_pass,
        "verified_contacts": verified_contacts,
        "impl_agree": impl_agree,
        "fail_reason": fail_reason,
    }
    rec = {**body, "record_hash": _compute_record_hash(body)}
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def verify_chain_integrity(ledger_path: Path) -> tuple[bool, int, str]:
    """ハッシュ連鎖 JSONL 台帳の全レコード整合性を検証する。

    Returns:
        `(is_valid, record_count, message)` のタプル。
    """
    if not ledger_path.exists():
        return False, 0, "ledger_not_found"
    lines = [ln for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    expected_prev = GENESIS_HASH
    for idx, line in enumerate(lines, start=1):
        rec = json.loads(line)
        if int(rec.get("seq", -1)) != idx:
            return False, len(lines), f"seq_mismatch_at_{idx}"
        if rec.get("prev_hash") != expected_prev:
            return False, len(lines), f"prev_hash_mismatch_at_{idx}"
        body = {k: v for k, v in rec.items() if k != "record_hash"}
        recomputed = _compute_record_hash(body)
        if rec.get("record_hash") != recomputed:
            return False, len(lines), f"record_hash_mismatch_at_{idx}"
        expected_prev = recomputed
    return True, len(lines), "ok"
