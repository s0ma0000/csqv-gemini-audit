"""投稿準備成果物の整合性・ハッシュ・プライバシー一括検証スクリプト。"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

EXPECTED_FROZEN: dict[str, str] = {
    "src/arm0_prime_solver.py": "e8a8acb65d07f2c65f2c3cd6d16c12370e3c7cdf27aa84d01aaa2a16a09cb130",
    "src/arm0_solver.py": "60985b4f9879dcae8a2ce80175d1a28305a95d6ed1328fef5ccbf7906db2c019",
    "src/claim_ledger.py": "e4d5c09e3ff40d054c09b5ac8a4038724bfcd4b156f7c1da9430a09a11c70d4f",
    "src/verifier_fractions.py": "ee83a1945dd079f29ef5e22b8329d3bea12c27ef1c19271c96fb2854da6b6433",
    "src/verifier_mpmath.py": "92337ab2c54584f322adb74acbd11b0282c1f2c91686fe804b8c785783cd2767",
    "src/arm1_frozen.py": "3f05f1fc797b9de0d58e6b6e493d54cfca22fb081d234763a47372a9dbe47c44",
    "src/arm1_variants.py": "14741ebc24975735a60680b84970112ecc2f9e964e11b72010c749fc7551e38d",
    "logs/arm1_claims_chain.jsonl": "ef4635c24bbbd86f903288a4b2fffe1a4974d06e1eed1a35dfbfa2caa4587d67",
    "outputs/commitment_2026-12.txt": "b1df5b1c78553feae9e70ab81393ee80540942addff20d7c95f497451fc1e536",
    "outputs/commitment_2026-12_v2.txt": "576159c953b91605258df27484f7f01aad493b4f2462663d5560ab7ebafc0256",
    "outputs/commitment_2026-12_v3.txt": "bf7a2b4adf05c1f9bf1619ca1d974e1c9556a1e88ef4e7b46fe690cf7f9b5bba",
}

NEW_OR_UPDATED_FILES: tuple[str, ...] = (
    "docs/preregistration.md",
    "src/prepare_packomania_submission_12d.py",
    "src/prepare_packomania_submission_hp.py",
    "src/verify_submission_artifacts.py",
    "outputs/preregistration_addendum_section10_draft.md",
    "outputs/packomania_11rows_12d_check.json",
    "outputs/packomania_11rows_12d_check.csv",
    "outputs/packomania_11rows_hp_30d_check.json",
    "outputs/packomania_11rows_hp_30d_check.csv",
    "outputs/packomania_submission_email_draft_en.txt",
    "outputs/hillenbrand_csv_provenance.json",
)


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 を返す。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """凍結ハッシュ・メール数値照合・.pck/.zip 著者行・新規ファイル SHA-256 を検証する。"""
    parser = argparse.ArgumentParser(description="投稿成果物の整合性・ハッシュ検証")
    parser.add_argument("--author", default="[YOUR NAME]", help="期待する著者行文字列")
    args = parser.parse_args()
    expected_author: str = args.author
    # 1. 凍結コード 7 ファイル＋主台帳＋commitment v1..v3
    for rel, expected in EXPECTED_FROZEN.items():
        got = sha256_file(Path(rel))
        if got != expected:
            raise RuntimeError(f"凍結ハッシュ不一致: {rel} ({got} != {expected})")
    print("FROZEN_7_LEDGER_COMMITMENTS_V1_V3_INTACT_OK")

    # 2. 30 桁 JSON とメール本文・元 (a′) ハッシュ照合
    hp_data = json.loads(
        Path("outputs/packomania_11rows_hp_30d_check.json").read_text(encoding="utf-8")
    )
    email_text = Path("outputs/packomania_submission_email_draft_en.txt").read_text(
        encoding="utf-8"
    )
    v3_text = Path("outputs/commitment_2026-12_v3.txt").read_text(encoding="utf-8")
    eval_hashes_text = Path("outputs/g3_eval_a_prime_hashes.json").read_text(
        encoding="utf-8"
    )

    assert len(hp_data["rows"]) == 11
    for row in hp_data["rows"]:
        n = row["n"]
        for key in ("pck_30d_sum", "packomania_2026_11_17", "hillenbrand_2026_12_01_12d"):
            val = row[key]
            if val not in email_text:
                raise RuntimeError(f"メール数値欠落: N={n} {key}={val}")
        if n in (585, 1101, 1397) and row["source_a_prime_sha256"] not in v3_text:
            raise RuntimeError(f"元 (a′) SHA-256 が commitment v3 と不一致: N={n}")
        if (
            n in (687, 762, 1027, 1091, 1157)
            and row["source_a_prime_sha256"] not in eval_hashes_text
        ):
            raise RuntimeError(f"元 (a′) SHA-256 が eval ハッシュ台帳と不一致: N={n}")
    print("EMAIL_11ROWS_AND_SOURCE_HASHES_MATCH_OK")

    # 3. 高精度 11 .pck・zip 内 11 .pck・12 桁 11 .pck すべての 2 行目が指定著者名であることを確認
    hp_dir = Path("data/interim/packomania_submission_hp")
    hp_pcks = sorted(hp_dir.glob("csqv*.pck"))
    assert len(hp_pcks) == 11, f"HP pck 件数異常: {len(hp_pcks)}"
    for pck in hp_pcks:
        line2 = pck.read_text(encoding="ascii").splitlines()[1].strip()
        if line2 != expected_author:
            raise RuntimeError(f"HP .pck 著者行不一致: {pck} -> {line2!r}")

    zip_path = Path(hp_data["zip_rel_path"])
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert len(names) == 11, f"zip 件数異常: {len(names)}"
        for name in names:
            line2 = zf.read(name).decode("ascii").splitlines()[1].strip()
            if line2 != expected_author:
                raise RuntimeError(f"zip 内 .pck 著者行不一致: {name} -> {line2!r}")

    d12_pcks = sorted(Path("data/interim/packomania_submission_12d").rglob("csqv*.pck"))
    assert len(d12_pcks) == 11, f"12d pck 件数異常: {len(d12_pcks)}"
    for pck in d12_pcks:
        line2 = pck.read_text(encoding="ascii").splitlines()[1].strip()
        if line2 != expected_author:
            raise RuntimeError(f"12d .pck 著者行不一致: {pck} -> {line2!r}")
    print("ALL_22_PCKS_AND_ZIP_AUTHOR_OK")

    # 4. 新規・更新ファイルの SHA-256 一覧
    print("\n=== SHA256 OF NEW/UPDATED REPO FILES ===")
    for rel in NEW_OR_UPDATED_FILES:
        print(f"{sha256_file(Path(rel))}  {rel}")
    print(f"{sha256_file(zip_path)}  {zip_path.as_posix()} (gitignored)")


if __name__ == "__main__":
    main()
