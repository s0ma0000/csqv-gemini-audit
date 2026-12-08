"""事前登録ファイル (`docs/preregistration.md`) の git commit ID と SHA-256 をログ記録するスクリプト。"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

PREREG_PATH = Path("docs/preregistration.md")
LOG_PATH = Path("logs/experiment_runs.jsonl")


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256 ハッシュを返す。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    """HEAD コミット ID と `docs/preregistration.md` の SHA-256 を取得し相対パスログへ追記する。"""
    parser = argparse.ArgumentParser(description="prereg コミット ID と SHA-256 をログ記録する")
    parser.add_argument(
        "--gate",
        type=str,
        default="PRE_G3_PREREG_LOCK",
        help="ログに記録するゲート名",
    )
    args = parser.parse_args()

    commit_id = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    prereg_sha = sha256_file(PREREG_PATH)
    prereg_bytes = PREREG_PATH.stat().st_size

    entry = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "gate": args.gate,
        "command": f"uv run python -m src.log_prereg_lock --gate {args.gate}",
        "seed": None,
        "git_commit_id": commit_id,
        "prereg_path": PREREG_PATH.as_posix(),
        "prereg_sha256": prereg_sha,
        "prereg_bytes": prereg_bytes,
        "python_version": platform.python_version(),
    }
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as lf:
        lf.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(json.dumps(entry, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
