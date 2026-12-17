"""Shared helpers of the maintained evaluations in eval/.

Every evaluation takes the dataset root built by eval/fetch_datasets.py,
prints a short summary and writes its full results to eval/results/<name>.json
so the documented numbers can be checked against a file in the repository.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def data_root(argv: list[str]) -> Path:
    """Dataset root from the first argument or SHERLOQ_EVAL_DATA."""
    root = argv[1] if len(argv) > 1 else os.environ.get("SHERLOQ_EVAL_DATA")
    if not root:
        sys.exit(f"usage: python {argv[0]} DATA   (DATA as built by eval/fetch_datasets.py, or set SHERLOQ_EVAL_DATA)")
    return Path(root)


def camera_photos(root: Path) -> list[Path]:
    files = sorted((root / "cam" / "real").glob("*.jpg"))
    if not files:
        sys.exit(f"no camera photos under {root / 'cam' / 'real'}: run eval/fetch_datasets.py first")
    return files


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def save(name: str, summary: dict, rows: list | None = None, started: float | None = None) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = {
        "evaluation": name,
        "commit": _commit(),
        "python": platform.python_version(),
        "platform": platform.system(),
        "seconds": round(time.time() - started, 1) if started else None,
        "summary": summary,
        "rows": rows or [],
    }
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))
    print(f"-> {path.relative_to(ROOT)}")
    return path
