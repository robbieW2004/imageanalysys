"""Rebuild the evaluation datasets listed in eval/datasets.json.

  python eval/fetch_datasets.py DEST [--only camera,generators,skimage]

Downloads every file from the pinned commit of its source repository into
DEST/<folder>/<name>, checks its SHA256 and reports mismatches. Files that
are already present with the right hash are skipped. The scikit-image
samples are written from the installed scikit-image package (not an app
dependency: pip install scikit-image) and compared by decoded pixels.

The images are not part of this repository: they belong to their authors
and are only used, unmodified, as test inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

MANIFEST = Path(__file__).with_name("datasets.json")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_url(repository: str, commit: str, source_path: str) -> str:
    owner_repo = repository.rstrip("/").split("github.com/")[1]
    return f"https://raw.githubusercontent.com/{owner_repo}/{commit}/{urllib.parse.quote(source_path)}"


def fetch_repo_set(spec: dict, dest: Path) -> list[str]:
    folder = dest / spec["folder"]
    folder.mkdir(parents=True, exist_ok=True)
    problems = []
    for f in spec["files"]:
        target = folder / f["name"]
        if target.exists() and sha256(target) == f["sha256"]:
            continue
        url = raw_url(spec["repository"], spec["commit"], f["source_path"])
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                target.write_bytes(r.read())
        except OSError as e:
            problems.append(f"{f['name']}: download failed ({e})")
            continue
        if sha256(target) != f["sha256"]:
            problems.append(f"{f['name']}: SHA256 differs from the manifest")
    return problems


def pixel_hash(path: Path) -> str:
    import cv2 as cv
    import numpy as np

    im = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    return hashlib.sha256(np.ascontiguousarray(im).tobytes() + str(im.shape).encode()).hexdigest()


def fetch_skimage(spec: dict, dest: Path) -> list[str]:
    try:
        import cv2 as cv
        from skimage import data
    except ImportError:
        return ["skimage samples skipped: pip install scikit-image"]
    folder = dest / spec["folder"]
    folder.mkdir(parents=True, exist_ok=True)
    problems = []
    for f in spec["files"]:
        target = folder / f["name"]
        img = getattr(data, f["skimage"])()
        if img.ndim == 3:
            img = cv.cvtColor(img[:, :, :3], cv.COLOR_RGB2BGR)
        cv.imwrite(str(target), img)
        if pixel_hash(target) != f["pixels_sha256"]:
            problems.append(f"{f['name']}: pixels differ from the manifest")
    return problems


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dest")
    p.add_argument("--only", default="", help="comma separated set names from the manifest")
    a = p.parse_args(argv)
    manifest = json.loads(MANIFEST.read_text())
    wanted = [s for s in a.only.split(",") if s] or list(manifest)
    dest = Path(a.dest)
    problems = []
    for name in wanted:
        spec = manifest[name]
        found = fetch_skimage(spec, dest) if name == "skimage" else fetch_repo_set(spec, dest)
        print(f"{name}: {len(spec['files']) - len(found)} of {len(spec['files'])} files verified in {dest / spec['folder']}")
        problems += found
    for line in problems:
        print("  " + line)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
