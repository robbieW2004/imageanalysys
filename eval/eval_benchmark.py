"""Forgery benchmark of every detector on the camera photos.

  python eval/eval_benchmark.py DATA [--photos 36] [--jobs 4] [--work DIR] [--detectors a,b] [--crop 2048]

Takes ``--photos`` camera photos spread evenly over DATA/cam/real (built by
eval/fetch_datasets.py), downscales them to 1024 px, makes one pristine copy
and one forgery of each type per final format (PNG, JPEG 95, JPEG 80) with
the benchmark generator, and runs every detector whose optional modules are
installed on every image, one image per process.

Writes eval/results/benchmark.json (the summary tables), benchmark.md (the
same as Markdown) and benchmark_rows.csv.gz (one row per image and detector),
and, for a run of every detector, gui/sherloq_app/data/benchmark.json: the
overall numbers the tool tree shows (ui/reliability.py).
``--app-data`` only rebuilds that file from the saved results.

Shrinking erases the traces of camera hardware (the demosaicing pattern, the
camera encoder's JPEG dimples, lens aberration), so the detectors that read
them abstain on nearly every image. ``--crop 2048`` runs the benchmark on
native resolution centre crops instead and writes benchmark_crop.*; the app
shows both runs.
"""

from __future__ import annotations

import argparse
import gzip
import os
import shutil
import sys
import tempfile
import time

# one thread per worker process: the parallelism is across images
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

from common import RESULTS, ROOT, camera_photos, save  # noqa: E402

QUALITIES = [None, 95, 80]
APP_DATA = ROOT / "gui" / "sherloq_app" / "data" / "benchmark.json"
MAX_SIZE = 1024
RUNS = {"benchmark": "shrunk to 1024 px", "benchmark_crop": "cropped to {} px at native resolution"}


def _worker_init():
    import cv2 as cv

    cv.setNumThreads(1)
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass


def _run(args):
    data, item, names = args
    from gui.sherloq_app.bench import runner

    return runner.run_item(data, item, names)


def _jsonable(summary: dict) -> dict:
    """Tuple cells -> {"mean", "n"}; quality keys None/95 -> "png"/"jpeg95"."""

    def q(k):
        return "png" if k is None else f"jpeg{k}" if isinstance(k, int) else k

    def cell(v):
        if isinstance(v, tuple):
            return {"mean": None if v[0] is None else round(v[0], 4), "n": v[1]}
        if isinstance(v, dict):
            return {str(q(k)): cell(x) for k, x in v.items()}
        return v

    out = {k: cell(v) for k, v in summary.items() if k != "errors"}
    out["qualities"] = [q(x) for x in summary["qualities"]]
    out["errors"] = len(summary["errors"])
    return out


def _app_run(saved: dict) -> dict:
    from collections import Counter

    from gui.sherloq_app.bench.detectors import DETECTORS

    s = saved["summary"]
    tools = Counter(DETECTORS[n].tool for n in s["detectors"])

    def mean(cell):
        return None if cell is None or cell["mean"] is None else round(cell["mean"], 3)

    detectors = {}
    for n in s["detectors"]:
        types = {t: mean(c) for t, c in s["pixel_auc"][n].items() if t != "all" and mean(c) is not None}
        best = max(types, key=types.get) if types else None
        detectors[n] = {
            "tool": DETECTORS[n].tool,
            "label": n.replace("_", " ") if tools[DETECTORS[n].tool] > 1 else "",
            "pixel_auc": mean(s["pixel_auc"][n]["all"]),
            "best_type": best,
            "best_pixel_auc": types.get(best),
            "image_auc": mean(s["image_auc"][n]["all"]),
            "answered": s.get("answered", {}).get(n),
        }
    return {
        "setup": s["setup"],
        "commit": saved["commit"],
        "images": s["images"],
        "photos": len(s["photos"]),
        "detectors": detectors,
    }


def write_app_data() -> None:
    """Overall pixel AUC, best forgery type, image AUC and answered share per detector and run, for the UI."""
    import json

    runs = {}
    for name in RUNS:
        path = RESULTS / f"{name}.json"
        if path.exists():
            runs[name] = _app_run(json.loads(path.read_text()))
    app = {"source": "eval/eval_benchmark.py", "runs": runs}
    APP_DATA.parent.mkdir(parents=True, exist_ok=True)
    APP_DATA.write_text(json.dumps(app, indent=1) + "\n")
    print(f"-> {APP_DATA.relative_to(ROOT)}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("data", nargs="?")
    p.add_argument("--app-data", action="store_true", help="only rebuild the app's copy of the numbers")
    p.add_argument("--photos", type=int, default=36)
    p.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    p.add_argument("--work", help="folder for the generated images (default: a temporary folder)")
    p.add_argument("--detectors", help="comma separated detector names (default: all installed)")
    p.add_argument("--crop", type=int, help="native resolution centre crops of this size instead of shrinking")
    p.add_argument("--rows", help="rebuild the results from a saved rows file (.csv or .csv.gz) instead of running")
    a = p.parse_args(argv)
    if a.app_data:
        return write_app_data()
    if not a.data:
        p.error("DATA is required")
    started = time.time()

    import cv2 as cv
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    from gui.sherloq_app import optional
    from gui.sherloq_app.bench import forge
    from gui.sherloq_app.bench.detectors import DETECTORS

    photos = camera_photos(__import__("pathlib").Path(a.data))
    step = len(photos) / a.photos
    chosen = [photos[int(i * step)] for i in range(min(a.photos, len(photos)))]
    names = a.detectors.split(",") if a.detectors else [n for n, d in DETECTORS.items() if not optional.missing(d.needs)]
    run = dict(
        name="benchmark_crop" if a.crop else "benchmark",
        setup=RUNS["benchmark_crop"].format(a.crop) if a.crop else RUNS["benchmark"],
        size=a.crop or MAX_SIZE,
        jobs=a.jobs,
        photos=[f.name for f in chosen],
    )
    # the shrunk run of every detector feeds the app; a crop run feeds it for any detector set
    write_app = bool(a.crop) or not a.detectors
    if a.rows:
        rows = _read_rows(a.rows)
        names = list(dict.fromkeys(r["detector"] for r in rows))
        return _finish(rows, names, run, None, write_app)

    work = a.work or tempfile.mkdtemp(prefix="sherloq_bench_")
    shape = (lambda img: forge.crop(img, a.crop)) if a.crop else (lambda img: forge.fit(img, MAX_SIZE))
    sources = [(f.stem, shape(cv.imread(str(f), cv.IMREAD_COLOR))) for f in chosen]
    items = forge.generate(sources, work, QUALITIES, list(forge.OPERATIONS), seed=0)
    print(f"{len(items)} images from {len(sources)} photos in {work}; {len(names)} detectors", file=sys.stderr)

    rows = []
    # a worker that dies (out of memory) raises BrokenProcessPool instead of hanging
    with ProcessPoolExecutor(a.jobs, mp_context=get_context("spawn"), initializer=_worker_init) as pool:
        futures = [pool.submit(_run, (work, it, names)) for it in items]
        for k, fut in enumerate(as_completed(futures), 1):
            rows += fut.result()
            if k % 20 == 0 or k == len(items):
                print(f"\r[{k}/{len(items)}] {time.time() - started:.0f} s", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    order = {it.id: i for i, it in enumerate(items)}
    rows.sort(key=lambda r: (order[r["id"]], names.index(r["detector"])))
    _finish(rows, names, run, started, write_app)
    if not a.work:
        shutil.rmtree(work, ignore_errors=True)


def _read_rows(path: str) -> list[dict]:
    from gui.sherloq_app.bench import runner

    if not path.endswith(".gz"):
        return runner.read_csv(path)
    with tempfile.TemporaryDirectory() as tmp:
        plain = os.path.join(tmp, "rows.csv")
        with gzip.open(path, "rb") as g, open(plain, "wb") as f:
            shutil.copyfileobj(g, f)
        return runner.read_csv(plain)


def _finish(rows, names, run, started, write_app=True) -> None:
    from gui.sherloq_app.bench import runner
    from gui.sherloq_app.bench.detectors import DETECTORS

    name = run["name"]
    summary = runner.summarize(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.md").write_text(runner.markdown(summary))
    csv_path = RESULTS / f"{name}_rows.csv"
    runner.write_csv(rows, str(csv_path))
    # GzipFile (not gzip.open) takes mtime; 0 keeps the file byte identical between runs
    with open(csv_path, "rb") as f, gzip.GzipFile(str(csv_path) + ".gz", "wb", mtime=0) as g:
        shutil.copyfileobj(f, g)
    csv_path.unlink()
    out = _jsonable(summary)
    out.update(
        setup=run["setup"],
        photos=run["photos"],
        max_size=run["size"],
        jobs=run["jobs"],
        detectors=names,
        skipped_detectors=[n for n in DETECTORS if n not in names],
        answered=answered(rows, names),
        error_examples=sorted({r["error"] for r in summary["errors"]})[:10],
    )
    save(name, out, None, started)
    if write_app:
        write_app_data()
    print(f"-> {(RESULTS / f'{name}.md').relative_to(ROOT)}, {(RESULTS / f'{name}_rows.csv.gz').relative_to(ROOT)}")


def answered(rows: list[dict], names: list[str]) -> dict:
    """Share of images on which each detector gave a result (an image score other than 0)."""
    out = {}
    for n in names:
        scores = [r["image_score"] for r in rows if r["detector"] == n and not r.get("error")]
        out[n] = round(sum(1 for v in scores if v) / len(scores), 3) if scores else None
    return out


if __name__ == "__main__":
    main()
