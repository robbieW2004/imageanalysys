"""Run detectors over a generated dataset and summarize the results."""

from __future__ import annotations

import csv
import os
import time
from collections import defaultdict
from typing import Callable

import cv2 as cv
import numpy as np

from gui.sherloq_app.bench import forge, metrics
from gui.sherloq_app.bench.detectors import DETECTORS

FIELDS = ["id", "type", "quality", "source", "detector", "pixel_auc", "best_f1", "image_score", "seconds", "error"]


def run(
    data_dir: str,
    detectors: list[str] | None = None,
    maps_dir: str | None = None,
    progress: Callable[[int, int, str], None] | None = None,
) -> list[dict]:
    """One row per (image, detector). Score maps are saved as PNG if ``maps_dir`` is set."""
    names = detectors or list(DETECTORS)
    unknown = set(names) - set(DETECTORS)
    if unknown:
        raise ValueError(f"unknown detector(s): {', '.join(sorted(unknown))}")
    items = forge.read_manifest(data_dir)
    rows = []
    total = len(items) * len(names)
    for k, item in enumerate(items):
        step = k * len(names)

        def tick(j, name, step=step, item=item):
            if progress:
                progress(step + j + 1, total, f"{item.id} {name}")

        rows += run_item(data_dir, item, names, maps_dir, tick)
    return rows


def run_item(data_dir, item, names, maps_dir=None, tick=None) -> list[dict]:
    """Rows of one manifest item for the detectors ``names``."""
    img = cv.imread(os.path.join(data_dir, item.image), cv.IMREAD_COLOR)
    mask = None
    if item.mask:
        mask = cv.imread(os.path.join(data_dir, item.mask), cv.IMREAD_GRAYSCALE) > 127
    rows = []
    for j, name in enumerate(names):
        if tick:
            tick(j, name)
        row = {"id": item.id, "type": item.type, "quality": item.quality, "source": item.source, "detector": name}
        start = time.time()
        try:
            score, image_score = DETECTORS[name].run(img)
            row["image_score"] = image_score
            if mask is not None:
                row["pixel_auc"] = metrics.pixel_auc(score, mask)
                row["best_f1"] = metrics.best_f1(score, mask)
            if maps_dir:
                os.makedirs(maps_dir, exist_ok=True)
                norm = cv.normalize(score, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
                cv.imwrite(os.path.join(maps_dir, f"{item.id}__{name}.png"), cv.applyColorMap(norm, cv.COLORMAP_JET))
        except Exception as e:  # a failing detector must not stop the run
            row["error"] = f"{type(e).__name__}: {e}"
        row["seconds"] = round(time.time() - start, 3)
        rows.append(row)
    return rows


def write_csv(rows: list[dict], path: str) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


def read_csv(path: str) -> list[dict]:
    def conv(k, v):
        if v == "":
            return None
        if k in ("pixel_auc", "best_f1", "image_score", "seconds"):
            return float(v)
        if k == "quality":
            return int(v)
        return v

    with open(path) as f:
        return [{k: conv(k, v) for k, v in r.items()} for r in csv.DictReader(f)]


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return (float(np.mean(vals)), len(vals)) if vals else (None, 0)


def summarize(rows: list[dict]) -> dict:
    """Aggregate tables keyed by detector."""
    dets = list(dict.fromkeys(r["detector"] for r in rows))
    types = [t for t in forge.OPERATIONS if any(r["type"] == t for r in rows)]
    quals = sorted({r["quality"] for r in rows}, key=lambda q: -1 if q is None else q)
    by = defaultdict(list)
    for r in rows:
        if not r.get("error"):
            by[(r["detector"], r["type"], r["quality"])].append(r)

    def collect(det, field, types_=None, quals_=None):
        out = []
        for t in types_ or types:
            for q in quals_ or quals:
                out += [r.get(field) for r in by[(det, t, q)]]
        return out

    pixel_auc, f1, img_auc, by_quality, seconds = {}, {}, {}, {}, {}
    for d in dets:
        pixel_auc[d] = {t: _mean(collect(d, "pixel_auc", [t])) for t in types}
        pixel_auc[d]["all"] = _mean(collect(d, "pixel_auc"))
        f1[d] = {t: _mean(collect(d, "best_f1", [t])) for t in types}
        f1[d]["all"] = _mean(collect(d, "best_f1"))
        pristine = [r["image_score"] for q in quals for r in by[(d, "pristine", q)]]
        img_auc[d] = {}
        for t in types:
            forged = [r["image_score"] for q in quals for r in by[(d, t, q)]]
            # pair each forgery type with pristine images at the qualities where it exists
            tq = {r["quality"] for q in quals for r in by[(d, t, q)]}
            prist = [r["image_score"] for q in tq for r in by[(d, "pristine", q)]]
            img_auc[d][t] = (metrics.image_auc(forged, prist), len(forged))
        img_auc[d]["all"] = (metrics.image_auc(collect(d, "image_score"), pristine), len(collect(d, "image_score")))
        by_quality[d] = {q: _mean(collect(d, "pixel_auc", None, [q])) for q in quals}
        seconds[d] = _mean([r["seconds"] for r in rows if r["detector"] == d])
    errors = [r for r in rows if r.get("error")]
    return {
        "detectors": dets,
        "types": types,
        "qualities": quals,
        "pixel_auc": pixel_auc,
        "best_f1": f1,
        "image_auc": img_auc,
        "pixel_auc_by_quality": by_quality,
        "seconds": seconds,
        "errors": errors,
        "images": len({r["id"] for r in rows}),
    }


def _fmt(cell):
    value, n = cell
    return "n/a" if value is None else f"{value:.2f}"


def markdown(summary: dict) -> str:
    from gui.sherloq_app.bench.detectors import DETECTORS as D

    types = summary["types"]
    dets = summary["detectors"]
    qlabel = ["PNG" if q is None else f"JPEG {q}" for q in summary["qualities"]]
    lines = [
        "# Sherloq benchmark",
        "",
        f"{summary['images']} images. AUC 0.5 = chance, 1.0 = perfect. "
        "Best F1 uses the best threshold for each image, so it is optimistic.",
        "",
    ]

    def table(title, data, cols, labels):
        lines.extend([f"## {title}", "", "| Detector | " + " | ".join(labels) + " |", "|---" * (len(labels) + 1) + "|"])
        for d in dets:
            lines.append(f"| {d} | " + " | ".join(_fmt(data[d][c]) for c in cols) + " |")
        lines.append("")

    table("Pixel AUC by forgery type", summary["pixel_auc"], types + ["all"], types + ["all"])
    table("Best F1 by forgery type", summary["best_f1"], types + ["all"], types + ["all"])
    table("Image level AUC (forged vs pristine)", summary["image_auc"], types + ["all"], types + ["all"])
    table("Pixel AUC by final compression", summary["pixel_auc_by_quality"], summary["qualities"], qlabel)
    lines.extend(["## Detectors", "", "| Detector | Tool | Score rule | Mean seconds per image |", "|---|---|---|---|"])
    for d in dets:
        sec = summary["seconds"][d][0]
        rule = D[d].rule.replace("|", "\\|")  # keep the table intact
        lines.append(f"| {d} | {D[d].tool} | {rule} | {sec:.2f} |")
    if summary["errors"]:
        lines.extend(["", f"## Errors ({len(summary['errors'])})", ""])
        for r in summary["errors"][:20]:
            lines.append(f"* {r['id']} / {r['detector']}: {r['error']}")
    return "\n".join(lines) + "\n"
