"""Command line interface: python -m gui.sherloq_app.bench <command>.

  generate SRC OUT   make forgeries with ground truth masks from clean photos
  run DATA           run detectors and write results.csv and summary.md
  report CSV         rebuild summary.md from an existing results.csv
  list               show available forgery types and detectors
"""

from __future__ import annotations

import argparse
import os
import sys

from gui.sherloq_app.bench import forge, runner
from gui.sherloq_app.bench.detectors import DETECTORS


def _qualities(text: str):
    out = []
    for part in text.split(","):
        part = part.strip().lower()
        out.append(None if part in ("png", "none", "lossless") else int(part))
    return out


def _names(text: str | None, valid, what):
    if not text:
        return list(valid)
    names = [n.strip() for n in text.split(",") if n.strip()]
    bad = [n for n in names if n not in valid]
    if bad:
        sys.exit(f"unknown {what}: {', '.join(bad)} (choose from {', '.join(valid)})")
    return names


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m gui.sherloq_app.bench", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="make a forgery dataset from clean photos")
    g.add_argument("src", help="folder of clean (unedited) photos")
    g.add_argument("out", help="output folder")
    g.add_argument("--qualities", default="png,95,80", help="final formats, e.g. png,95,80")
    g.add_argument("--types", help="comma separated forgery types (default: all)")
    g.add_argument("--max-size", type=int, default=1024, help="longest side after downscaling")
    g.add_argument("--limit", type=int, help="use only the first N photos")
    g.add_argument("--seed", type=int, default=0)

    r = sub.add_parser("run", help="run detectors on a generated dataset")
    r.add_argument("data", help="folder written by 'generate'")
    r.add_argument("--detectors", help="comma separated detector names (default: all)")
    r.add_argument("--out", help="results folder (default: DATA/results)")
    r.add_argument("--save-maps", action="store_true", help="also save every score map as PNG")

    rep = sub.add_parser("report", help="rebuild summary.md from results.csv")
    rep.add_argument("csv")

    sub.add_parser("list", help="list forgery types and detectors")
    a = p.parse_args(argv)

    if a.cmd == "list":
        print("Forgery types:")
        for name, fn in forge.OPERATIONS.items():
            print(f"  {name:12s} {fn.__doc__.strip().splitlines()[0]}")
        print("Detectors:")
        for d in DETECTORS.values():
            print(f"  {d.name:14s} {d.tool}: {d.rule}")
        return

    if a.cmd == "generate":
        types = _names(a.types, list(forge.OPERATIONS), "forgery type")
        sources = forge.load_sources(a.src, a.max_size)
        if a.limit:
            sources = sources[: a.limit]
        if not sources:
            sys.exit(f"no readable images in {a.src}")
        items = forge.generate(sources, a.out, _qualities(a.qualities), types, a.seed)
        print(f"{len(items)} images from {len(sources)} photos written to {a.out}")
        return

    if a.cmd == "run":
        names = _names(a.detectors, list(DETECTORS), "detector")
        out = a.out or os.path.join(a.data, "results")
        os.makedirs(out, exist_ok=True)

        def progress(i, n, msg):
            print(f"\r[{i}/{n}] {msg:60.60s}", end="", file=sys.stderr, flush=True)

        rows = runner.run(a.data, names, os.path.join(out, "maps") if a.save_maps else None, progress)
        print(file=sys.stderr)
        csv_path = os.path.join(out, "results.csv")
        runner.write_csv(rows, csv_path)
        a.csv = csv_path

    rows = runner.read_csv(a.csv)
    md = runner.markdown(runner.summarize(rows))
    md_path = os.path.join(os.path.dirname(os.path.abspath(a.csv)), "summary.md")
    with open(md_path, "w") as f:
        f.write(md)
    print(md)
    print(f"Written: {a.csv}, {md_path}")


if __name__ == "__main__":
    main()
