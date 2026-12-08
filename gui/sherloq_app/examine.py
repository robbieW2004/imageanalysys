"""Examine photos without the GUI: python -m gui.sherloq_app.examine IMG...

Runs the evidence checks that need no user input (processing history,
claims against evidence, encoder signature, double compression, sensor
defects) and prints a text summary, JSON (``--json``) or one HTML report
(``--html FILE``). The exit status is 2 when any file shows an inconsistency
between its claims and its content, so scripts can flag files for review.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys

import cv2 as cv


def examine(path: str) -> dict:
    from gui.sherloq_app.core import claims, dq, encoder, history, hotpixels
    from gui.sherloq_app.core.jpeg import file_tables

    out: dict = {"file": path}
    image = cv.imread(path, cv.IMREAD_COLOR)
    if image is None:
        out["error"] = "unreadable image"
        return out
    out["size"] = {"width": int(image.shape[1]), "height": int(image.shape[0]), "bytes": os.path.getsize(path)}

    hist = history.reconstruct(image, path)
    out["history"] = history.as_text(hist)

    rep = claims.assess(image, path)
    out["claims"] = [r.__dict__ for r in rep.rows]
    out["inconsistencies"] = len(rep.inconsistencies)
    out["_claims_html"] = claims.to_html(rep)

    try:
        sig, _ = encoder.read(path)
        out["encoder"] = [o.text for o in encoder.describe(sig)]
        matches = encoder.match(sig, encoder.load_library())
        if matches:
            m = matches[0]
            out["encoder_match"] = {"label": m.label, "score": round(m.score, 3)}
    except Exception as e:  # not a JPEG, or a damaged one
        out["encoder"] = [f"not parsed: {e}"]

    tables = file_tables(path)
    if tables:
        res = dq.analyse(image, tables[0])
        out["double_compression"] = {
            "detected": bool(res.detected),
            "first_quality": res.first_quality,
            "quality_range": list(res.quality_range) if res.quality_range else None,
            "explained": round(res.gain, 3),
        }

    with open(path, "rb") as f:
        is_jpeg = f.read(2) == b"\xff\xd8"
    if is_jpeg:
        from gui.sherloq_app.core import c2pa

        try:
            cred = c2pa.read(path)
            out["content_credentials"] = c2pa.describe(cred)
            out["content_credentials_ok"] = None if not cred.present else (cred.hash_ok is not False and cred.signature_ok is not False)
        except Exception as e:
            out["content_credentials"] = [f"unreadable manifest store: {e}"]

    defects = hotpixels.find(image)
    out["isolated_pixels"] = len(defects)
    return out


def as_text(r: dict) -> str:
    lines = [f"== {r['file']}"]
    if "error" in r:
        return lines[0] + f"\n{r['error']}"
    s = r["size"]
    lines.append(f"{s['width']}x{s['height']}, {s['bytes']} bytes")
    lines.append("\nProcessing history:")
    lines += ["  " + x for x in r["history"].splitlines()]
    lines.append(f"\nClaims vs evidence ({r['inconsistencies']} inconsistencies):")
    for row in r["claims"]:
        lines.append(f"  [{row['status']}] {row['claim']}: {row['check']}: {row['detail']}")
    lines.append("\nEncoder:")
    lines += ["  " + x for x in r["encoder"]]
    if "encoder_match" in r:
        m = r["encoder_match"]
        lines.append(f"  closest library signature: {m['label']} ({100 * m['score']:.0f}%)")
    dqr = r.get("double_compression")
    if dqr:
        if dqr["detected"]:
            lo, hi = dqr["quality_range"]
            q = f"{lo}" if lo == hi else f"{lo} to {hi}"
            lines.append(f"\nDouble compression: aligned, first quality about {q} ({100 * dqr['explained']:.0f}% of misfit explained)")
        else:
            lines.append("\nDouble compression: no aligned double compression found")
    if "content_credentials" in r:
        lines.append("Content Credentials (C2PA):")
        lines += ["  " + x for x in r["content_credentials"]]
    lines.append(f"Isolated pixels (possible sensor defects): {r['isolated_pixels']}")
    return "\n".join(lines)


def as_html(results: list[dict]) -> str:
    parts = ["<!doctype html><html><head><meta charset='utf-8'><title>Sherloq examination</title>",
             "<style>body{font-family:sans-serif;max-width:1100px;margin:auto;padding:16px}"
             "pre{background:#f4f4f4;padding:8px;white-space:pre-wrap}td{font-size:14px}</style></head><body>",
             "<h1>Sherloq examination</h1>"]
    for r in results:
        parts.append(f"<h2>{html.escape(os.path.basename(r['file']))}</h2>")
        if "error" in r:
            parts.append(f"<p>{html.escape(r['error'])}</p>")
            continue
        parts.append(r["_claims_html"])
        rest = {k: v for k, v in r.items() if k not in ("claims", "_claims_html")}
        parts.append("<pre>" + html.escape(as_text({**rest, "claims": []}).split("\n", 1)[1]) + "</pre>")
    parts.append("<p><i>Automatic checks only. No finding proves a file authentic.</i></p></body></html>")
    return "".join(parts)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m gui.sherloq_app.examine", description=__doc__.split("\n\n")[0])
    p.add_argument("images", nargs="+")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--json", action="store_true", help="print JSON instead of text")
    g.add_argument("--html", metavar="FILE", help="write one HTML report for all images")
    a = p.parse_args(argv)
    results = []
    for path in a.images:
        print(f"examining {path}", file=sys.stderr)
        results.append(examine(path))
    if a.json:
        print(json.dumps([{k: v for k, v in r.items() if not k.startswith("_")} for r in results], indent=2))
    elif a.html:
        with open(a.html, "w", encoding="utf-8") as f:
            f.write(as_html(results))
        print(f"written {a.html}", file=sys.stderr)
    else:
        print("\n\n".join(as_text(r) for r in results))
    return 2 if any(r.get("inconsistencies") for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
