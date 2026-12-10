"""XMP Edit History on the 102 camera photos: which carry XMP, which hold a
save history, what kind of saves, and whether any is reported as composite
or generated (none should be: they are camera originals, some re-saved by
their owners).

  python eval/eval_xmp_history.py DATA
"""

import sys
import time
from collections import Counter

from common import camera_photos, data_root, save

from gui.sherloq_app.core import xmp_history as X


def main():
    root = data_root(sys.argv)
    started = time.time()
    rows = []
    for path in camera_photos(root):
        rep = X.check_file(str(path))
        scopes = Counter(e.scope or "unstated" for e in rep.events)
        rows.append({
            "file": path.name,
            "packets": len(rep.packets),
            "creator_tool": rep.creator_tool,
            "events": len(rep.events),
            "scopes": dict(scopes),
            "agents": sorted({e.agent for e in rep.events if e.agent}),
            "severity": rep.severity,
            "findings": [f.title for f in rep.findings],
        })
    with_xmp = [r for r in rows if r["packets"]]
    history = [r for r in with_xmp if r["events"]]
    metadata_only = [r for r in history if set(r["scopes"]) == {"metadata"}]
    content = [r for r in history if "content" in r["scopes"]]
    summary = {
        "photos": len(rows),
        "with_xmp": len(with_xmp),
        "with_history": len(history),
        "metadata_saves_only": len(metadata_only),
        "content_saves": len(content),
        "content_save_agents": sorted({a for r in content for a in r["agents"]}),
        "severity": dict(Counter(r["severity"] or "none" for r in rows)),
        "composite_or_generated": [r["file"] for r in rows if r["severity"] in (X.GENERATED, X.COMPOSITE)],
    }
    save("xmp_history", summary, rows, started)


if __name__ == "__main__":
    main()
