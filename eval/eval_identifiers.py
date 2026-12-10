"""Device Identifiers across the 102 camera photos: identifiers found per
category, values shared between files (each photo comes from a different
camera, so shared body serials would be false links) and counter order
conflicts.

  python eval/eval_identifiers.py DATA
"""

import sys
import time
from collections import Counter

from common import camera_photos, data_root, save

from gui.sherloq_app.core import identifiers as I
from gui.sherloq_app.core.utility import exiftool_exe


def main():
    root = data_root(sys.argv)
    camera_photos(root)
    started = time.time()
    records = I.analyse_folder(str(root / "cam" / "real"), exiftool_exe())
    elapsed = round(time.time() - started, 1)
    links = I.links(records)
    order = I.counter_order(records)
    per_category = Counter(i.category for r in records for i in r.idents)
    files_with = Counter(c for r in records for c in {i.category for i in r.idents})
    rows = [{"file": r.path.split("/")[-1], "make_model": r.make_model,
             "identifiers": [(i.category, i.tag, i.value) for i in r.idents]} for r in records]
    summary = {
        "photos": len(records),
        "seconds": elapsed,
        "files_with_category": dict(files_with),
        "identifiers_per_category": dict(per_category),
        "shared_values": [{"tag": k.tag, "value": k.value, "files": [f.split("/")[-1] for f in k.files]} for k in links],
        "counter_order_conflicts": len(order),
    }
    save("identifiers", summary, rows, started)


if __name__ == "__main__":
    main()
