"""Generator Metadata on the ComfyUI example outputs (every recipe must be
read) and on the 102 camera photos (no generator may be reported).

  python eval/eval_gen_metadata.py DATA
"""

import sys
import time

from common import camera_photos, data_root, save

from gui.sherloq_app.core import gen_metadata as G


def run(path):
    rep = G.check_file(str(path))
    return {"file": path.name, "tool": rep.tool, "inputs": rep.inputs, "operations": rep.operations,
            "models": rep.models, "severity": rep.severity, "sources": rep.sources}


def main():
    root = data_root(sys.argv)
    started = time.time()
    generated = [run(p) for p in sorted((root / "gen").glob("*.png"))]
    camera = [run(p) for p in camera_photos(root)]
    summary = {
        "generator_files": len(generated),
        "recipes_read": sum(r["tool"] is not None for r in generated),
        "unread": [r["file"] for r in generated if r["tool"] is None],
        "with_input_images": {r["file"]: r["inputs"] for r in generated if r["inputs"]},
        "operations": {r["file"]: r["operations"] for r in generated if r["operations"]},
        "camera_photos": len(camera),
        "camera_false_findings": [r["file"] for r in camera if r["tool"] is not None],
    }
    save("gen_metadata", summary, generated + camera, started)


if __name__ == "__main__":
    main()
