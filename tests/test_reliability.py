"""Reliability labels: one per tool, sources that exist, and a current docs/capabilities.md."""

import importlib.util
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui.sherloq_app.bench.detectors import DETECTORS  # noqa: E402
from gui.sherloq_app.ui import registry, reliability  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKED = {d.tool for d in DETECTORS.values()}


def test_records_match_registry():
    names = {t.name for t in registry.TOOLS}
    assert set(reliability.TOOLS) <= names, set(reliability.TOOLS) - names
    assert names <= set(reliability.TOOLS), "label every tool, if only as unmeasured or viewer"


@pytest.mark.parametrize("name", sorted(reliability.TOOLS))
def test_record(name):
    rel = reliability.get(name)
    assert rel.kind in reliability.KINDS
    if rel.source and rel.source != "not preserved":
        assert (ROOT / rel.source).exists(), rel.source
    if rel.kind == "benchmark":
        assert name in BENCHMARKED, f"{name} is labelled benchmarked but has no detector"
    if rel.kind in ("measured", "simulated"):
        assert rel.note and rel.source, "measured tools state numbers and where they come from"
    label, text = reliability.describe(name)
    assert label and text.endswith(".")


def test_benchmark_numbers_cover_detectors():
    data = reliability.benchmark()
    if not data:
        pytest.skip("no gui/sherloq_app/data/benchmark.json yet")
    assert "benchmark" in data["runs"]
    for run in data["runs"].values():
        for name, det in run["detectors"].items():
            assert det["tool"] == DETECTORS[name].tool
            assert "Forgery benchmark" in reliability.benchmark_note(det["tool"])
            assert det["answered"] is not None
    assert {d["tool"] for r in data["runs"].values() for d in r["detectors"].values()} <= {
        t.name for t in registry.TOOLS
    }


def test_benchmark_note_format(monkeypatch):
    def det(**kw):
        return {"tool": "Blur & Sharpness", "label": "", "pixel_auc": 0.61, "best_type": "splice",
                "best_pixel_auc": 0.8, "image_auc": 0.52, "answered": 1.0, **kw}

    fake = {"runs": {
        "benchmark": {"setup": "shrunk to 1024 px", "images": 10, "photos": 2,
                      "detectors": {"blur": det(label="blur"), "sharpen": det(label="sharpen", answered=0.0)}},
        "benchmark_crop": {"setup": "cropped to 2048 px at native resolution", "images": 10, "photos": 2,
                           "detectors": {"blur": det(answered=0.4, best_type="double_jpeg")}},
    }}
    monkeypatch.setattr(reliability, "benchmark", lambda: fake)
    note = reliability.benchmark_note("Blur & Sharpness")
    assert note == (
        "Forgery benchmark, 10 images from 2 camera photos shrunk to 1024 px (AUC 0.5 is chance): "
        "blur: pixel AUC 0.61 (best 0.80 on splice), image AUC 0.52; sharpen: no result on any image. "
        "Forgery benchmark, 10 images from 2 camera photos cropped to 2048 px at native resolution "
        "(AUC 0.5 is chance): pixel AUC 0.61 (best 0.80 on double jpeg), image AUC 0.52, "
        "a result on 40% of the images."
    )
    assert reliability.benchmark_note("Original Image") == ""


def test_capabilities_page_is_current():
    spec = importlib.util.spec_from_file_location("capabilities", ROOT / "eval" / "capabilities.py")
    cap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cap)
    page = (ROOT / "docs" / "capabilities.md").read_text()
    assert page == cap.render(), "run: python eval/capabilities.py"
    readme = (ROOT / "README.md").read_text()
    assert readme == cap.readme_with_tool_list(readme), "run: python eval/capabilities.py"


def test_every_tool_is_described():
    text = (ROOT / "docs" / "tools.md").read_text()
    headings = {line[4:].strip() for line in text.splitlines() if line.startswith("### ")}
    assert {t.name for t in registry.TOOLS} == headings


def test_tree_shows_labels():
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    from gui.sherloq_app.ui.tools import ToolTree

    tree = ToolTree()
    item = tree.findItems("JPEG Compatibility", Qt.MatchFixedString | Qt.MatchRecursive)[0]
    assert "Measured: On 102 camera photos" in item.toolTip(0)
    assert not item.icon(0).isNull()
