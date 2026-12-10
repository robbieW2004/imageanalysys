"""pyproject.toml, gui/requirements.txt and the optional dependency table agree."""

import tomllib
from pathlib import Path

from gui.sherloq_app import optional
from gui.sherloq_app.bench.detectors import DETECTORS
from gui.sherloq_app.ui import registry

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]


def _name(requirement):
    for sep in "<>=!~[ ;":
        requirement = requirement.split(sep)[0]
    return requirement.lower()


def test_requirements_txt_matches_core_dependencies():
    lines = [
        line.strip()
        for line in (ROOT / "gui" / "requirements.txt").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    assert lines == PROJECT["dependencies"]


def test_optional_modules_map_to_extras():
    extras = PROJECT["optional-dependencies"]
    core = {_name(r) for r in PROJECT["dependencies"]}
    needed = {m for t in registry.TOOLS for m in t.needs} | {m for d in DETECTORS.values() for m in d.needs}
    for module in needed:
        assert module in optional.PACKAGES, module
        package, extra = optional.PACKAGES[module]
        assert package not in core, f"{package} is core, so {module} is not optional"
        assert package in {_name(r) for r in extras[extra]}, (module, extra)
    (everything,) = extras["all"]  # "sherloq[noiseprint,ml,trufor]"
    assert {extra for _, extra in optional.PACKAGES.values()} <= set(everything[8:-1].split(","))


def test_install_hint():
    hint = optional.install_hint(["torch"])
    assert "pip install torch" in hint and '".[noiseprint]"' in hint
    assert optional.install_hint(["xgboost"]).startswith("pip install xgboost")
    assert not optional.missing(["numpy"])
    assert optional.missing(["sherloq_no_such_module"]) == ["sherloq_no_such_module"]
