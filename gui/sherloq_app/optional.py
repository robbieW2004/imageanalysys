"""Optional dependencies: which pyproject extra provides a module and how to install it.

Core dependencies are always installed. Tools that need an optional one list
its import name in ``ToolSpec.needs`` (ui/registry.py) or ``Detector.needs``
(bench/detectors.py); when it is missing the tool opens with an install hint
instead of failing."""

import importlib.util
from functools import lru_cache

# import name -> (pip package, pyproject extra)
PACKAGES = {
    "torch": ("torch", "noiseprint"),
    "xgboost": ("xgboost", "ml"),
    "timm": ("timm", "trufor"),
    "tqdm": ("tqdm", "trufor"),
    "yacs": ("yacs", "trufor"),
}


@lru_cache(maxsize=None)
def available(module: str) -> bool:
    """True when ``module`` can be imported; looks it up without importing it."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def missing(modules) -> list:
    return [m for m in modules if not available(m)]


def install_hint(modules) -> str:
    """The pip command that installs ``modules``, and the matching extras."""
    packages = sorted({PACKAGES.get(m, (m, None))[0] for m in modules})
    extras = sorted({PACKAGES[m][1] for m in modules if m in PACKAGES})
    hint = f"pip install {' '.join(packages)}"
    if extras:
        hint += f'\nor, from the Sherloq folder: pip install -e ".[{",".join(extras)}]"'
    if "torch" in modules:
        hint += (
            "\nWithout an NVIDIA GPU the CPU build is much smaller: "
            "pip install torch --index-url https://download.pytorch.org/whl/cpu"
        )
    return hint


class MissingDependency(ImportError):
    pass


def require(*modules) -> None:
    """Raise MissingDependency with an install hint when a module is missing."""
    lacking = missing(modules)
    if lacking:
        raise MissingDependency(f"{', '.join(lacking)} is not installed. Install with:\n{install_hint(lacking)}")
