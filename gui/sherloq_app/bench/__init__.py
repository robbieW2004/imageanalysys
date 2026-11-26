"""Forgery generator and benchmark harness for Sherloq tools.

* ``forge``: makes forgeries with exact ground truth masks from clean photos.
* ``detectors``: adapters that turn tool algorithms into per pixel score maps.
* ``metrics``: pixel and image level scores.
* ``runner``: runs detectors over a generated dataset and writes reports.

Command line: ``python -m gui.sherloq_app.bench --help``.
"""
