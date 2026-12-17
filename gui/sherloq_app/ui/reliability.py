"""How far each tool's output can be trusted, shown in the tool tree and the status bar.

Every tool has a kind (what sort of evidence it gives) and, where it was
measured, the key numbers and where they come from. Tools that feed the
forgery benchmark (bench/detectors.py, a Detector whose ``tool`` is the
tool's name) get the benchmark numbers from data/benchmark.json, which
eval/eval_benchmark.py writes: one set per benchmark run (photos shrunk to
1024 px, and native resolution crops for the detectors of camera traces). A tool without an entry here is labelled
"Not measured", so adding a tool never needs this file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

BENCHMARK_FILE = Path(__file__).resolve().parents[1] / "data" / "benchmark.json"

# kind -> (label, meaning, colour of the tree marker)
KINDS = {
    "measured": ("Measured", "Detection and false alarm rates measured on real photos", "#2e7d32"),
    "simulated": ("Measured in simulation", "Rates measured on simulated scenes, pages or embeddings only", "#9e9d24"),
    "benchmark": ("Benchmarked", "Scored on the forgery benchmark made from camera photos", "#00838f"),
    "reader": ("Reads file data", "Reports what the file stores; exact as a reader, but stored data can be edited or removed", "#1565c0"),
    "framework": ("Statistics over tools", "Turns other tools' scores into tests; only as strong as the tools selected", "#6a1b9a"),
    "viewer": ("Visual aid", "Shows the image another way for you to judge; makes no finding of its own", "#757575"),
    "unmeasured": ("Not measured", "Makes findings that have not been measured; treat them as leads", "#e65100"),
    "hider": ("Hides data", "Hides data in the image; the round trip is checked with Sherloq's own detector", "#ad1457"),
    "service": ("External", "Opens an external program or web service", "#757575"),
}


@dataclass(frozen=True)
class Reliability:
    kind: str
    note: str = ""  # the key numbers and caveats, one or two sentences
    source: str = ""  # where the numbers come from (see eval/INDEX.md)


A = "eval/archive/"
R = Reliability

TOOLS = {
    # General
    "Original Image": R("viewer"),
    "File Digest": R("reader", "Cryptographic hashes are exact; perceptual hashes find near duplicates, not edits."),
    "Hex Editor": R("service"),
    "Similarity Search": R("service", "Results depend entirely on the search services."),
    "Donor Search": R(
        "measured",
        "On 32 real splices searched among 70 photos the donor came first for 15 of 16 textured regions; "
        "flat regions are missed. None of 128 regions from photos outside the folder matched.",
        A + "pv_eval.py",
    ),
    # Metadata
    "Header Structure": R("reader"),
    "EXIF Full Dump": R("reader"),
    "Thumbnail Analysis": R("reader", "The comparison is visual; Embedded Media measures it."),
    "Geolocation data": R("reader"),
    "XMP Edit History": R(
        "reader",
        "On 102 camera photos 26 carry XMP and 3 show an editor save; none was reported composite or "
        "generated. XMP is easy to remove or forge: its absence proves nothing.",
        "eval/eval_xmp_history.py",
    ),
    "Generator Metadata": R(
        "reader",
        "Read the recipes of 8 of 9 ComfyUI example files (the ninth has none); no false finding on 102 "
        "camera photos. Recipes are easy to strip or forge.",
        "eval/eval_gen_metadata.py",
    ),
    "Embedded Media": R(
        "measured",
        "On 97 camera photos a painted 6% ellipse was marked against the largest preview in 84 and a crop "
        "to 49% reported in 93. Editors that rebuild the previews leave nothing to compare.",
        A + "emb_eval.py",
    ),
    "Device Identifiers": R(
        "reader",
        "On 102 camera photos every body serial was unique and the one shared artist was found. "
        "Metadata is easy to remove or forge, so a missing link proves nothing.",
        "eval/eval_identifiers.py",
    ),
    # Inspection, Detail, Colors
    "Enhancing Magnifier": R("viewer"),
    "Channel Histogram": R("viewer"),
    "Global Adjustments": R("viewer"),
    "Reference Comparison": R("viewer"),
    "Luminance Gradient": R("viewer"),
    "Echo Edge Filter": R("viewer"),
    "Wavelet Threshold": R("viewer"),
    "Frequency Split": R("viewer"),
    "RGB/HSV Plots": R("viewer"),
    "Space Conversion": R("viewer"),
    "PCA Projection": R("viewer"),
    "Pixel Statistics": R("viewer"),
    # Noise
    "Signal Separation": R("viewer"),
    "Min/Max Deviation": R("benchmark"),
    "Bit Plane Values": R("viewer"),
    "Wavelet Blocking": R("benchmark"),
    "PRNU Identification": R("unmeasured", "Tests cover synthetic fingerprints only; no measurement on real cameras is kept."),
    "Noise Level Function": R(
        "measured",
        "On 102 untouched camera JPEGs 45% got at least one candidate region (1.4% of the image on "
        "average); a blurred 512 px patch was found in 53%. A save below quality 95 removes the noise it reads.",
        A + "nlf_eval.py",
    ),
    # JPEG
    "Quality Estimation": R("reader", "Quantization tables are read exactly; the quality is the closest standard table."),
    "Error Level Analysis": R("benchmark"),
    "Multiple Compression": R("benchmark"),
    "JPEG Ghost Maps": R("benchmark"),
    "JPEG Grid Map": R("benchmark", "A final save on the same grid at moderate quality overwrites the evidence."),
    "JPEG Compatibility": R(
        "measured",
        "On 102 camera photos edited and saved losslessly after a quality 80 JPEG, pasted, cloned and blurred "
        "squares were marked in 94%, 88% and 82% (82%, 73%, 22% straight from the camera); 3 of 102 clean "
        "photos had a false block. For lossless files only.",
        A + "jc_eval.py",
    ),
    # Tampering
    "Contrast Enhancement": R("unmeasured"),
    "Copy-Move Forgery": R("benchmark"),
    "Composite Splicing": R("benchmark"),
    "Image Resampling": R("unmeasured"),
    "Dense Copy-Move": R(
        "measured",
        "On 102 camera photos with one planted clone, 30 of 33 unscaled textured clones of 96 px or more were "
        "found, 46 of 72 over all sizes and rotations; 5 of 102 clean photos showed a false pair.",
        A + "cm_eval2.py",
    ),
    "Glyph Clones": R(
        "simulated",
        "Simulated pages: 0 false pairs in 48 clean pages, 44 of 48 pasted characters found lossless, 8 to 10 "
        "of 12 after JPEG 90. 3 of 34 camera photos showed a false pair.",
        A + "gl_eval.py",
    ),
    "Text Lines": R(
        "simulated",
        "Simulated pages: 0 false words of 5623 scanned; a word moved 1.5 px found 10 of 10 (28 of 30 when "
        "printed and photographed), a 1 degree tilt 10 of 10 (27 of 30).",
        A + "tl_eval.py",
    ),
    "Halftone Screen": R(
        "simulated",
        "36 photos printed in simulation with a 160 px region changed: pasted from the unprinted photo found 32, "
        "cut from another print 25, smoothed 30; 1 of 36 untouched pages falsely marked.",
        A + "ht_eval.py",
    ),
    # AI Solutions
    "TruFor": R("unmeasured", "A research model run as published; not measured in this repository."),
    # Various
    "Median Filtering": R("benchmark"),
    "Illuminant Map": R("benchmark", "Surface colours move the estimates too; test a suspicious object with Region Test."),
    "Dead/Hot Pixels": R("unmeasured", "The chance level of shared positions is a Poisson test; matching itself is not measured."),
    "Stereogram Decoder": R("viewer"),
    "Shadows & Perspective": R(
        "simulated",
        "Simulation with 1 px click noise: focal length within 2% (median); a corner crop keeping 75% of the "
        "frame flagged in 72% of scenes, 2 of 199 uncropped scenes falsely.",
        A + "in_eval.py",
    ),
    "CFA Traces": R(
        "unmeasured",
        "The forgery benchmark cannot exercise it: its camera JPEGs keep almost no demosaicing trace even at native "
        "resolution, and JPEG below about quality 95 or resizing erases it. Needs uncompressed photos to evaluate.",
    ),
    "Chromatic Aberration": R(
        "unmeasured",
        "The forgery benchmark cannot exercise it: centre crops hold too little lens aberration and shrinking "
        "erases it. Many cameras correct the aberration before saving.",
    ),
    "Spectral Fingerprint": R("benchmark"),
    "JPEG Dimples": R(
        "unmeasured",
        "Too few benchmark images carry dimples to measure it. Many phones never make dimples; resizing erases them.",
    ),
    "Light Direction": R(
        "simulated",
        "Rendered spheres with texture, highlights, JPEG and 2 px click jitter: median error 4 degrees, 90% under 11.",
        A + "lt_eval.py",
    ),
    "Object Heights": R(
        "simulated",
        "Simulated camera with 1 px click noise: heights within 3 cm; a person pasted 35% too large reads 2.34 m.",
        "tests/test_heights.py",
    ),
    "Eye Highlights": R(
        "simulated",
        "Simulated eyes with a 20 px iris: median error 3 degrees facing the camera, 8 with varied gaze; "
        "20 degrees or more for 10 px eyes.",
        "not preserved",
    ),
    "Plane Rectification": R(
        "simulated",
        "Simulation with 1 px click noise: distances within 0.15%; a box pasted 5 or 10 degrees off the "
        "perspective flagged in 55% or 84% of scenes, none of 300 genuine ones.",
        A + "pl_eval.py",
    ),
    "Lens Distortion": R(
        "simulated",
        "Simulated photos: 3 of 500 genuine edges flagged; an edge from an undistorted photo found in 78 to 92 "
        "of 100. Phones and many cameras correct distortion in the camera.",
        A + "ld_eval.py",
    ),
    "Blur & Sharpness": R("benchmark", "It localizes; its image level score does not decide whether a photo is edited."),
    # Evidence
    "Region Test": R("framework", "Its p values are only as strong as the tools run; check them with Blind Spots."),
    "Blind Spots": R("framework", "Shows where the selected tools could see an edit of the chosen kind in this image."),
    "Calibrated Scores": R(
        "framework",
        "The false alarm rate is exact only when the reference photos are comparable (same camera or app, size, quality).",
    ),
    "Processing History": R("unmeasured"),
    "Encoder Signature": R("reader", "Markers are parsed exactly; ranking against your library is not measured."),
    "Claims vs Evidence": R(
        "measured",
        "Scene light against the sun, 15 camera photos with GPS: all consistent at their stored time; with the "
        "clock moved 12 hours all 6 daylight photos flagged. Night and indoor photos cannot be checked this way.",
        A + "claims_e2e.py",
    ),
    "Content Credentials": R("reader", "The signed hash check is exact; the signer's certificate is not checked against a trust list."),
    # Steganography
    "Hidden Data": R("reader", "No false row filter message in 510 PNG encodings of 102 photos."),
    "Hidden Content": R("viewer"),
    "LSB Steganalysis": R(
        "measured",
        "Detects LSB replacement from about 0.06 bits per pixel; LSB matching is not detected.",
        A + "lsb_exp.py",
    ),
    "LSB Extraction": R("reader", "Reads the common layouts exactly; other layouts and encrypted data are not found."),
    "JPEG Steganalysis": R(
        "measured",
        "Half capacity OutGuess flagged in 97 to 100% with 1% of clean covers; of 102 camera JPEGs F5 flags 7 "
        "and OutGuess 2 falsely. nsF5, J-UNIWARD and UERD are not detected.",
        A + "hj_eval.py",
    ),
    "Palette Steganalysis": R(
        "measured",
        "72 quantized camera photos: 0.25 bits per pixel found in 70 to 72, 0.1 in 8 to 18; 1 clean image flagged.",
        A + "pal_eval.py",
    ),
    "Printer Tracking Dots": R(
        "simulated",
        "Simulated 600 dpi scans: decoded on 19 of 20 pages, nothing on 200 clean pages; fails at 300 dpi and "
        "after JPEG 75. Never tested on real printouts.",
        A + "td_eval.py",
    ),
    "Invisible Watermark": R(
        "simulated",
        "Simulated marks in 30 photos: found 30 of 30 lossless and after small crops, 5 at JPEG 95, none at "
        "JPEG 90 or after resizing; no false mark on 132 photos. Its absence means little.",
        A + "wm_eval.py",
    ),
    "PVD Steganalysis": R(
        "measured",
        "102 camera photos: none flagged; random bytes found in 12 of 12 down to a tenth of the capacity, "
        "5 of 12 at 2%.",
        A + "pvd_eval.py",
    ),
    "BPCS Steganalysis": R(
        "measured",
        "102 camera photos: none flagged; random data at full capacity found 12 of 12, at half capacity 0 of 12.",
        A + "bpcs_eval.py",
    ),
    "Text Steganography": R(
        "measured",
        "Each scheme checked against an independent encoder; no finding on 8,634 images. Encrypted payloads cannot be read.",
        A + "txt_eval.py",
    ),
    "Hidden Codes": R(
        "measured",
        "QR codes with 2 to 3 px modules in bit planes or alpha found in 40 of 40 photos; none of 426 other "
        "images gave a code. Low contrast codes in texture: 6 of 30.",
        A + "codes_eval.py",
    ),
    "Trained Steganalysis": R(
        "measured",
        "5% false alarms by design; LSB matching at 0.1 bits per value flagged in 100 of 102 full size photos, "
        "adaptive hiding in 512 px crops in 10 to 80 of 102. Knows decoded camera JPEGs only.",
        A + "ml/real_eval_summary.txt",
    ),
    # Hiding
    "Hide QR Code": R("hider", "Found by Hidden Codes in 30 of 30 photos per layout; EAN-13 needs 4 px bars.", A + "hide_eval.py"),
    "Hide LSB Message": R("hider", "LSB Extraction read 500 byte messages in all 18 layouts on 30 photos.", A + "hide_eval.py"),
    "Hide with Password": R("hider", "The right password read every message on 30 photos, a wrong one nothing."),
    "Hide Image in Image": R("hider"),
    "Faint Overlay": R("hider", "QR codes found by Hidden Codes in 4 of 31 photos at 2 levels, 18 of 31 at 6.", A + "faint.py"),
    "Hide in Text Field": R("hider", "Every scheme read back by Text Steganography in PNG and JPEG."),
    "Append Hidden File": R("hider", "Found by Hidden Data."),
    "Hide in JPEG Coefficients": R(
        "hider",
        "390 of 390 messages read back; JSteg flagged at 5% of capacity in 22 of 26 photos, F5 only from 25%.",
        A + "hj_eval.py",
    ),
    "Hide in Palette": R("hider", "Flagged at 25% of capacity in 14 to 31 of 31 photos depending on the order.", A + "pal_eval3.py"),
    "Adaptive Hiding (STC)": R(
        "hider",
        "LSB Steganalysis flags it in at most 2 of 31 photos; Trained Steganalysis in 10 to 80 of 102 crops.",
        A + "pa_eval.py",
    ),
    "Print Tracking Dots": R("hider", "Decoded in 12 of 12 simulated scans; save as PNG.", A + "dots_eval.py"),
    "Classic Embedders": R("hider", "Each read back by its Sherloq tool."),
}

DEFAULT = Reliability("unmeasured")


def get(tool: str) -> Reliability:
    return TOOLS.get(tool, DEFAULT)


@lru_cache(maxsize=1)
def benchmark() -> dict:
    """data/benchmark.json, or an empty dict before the first benchmark run."""
    try:
        return json.loads(BENCHMARK_FILE.read_text())
    except (OSError, ValueError):
        return {}


def _detector_line(det: dict) -> str:
    if det.get("answered") == 0:
        line = "no result on any image"
    else:
        line = f"pixel AUC {det['pixel_auc']:.2f}"
        if det.get("best_type"):
            line += f" (best {det['best_pixel_auc']:.2f} on {det['best_type'].replace('_', ' ')})"
        if det.get("image_auc") is not None:
            line += f", image AUC {det['image_auc']:.2f}"
        if det.get("answered") is not None and det["answered"] < 0.95:
            line += f", a result on {det['answered']:.0%} of the images"
    return f"{det['label']}: {line}" if det.get("label") else line


def benchmark_note(tool: str) -> str:
    """The forgery benchmark results of the detectors behind ``tool``, one sentence per run."""
    sentences = []
    for run in benchmark().get("runs", {}).values():
        parts = [
            _detector_line(det)
            for det in run["detectors"].values()
            if det["tool"] == tool and det.get("pixel_auc") is not None
        ]
        if parts:
            sentences.append(
                f"Forgery benchmark, {run['images']} images from {run['photos']} camera photos "
                f"{run['setup']} (AUC 0.5 is chance): {'; '.join(parts)}."
            )
    return " ".join(sentences)


def describe(tool: str) -> tuple[str, str]:
    """(label, text) for the tree tooltip, the status bar and the docs."""
    rel = get(tool)
    label, meaning, _ = KINDS[rel.kind]
    text = " ".join(p for p in (rel.note, benchmark_note(tool)) if p) or meaning + "."
    return label, text
