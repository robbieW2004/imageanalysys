<p align="center">
  <img src="logo/sherloq.png" width="600px" alt="Sherloq" />
  <br><b>An open source digital image forensic toolset</b>
</p>

# Introduction
"*Forensic Image Analysis is the application of image science and domain expertise to interpret the content of an image and/or the image itself in legal matters. Major subdisciplines of Forensic Image Analysis with law enforcement applications include: Photogrammetry, Photographic Comparison, Content Analysis, and Image Authentication.*" (Scientific Working Group on Imaging Technologies)

**Sherloq** is a personal research project about implementing a fully integrated environment for digital image forensics. It is not meant as an automatic tool that decide if an image is forged or not (that tool probably will never exist...), but as a companion in experimenting with various algorithms found in the latest research papers and workshops.

While many commercial solutions have high retail prices and often reserved to law enforcement and government agencies only, this toolset aims to be a both an extensible framework and a starting point for anyone interested in making experiments in this particular application of digital signal processing.

I strongly believe that *security-by-obscurity* is the wrong way to offer any kind of forensic service (i.e. "Using this proprietary software I guarantee you that this photo *is* pristine... and you have to trust me!"). Following the open-source philosophy, everyone should be able to try various techniques on their own, gain knowledge and share it to the community... even better if they contribute with code improvements! :)

- [History](#history)
- [Features](#features)
- [Screenshots](#screenshots)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Updates](#updates)
- [References](#references)

# History
The first version was written in 2015 using C++11 to build a command line utility with many options, but soon it turned to be too cumbersome and not much interactive. That version could be compiled with CMake after installing OpenCV, Boost and AlgLib libraries. This first proof of concept offered about 80% of planned features (see below for the full list).

While also including novel algorithms, the 2017 version mainly added a Qt-based multi-window GUI to provide a better user experience. Multiple analyses could be shown on screen and a fast zoom/scroll  viewer was implemented for easier image navigation. That project could be compiled with Qt Creator with Qt 5 and OpenCV 3 and covered about 70% of planned features.

Fast-forward to 2020 when I decided to port everything in Python (PySide2 + Matplotlib + OpenCV) for easier development and deployment. While this iteration is just begun and I have yet to port all the previous code on the new platform, I think this will be the final "form" of the project (as long as someone does not volunteer up to develop a nice web application!).

I'm happy to share my code and get in contact with anyone interested to improve or test it, but please keep in mind that this repository is *not* intended for distributing a final product, my aim is just to publicly track development of an *unpretentious educational tool*, so expect bugs, unpolished code and missing features! ;)

# Features
This list contains the functions that the toolkit will (hopefully) provide once beta stage is reached (**NOTE:** functions displayed in _italics_ inside the program are not yet implemented!).

## Interface
- Modern Qt-based GUI with multiple tool window management
- Support for many formats (JPEG, PNG, TIFF, BMP, WebP, PGM, PFM, GIF)
- Highly responsive image viewer with real-time pan and zoom
- Many state-of-the-art algorithms to try out interactively
- A reliability label on every tool (coloured dot, tooltip and status bar): what it was measured to find, how well, and where the numbers come from
- Export both visual and textual results of the analysis
- Extensive online help with explanations and tutorials

## Tools

Every tool, grouped as in the tool tree. [docs/tools.md](docs/tools.md) describes how each one works; [docs/capabilities.md](docs/capabilities.md) says what each one was measured to find, with the numbers and their source, using the same labels as the coloured dots in the tool tree.

<!-- tools:start -->
- [**General**](docs/tools.md#general): Original Image, File Digest, Hex Editor, Similarity Search, Donor Search
- [**Metadata**](docs/tools.md#metadata): Header Structure, EXIF Full Dump, Thumbnail Analysis, Geolocation data, XMP Edit History, Generator Metadata, Embedded Media, Device Identifiers
- [**Inspection**](docs/tools.md#inspection): Enhancing Magnifier, Channel Histogram, Global Adjustments, Reference Comparison
- [**Detail**](docs/tools.md#detail): Luminance Gradient, Echo Edge Filter, Wavelet Threshold, Frequency Split
- [**Colors**](docs/tools.md#colors): RGB/HSV Plots, Space Conversion, PCA Projection, Pixel Statistics
- [**Noise**](docs/tools.md#noise): Signal Separation, Min/Max Deviation, Bit Plane Values, Wavelet Blocking, PRNU Identification, Noise Level Function
- [**JPEG**](docs/tools.md#jpeg): Quality Estimation, Error Level Analysis, Multiple Compression, JPEG Ghost Maps, JPEG Grid Map, JPEG Compatibility
- [**Tampering**](docs/tools.md#tampering): Contrast Enhancement, Copy-Move Forgery, Composite Splicing, Image Resampling, Dense Copy-Move, Glyph Clones, Text Lines, Halftone Screen
- [**AI Solutions**](docs/tools.md#ai-solutions): TruFor
- [**Various**](docs/tools.md#various): Median Filtering, Illuminant Map, Dead/Hot Pixels, Stereogram Decoder, Shadows & Perspective, CFA Traces, Chromatic Aberration, Spectral Fingerprint, JPEG Dimples, Light Direction, Object Heights, Eye Highlights, Plane Rectification, Lens Distortion, Blur & Sharpness
- [**Evidence**](docs/tools.md#evidence): Region Test, Blind Spots, Calibrated Scores, Processing History, Encoder Signature, Claims vs Evidence, Content Credentials
- [**Steganography**](docs/tools.md#steganography): Hidden Data, Hidden Content, LSB Steganalysis, LSB Extraction, JPEG Steganalysis, Palette Steganalysis, Printer Tracking Dots, Invisible Watermark, PVD Steganalysis, BPCS Steganalysis, Text Steganography, Hidden Codes, Trained Steganalysis
- [**Hiding**](docs/tools.md#hiding): Hide QR Code, Hide LSB Message, Hide with Password, Hide Image in Image, Faint Overlay, Hide in Text Field, Append Hidden File, Classic Embedders, Hide in JPEG Coefficients, Hide in Palette, Print Tracking Dots, Adaptive Hiding (STC)
<!-- tools:end -->

# Screenshots
<p align="center">
  <img src="screenshots/0_general.png" alt="General"/>
  <br><b>General</b>: Original Image, Hex Editor, File Digest, Similarity Search
</p>

<p align="center">
  <img src="screenshots/1_metadata.png" alt="Metadata"/>
  <br><b>Metadata</b>: EXIF Full Dump, Header Structure
</p>

<p align="center">
  <img src="screenshots/2_inspection.png" alt="Inspection"/>
  <br><b>Inspection</b>: Enhancing Magnifier, Channel Histogram, Reference Comparison
</p>

<p align="center">
  <img src="screenshots/3_detail.png" alt="Detail"/>
  <br><b>Detail</b>: Luminance Gradient, Echo Edge Filter, Wavelet Threshold, Frequency Split
</p>

<p align="center">
  <img src="screenshots/4_colors.png" alt="Colors"/>
  <br><b>Colors</b>: RGB/HSV Plots, Space Conversion, PCA Projection, Pixel Statistics 
</p>

<p align="center">
  <img src="screenshots/5_noise.png" alt="Noise"/>
  <br><b>Noise</b>: Signal Separation, Min/Max Deviation, Bit Plane Values
</p>

<p align="center">
  <img src="screenshots/6_jpeg.png" alt="JPEG"/>
  <br><b>JPEG</b>: Quality Estimation, Error Level Analysis 
</p>

<p align="center">
  <img src="screenshots/7_tampering.png" alt="Tampering"/>
  <br><b>Tampering</b>: Contrast Enhancement, Copy/Move Forgery, Composite Splicing, Median Filtering
</p>

# Installation

## [1/4] Download source code

Clone the current repository into a local folder and change current directory to it.

## [2/4] Create virtual environment

Sherloq runs on Python 3.12, 3.13 and 3.14 (3.13 is the default). The current NumPy, SciPy, PyWavelets and XGBoost releases no longer support 3.11. The recommended setup uses [uv](https://docs.astral.sh/uv/) because it provides the same workflow on Linux, macOS and Windows, can install Python when needed, and keeps the project environment in the local `.venv` folder.

Install `uv` following the [official installation guide](https://docs.astral.sh/uv/getting-started/installation/), then create the environment from the Sherloq root folder:

```console
$ uv venv --python 3.13
```

The repository also includes a `.python-version` file, so future `uv` commands use Python 3.13 by default. Plain `pip` ignores that file and uses whichever Python is active; any version from 3.12 to 3.14 works.

The pinned releases (OpenCV 5.1, PySide6 6.12, PyTorch 2.15, Pillow 13, NumPy 2.5) ship wheels for Windows 10/11 (64 bit), Linux with glibc 2.34 or newer (Ubuntu 22.04, Debian 12, Fedora 35 and later) and macOS 15 or newer on Apple silicon. PyTorch no longer publishes wheels for Intel Macs.

## [3/4] Install dependencies

```console
$ uv pip install -e .
```

This installs the core dependencies from `pyproject.toml` (the same list as `gui/requirements.txt`). Every tool works with them except three, which need an optional extra:

| Extra | Tools | Installs |
|---|---|---|
| `noiseprint` | Composite Splicing, the Noiseprint option of Calibrated Scores, Blind Spots and Region Test | PyTorch |
| `ml` | Median Filtering and its detector option | XGBoost |
| `trufor` | TruFor (also needs the TruFor folder, see the tool) | PyTorch, timm, tqdm, yacs |
| `all` | all of the above | |

```console
$ uv pip install -e ".[all]"
```

A tool whose extra is missing opens with the install command instead of failing, and its detector option is greyed out. On Linux the default PyTorch wheel also downloads several GB of CUDA libraries; if you have no NVIDIA GPU, install the CPU build before the extra:

```console
$ uv pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## [4/4] Launch program

Sherloq can be launched from the repository root. The application package resolves icons, models and bundled tools through centralized project paths.

#### Linux/macOS

```console
$ source .venv/bin/activate
$ python -m gui.sherloq_app
```

#### Windows PowerShell

```console
> .venv\Scripts\Activate.ps1
> python -m gui.sherloq_app
```

On Windows no extra system libraries are needed: the file type check uses libmagic when present and otherwise its own signature table, and ExifTool is bundled. If a tool's library fails to load (for example a PyTorch DLL error), Sherloq still starts and only that tool reports the error.

Tools load when first opened, so the window appears in well under a second. On a 12 MP photo most tools open in under a second; the ones that take longer are Composite Splicing (the Noiseprint network: about a minute and a half on a 4 core CPU, seconds on a GPU; it runs in the background and uses a CUDA or Apple GPU when your PyTorch build has one) and Median Filtering (about 6 seconds; it also runs in the background, shows its progress on the Process button and can be cancelled there). A 48 MP photo takes about four times as long; opening every tool on one in turn peaks at about 5.3 GB of memory for the whole program.

You can also use the repository-root compatibility launcher:

```console
$ python sherloq.py
```

NOTE for Linux users: if this error is displayed:
```
qt.qpa.plugin: From 6.5.0, xcb-cursor0 or libxcb-cursor0 is needed to load the Qt xcb platform plugin.
qt.qpa.plugin: Could not load the Qt platform plugin "xcb" in "" even though it was found.
This application failed to start because no Qt platform plugin could be initialized. Reinstalling the application may fix this problem.
```
Run this command from the terminal: `sudo apt install -y libxcb-cursor-dev` 

## Running tests

```console
$ uv pip install -e ".[dev]"
$ python -m pytest tests
$ ruff check .
```

Tests that need an optional extra skip when it is missing.

# Benchmarking the tools

Sherloq can measure how well its own tools find edits. The benchmark makes forgeries with exact ground truth masks from your own clean photos (splicing, copy-move, resampling, median filtering, contrast, added noise, recolouring under another light, local blur, local sharpening, double JPEG), runs the tools on them with their default settings, and reports pixel level AUC, best F1 and image level AUC per forgery type and per final JPEG quality.

```console
$ python -m gui.sherloq_app.bench generate path/to/clean_photos bench_data
$ python -m gui.sherloq_app.bench run bench_data
$ python -m gui.sherloq_app.bench list
```

`run` writes `bench_data/results/results.csv` and `summary.md`; add `--detectors ela,noiseprint` to test a subset and `--save-maps` to keep every score map. Use photos straight from a camera: images that were already edited or recompressed make the "pristine" baseline less clean.

The same calibration runs from the command line:

```bash
python -m gui.sherloq_app.bench calibrate path/to/clean_photos questioned.jpg
```

# Examining files without the GUI

The checks that need no input (processing history, claims vs evidence, encoder signature, double compression, isolated pixels) run in batch:

```bash
python -m gui.sherloq_app.examine photos/*.jpg
```

```bash
python -m gui.sherloq_app.examine photos/*.jpg --html report.html
```

`--json` prints machine readable results. The exit status is 2 when any file shows an inconsistency between its metadata claims and its content.

# Project Structure

The Python Qt application now lives in the importable `gui/sherloq_app` package:

- `main.py`: Qt application entry point and main window.
- `examine.py`: command line examination of files without the GUI.
- `bench/`: forgery generator, benchmark runner and calibration command line.
- `core/`: shared image-processing helpers such as JPEG utilities and file loading.
- `ui/`: reusable Qt widgets, viewers, tables and the tool tree.
- `ui/registry.py`: every tool as one `ToolSpec` (group, name, tooltip, module, widget class, inputs). The tool tree, the loader and the Hide menu read it, so adding a tool means writing its widget and appending one entry.
- `tools/`: analysis widgets grouped by toolbox category (`general`, `metadata`, `inspection`, `detail`, `colors`, `noise`, `jpeg`, `tampering`, `various`).
- `paths.py`: centralized access to icons, models and bundled native helpers so code no longer depends on launching from `gui`.

Large bundled assets and third-party research components remain under `gui/icons`, `gui/models`, `gui/noiseprint`, `gui/pyexiftool`, `gui/butteraugli`, `gui/ssimulacra` and optional `gui/TruFor_main`.

See [docs/project-structure.md](docs/project-structure.md) for a contributor-oriented map.

# Updates
When a new version is released, update the local working copy with Git or by downloading the latest source, then refresh the environment from the Sherloq root folder:

```console
$ uv pip install --upgrade -e ".[all]"
```

Leave out `[all]` (or name only the extras you use) if you installed the core set.

# Recommended Resources for Getting Started
- Paper with practical examples and thoughtful analysis for techniques that have since been implemented in Sherloq: "A Picture's Worth: Digital Image Analysis and Forensics" ([Neal Krawetz](https://www.hackerfactor.com/)) [[paper](http://blackhat.com/presentations/bh-dc-08/Krawetz/Whitepaper/bh-dc-08-krawetz-WP.pdf)]
- Thesis with practical examples and thoughtful analysis for using the "JPEG Ghosts", "Image Resampling" and "Noise Wavelet Blocking" tools implemented in Sherloq. This work also offers insights towards the use and reliability of AI driven approaches in Digital Image Forensics. ([UHstudent](https://github.com/UHstudent)) [[paper](https://github.com/UHstudent/digital_image_forensics_thesis/blob/main/Thesis%20text_Digital%20Image%20Forensics-A%20Comparative%20Study%20between%20AI%20and%20traditional%20approaches.pdf)]

# References

The papers and code behind the tools, and further reading: [docs/references.md](docs/references.md).
