# Project Structure

Sherloq keeps the Qt application code in `gui/sherloq_app` and leaves large
runtime assets, bundled command line tools and research models in stable
top-level folders under `gui`.

```text
sherloq.py                  Compatibility launcher from the repository root
pyproject.toml              Dependencies, optional extras (noiseprint, ml, trufor, all, dev), ruff and pytest settings
.github/workflows/ci.yml    Ruff and the test suite on Ubuntu and Windows, core dependencies only
gui/
  sherloq_app/              Sherloq Qt application package
    main.py                 QApplication entry point and main window
    examine.py              Command line examination without the GUI
    paths.py                Centralized paths for icons, models and bundled tools
    optional.py             Optional modules, their extras and install hints
    core/                   Shared image-processing and utility helpers
      forensics.py          Tool algorithms shared by widgets and the benchmark
      prnu.py               Sensor noise fingerprints, PCE matching, localization
      prnu_cluster.py       Blind grouping of images by source camera
      geometry.py           Shadow and vanishing point consistency checks
      sun.py                Solar position and EXIF time/place versus shadows
      region_test.py        Location p values for a suspected region
      detectability.py      Blind spot maps from planted synthetic edits
      calibration.py        Conformal p values against clean reference photos
      history.py            Processing history: grids, qualities, resampling, metadata
      jpeg.py               JPEG tables and quality estimation
      encoder.py            JPEG marker parser and encoder signature library
      dq.py                 Double quantization: first JPEG quality and a block map
      illuminant.py         Local light colour estimates (grey pixels, gray edge)
      hotpixels.py          Dead and hot pixel detection, repair and camera matching
      resampling.py         Popescu and Farid resampling probability maps (vectorized EM)
      chromatic.py          Lateral chromatic aberration: block shifts and radial lens model
      cfa.py                Demosaicing (Bayer CFA) traces per block
      spectrum.py           Periodic peaks in the noise residual spectrum
      dimples.py            JPEG dimples: the camera encoder's corner artifact and where it is missing
      jpeg_grid.py          Local JPEG grid origin from DCT zeros (ZERO) with an a contrario test
      jpeg_compat.py        Earlier JPEG of lossless files: quantization table and incompatible blocks
      copymove.py           Dense copy-move: Zernike disks, PatchMatch and affine field fitting
      glyphs.py             Glyph clones: characters copied within a scanned or photographed page
      textlines.py          Text line consistency: baseline, tilt, ink and sharpness of each word
      halftone.py           Halftone screen consistency in scans of printed matter
      nlf.py                Noise level function: block noise against the image's noise versus brightness curve
      lighting.py           Light direction from the shading along traced object outlines
      heights.py            Single view metrology: object heights from the horizon and vertical vanishing point
      intrinsics.py         Focal length and optical centre from orthogonal vanishing points
      plane.py              Plane rectification, measurements and rectangle checks from one rectangle
      distortion.py         Lens distortion (division model) per straight edge and their consistency
      provenance.py         Donor search: RootSIFT matching of a region against a folder of photos
      eyes.py               Light direction from the specular highlights on the eyes
      signatures.py         File signatures, text and entropy checks for hidden data
      stego_file.py         Hidden data in the container: appended files, chunks, segments, hidden rows
      stego_visual.py       Hidden content in the pixels: random colour maps, transparency, palettes
      stego_lsb.py          LSB steganalysis: chi square, RS and sample pair analysis
      stego_extract.py      LSB message extraction over every common layout
      stego_jpeg.py         JPEG steganalysis: coefficient recovery, JSteg chi square, F5 calibration, OutGuess blockiness
      stego_palette.py      Palette steganalysis: position LSB tests in three palette orders, palette checks
      trackdots.py          Printer tracking dots: yellow dot lattice, folded tile, DocuColor decoding
      invisible_wm.py       Invisible watermark: invisible-watermark dwtDct votes, known generator messages, crop search
      stego_pvd.py          PVD steganalysis: pair difference histogram steps, embedded share, message read out
      stego_bpcs.py         BPCS steganalysis: emptied complexity band above alpha0 per bit plane, block read out
      stego_text.py         Text steganography: tag characters, variation selectors, zero width, SNOW, homoglyphs
      hidden_codes.py       Hidden codes: QR and barcodes in bit planes, alpha, palette parity, contrast residual
      hide.py               Hiding: codes in bit planes, LSB layouts, password scattering, image in image, text fields, appended files
      hide_jpeg.py          Hiding in JPEG coefficients: JSteg, F5 (matrix encoding, shrinkage), OutGuess (histogram corrections)
      hide_adaptive.py      Content adaptive hiding: HILL costs and syndrome trellis codes
      jpeg_codec.py         Baseline JPEG read and write at the level of the quantized DCT coefficients
      c2pa.py               C2PA Content Credentials in JPEG, PNG, WebP, TIFF: JUMBF, CBOR, data hash, COSE signature
      dwt.py                2D wavelet transforms on all cores (same results as PyWavelets)
      metadata.py           EXIF preview extraction and comparison
      claims.py             Claims versus evidence report
      daylight.py           Scene light from the exposure settings against the sun elevation at the claimed time and place
      xmp_history.py        XMP edit history: saves and changed parts, document ancestors, retouch areas, IPTC source type
      gen_metadata.py       Generator metadata: A1111, ComfyUI, InvokeAI, NovelAI, Midjourney recipes, stealth pnginfo
      embedded.py           Embedded previews, MPF images, depth maps, motion photo clips, appended media; compared with the main picture
      identifiers.py        Serial numbers, counters, owner and document IDs; links and counter order across a folder
      stego_ml.py           Trained steganalysis: SPAM and colour residual features, FLD ensemble
      blur.py               Blur and sharpness: edge re-blur ratio blur width, unsharp mask rims, cell deviation maps
    bench/                  Forgery generator and benchmark (python -m gui.sherloq_app.bench)
    ui/                     Reusable Qt widgets, viewers and tool tree
      registry.py           Every tool as one ToolSpec: tree, loader and Hide menu read it
      mplimage.py           Large images on matplotlib axes (visible region only)
    tools/                  Feature widgets grouped by toolbox category
      general/
      metadata/             Header, EXIF, thumbnail, geolocation, XMP edit history, generator metadata, embedded media, device identifiers
      inspection/
      detail/
      colors/
      noise/
      jpeg/
      tampering/
      various/
      evidence/             Statistical tools that turn tool output into p values
      stego/                Steganography: hidden data, hidden content, LSB, JPEG and palette steganalysis, printer tracking dots, invisible watermark, PVD and BPCS
      hiding/               Hiding (also the Hide menu): tools that hide data in the image, each verified by its detector
  icons/                    Qt icons and static image assets
  models/                   Lightweight bundled ML models
  noiseprint/               Bundled Noiseprint implementation and weights
  pyexiftool/               Bundled PyExifTool and ExifTool binaries
  butteraugli/              Bundled Butteraugli helper
  ssimulacra/               Bundled SSIMULACRA helper
  TruFor_main/              Optional TruFor checkout and weights
tests/                      pytest suite (python -m pytest tests)
```

Prefer absolute package imports rooted at `gui.sherloq_app` for Sherloq code.
Paths to files under `gui` should go through `gui.sherloq_app.paths` instead of
depending on the current working directory.
