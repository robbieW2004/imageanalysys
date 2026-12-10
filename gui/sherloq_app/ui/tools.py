from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QTreeWidget, QTreeWidgetItem, QWidget

from gui.sherloq_app.core.utility import modify_font
from gui.sherloq_app.ui.icons import themed_icon


_RUNNING: set = set()


def keep_alive(thread):
    """Hold a reference to a running QThread until it finishes.

    A tool window can be closed while its worker still runs; if the last
    Python reference goes with the window, Qt destroys a running thread and
    aborts the whole program."""
    _RUNNING.add(thread)
    thread.finished.connect(lambda t=thread: _RUNNING.discard(t))
    return thread


def wait_for_workers(timeout_ms: int = 20000) -> bool:
    """Ask running workers to stop and wait for them; False if some are still running."""
    for t in list(_RUNNING):
        t.requestInterruption()
    ok = True
    for t in list(_RUNNING):
        if t.isRunning() and not t.wait(timeout_ms):
            ok = False
    return ok


class ToolWidget(QWidget):
    info_message = Signal(str)

    def __init__(self, parent=None):
        super(ToolWidget, self).__init__(parent)


class ToolTree(QTreeWidget):
    def __init__(self, parent=None):
        super(ToolTree, self).__init__(parent)
        group_names = []
        tool_names = []
        tool_infos = []
        tool_progress = []  # 0 = to-do, 1 = debug, 2 = working, 3 = complete

        # [0]
        group_names.append(self.tr("[General]"))
        tool_names.append(
            [
                self.tr("Original Image"),
                self.tr("File Digest"),
                self.tr("Hex Editor"),
                self.tr("Similarity Search"),
                self.tr("Donor Search"),
            ]
        )
        tool_infos.append(
            [
                self.tr("Display the unaltered reference image for visual inspection"),
                self.tr(
                    "Retrieve physical file information, crypto and perceptual hashes"
                ),
                self.tr(
                    "Open an external hexadecimal editor to show and edit raw bytes"
                ),
                self.tr(
                    "Browse online search services to find visually similar images"
                ),
                self.tr("Find the photo in a folder that a region was pasted from, where it sits there and how it was scaled and turned"),
            ]
        )
        tool_progress.extend([3, 3, 2, 2, 3])

        # [1]
        group_names.append(self.tr("[Metadata]"))
        tool_names.append(
            [
                self.tr("Header Structure"),
                self.tr("EXIF Full Dump"),
                self.tr("Thumbnail Analysis"),
                self.tr("Geolocation data"),
                self.tr("XMP Edit History"),
                self.tr("Generator Metadata"),
                self.tr("Embedded Media"),
                self.tr("Device Identifiers"),
            ]
        )
        tool_infos.append(
            [
                self.tr(
                    "Dump the file header structure and display an interactive view"
                ),
                self.tr(
                    "Scan through file metadata and gather all available information"
                ),
                self.tr(
                    "Extract optional embedded thumbnail and compare with original"
                ),
                self.tr(
                    "Retrieve optional geolocation data and show it on a world map"
                ),
                self.tr(
                    "Read the editing record in the XMP metadata: saves and what they changed, pasted documents, "
                    "retouched areas, AI source type and disagreements with the EXIF"
                ),
                self.tr(
                    "Read the generation recipe stored by AI image tools (AUTOMATIC1111, ComfyUI, InvokeAI, NovelAI, "
                    "Midjourney), also when hidden in the alpha or colour bits: prompt, seed, models, source images, "
                    "inpainting and face swaps"
                ),
                self.tr(
                    "Every picture, depth map and video clip stored in the file (thumbnails, previews, MPF images, "
                    "portrait originals, motion photo clips, Samsung and Photoshop data), each compared with the main "
                    "picture: an untouched preview shows what a crop or retouch removed"
                ),
                self.tr(
                    "Serial numbers of body, lens and accessories, shutter and file counters, owner and document IDs; "
                    "links the pictures of a folder that share them and checks that counters follow capture times"
                ),
            ]
        )
        tool_progress.extend([3, 3, 3, 2, 3, 3, 3, 3])

        # [2]
        group_names.append(self.tr("[Inspection]"))
        tool_names.append(
            [
                self.tr("Enhancing Magnifier"),
                self.tr("Channel Histogram"),
                self.tr("Global Adjustments"),
                self.tr("Reference Comparison"),
            ]
        )
        tool_infos.append(
            [
                self.tr(
                    "Magnifying glass with enhancements for better identifying forgeries"
                ),
                self.tr(
                    "Display single color channels or RGB composite interactive histogram"
                ),
                self.tr(
                    "Apply standard image adjustments (brightness, hue, saturation, ...)"
                ),
                self.tr(
                    "Open a synchronized double view for comparison with another picture"
                ),
            ]
        )
        tool_progress.extend([3, 3, 3, 3])

        # [3]
        group_names.append(self.tr("[Detail]"))
        tool_names.append(
            [
                self.tr("Luminance Gradient"),
                self.tr("Echo Edge Filter"),
                self.tr("Wavelet Threshold"),
                self.tr("Frequency Split"),
            ]
        )
        tool_infos.append(
            [
                self.tr(
                    "Analyze horizontal/vertical brightness variations across the image"
                ),
                self.tr(
                    "Use derivative filters to reveal artificial out-of-focus regions"
                ),
                self.tr(
                    "Reconstruct image with different wavelet coefficient thresholds"
                ),
                self.tr(
                    "Divide image luminance into high and low frequency components"
                ),
            ]
        )
        tool_progress.extend([3, 3, 3, 3])

        # [4]
        group_names.append(self.tr("[Colors]"))
        tool_names.append(
            [
                self.tr("RGB/HSV Plots"),
                self.tr("Space Conversion"),
                self.tr("PCA Projection"),
                self.tr("Pixel Statistics"),
            ]
        )
        tool_infos.append(
            [
                self.tr(
                    "Display interactive 2D and 3D plots of RGB and HSV pixel values"
                ),
                self.tr("Convert RGB channels into HSV/YCbCr/Lab/Luv/CMYK/Gray spaces"),
                self.tr("Use color PCA to project pixel onto most salient components"),
                self.tr("Compute minimum/maximum/average RGB values for every pixel"),
            ]
        )
        tool_progress.extend([3, 3, 3, 3])

        # [5]
        group_names.append(self.tr("[Noise]"))
        tool_names.append(
            [
                self.tr("Signal Separation"),
                self.tr("Min/Max Deviation"),
                self.tr("Bit Plane Values"),
                self.tr("Wavelet Blocking"),
                self.tr("PRNU Identification"),
                self.tr("Noise Level Function"),
            ]
        )
        tool_infos.append(
            [
                self.tr(
                    "Estimate and extract different kind of image noise components"
                ),
                self.tr(
                    "Highlight pixels deviating from block-based min/max statistics"
                ),
                self.tr(
                    "Show individual bit planes to find inconsistent noise patterns"
                ),
                self.tr("Noise estimation based on high pass wavelet coefficients & grid blocking"),
                self.tr("Exploit sensor pattern noise introduced by different cameras"),
                self.tr("Compare each block's noise with the image's own noise against brightness curve: too clean or too noisy regions stand out"),
            ]
        )
        tool_progress.extend([3, 3, 3, 2, 1, 2])

        # [6]
        group_names.append(self.tr("[JPEG]"))
        tool_names.append(
            [
                self.tr("Quality Estimation"),
                self.tr("Error Level Analysis"),
                self.tr("Multiple Compression"),
                self.tr("JPEG Ghost Maps"),
                self.tr("JPEG Grid Map"),
                self.tr("JPEG Compatibility"),
            ]
        )
        tool_infos.append(
            [
                self.tr(
                    "Extract quantization tables and estimate last saved JPEG quality"
                ),
                self.tr(
                    "Show pixel-wise differences against a fixed compression level"
                ),
                self.tr("Detect aligned double JPEG compression, its first quality and the blocks without it"),
                self.tr(
                    "Highlight traces of different compressions in difference images"
                ),
                self.tr("Find the 8 x 8 grid of every region from its DCT zeros: missing or shifted grids mark pasted content"),
                self.tr("For PNG/TIFF files that were once JPEG: recover the old quantization table and mark blocks edited since"),
            ]
        )
        tool_progress.extend([3, 3, 3, 2, 3, 3])

        # [7]
        group_names.append(self.tr("[Tampering]"))
        tool_names.append(
            [
                self.tr("Contrast Enhancement"),
                self.tr("Copy-Move Forgery"),
                self.tr("Composite Splicing"),
                self.tr("Image Resampling"),
                self.tr("Dense Copy-Move"),
                self.tr("Glyph Clones"),
                self.tr("Text Lines"),
                self.tr("Halftone Screen"),
            ]
        )
        tool_infos.append(
            [
                self.tr("Analyze color distributions to detect contrast enhancements"),
                self.tr("Use invariant feature descriptors to detect cloned regions"),
                self.tr("Noiseprint: map regions whose camera model fingerprint differs from the rest (CNN, slow on CPU)"),
                self.tr(
                    "Estimate 2D pixel interpolation for detecting resampling traces"
                ),
                self.tr("Match every pixel (rotation invariant disks) to find small, smooth or rotated clones and object removal"),
                self.tr("Find characters copied within a scanned or photographed document (edited figures on invoices, statements)"),
                self.tr("Find words on a document that sit off their baseline, are tilted, or differ in ink darkness or sharpness"),
                self.tr("In a scan of printed matter, find regions without the print's dot screen or with another one"),
            ]
        )
        tool_progress.extend([3, 2, 3, 2, 3, 3, 3, 3])


        # [8]
        group_names.append(self.tr("[AI Solutions]"))
        tool_names.append(
            [
                self.tr("TruFor"),
            ]
        )
        tool_infos.append(
            [
                self.tr("TruFor: Leveraging all-round clues for trustworthy image forgery detection and localization"),
                
            ]
        )
        tool_progress.extend([2])


        # [9]
        group_names.append(self.tr("[Various]"))
        tool_names.append(
            [
                self.tr("Median Filtering"),
                self.tr("Illuminant Map"),
                self.tr("Dead/Hot Pixels"),
                self.tr("Stereogram Decoder"),
                self.tr("Shadows & Perspective"),
                self.tr("CFA Traces"),
                self.tr("Chromatic Aberration"),
                self.tr("Spectral Fingerprint"),
                self.tr("JPEG Dimples"),
                self.tr("Light Direction"),
                self.tr("Object Heights"),
                self.tr("Eye Highlights"),
                self.tr("Plane Rectification"),
                self.tr("Lens Distortion"),
                self.tr("Blur & Sharpness"),
            ]
        )
        tool_infos.append(
            [
                self.tr("Detect nonlinear processing traces left by median filtering"),
                self.tr("Map the light colour cell by cell to find objects lit by other light"),
                self.tr("Find and repair isolated sensor defects and test whether another photo shares them"),
                self.tr(
                    "Decode 3D images concealed inside crossed-eye autostereograms"
                ),
                self.tr(
                    "Check that cast shadows share one light source, reflections one mirror and parallel edges one vanishing point; perpendicular edge sets give the focal length and optical centre (crops)"
                ),
                self.tr("Find regions without the camera's demosaicing (Bayer interpolation) pattern"),
                self.tr("Check that the colour fringes of every region agree with one lens"),
                self.tr("Find periodic noise patterns left by image generators and upscaling"),
                self.tr("Find regions without the corner pixel that camera JPEG encoders leave in every block"),
                self.tr("Trace object outlines: the shading along each gives the light direction, objects lit from elsewhere stand out"),
                self.tr("Measure heights of people and objects on the ground from the horizon: wrongly scaled insertions stand out"),
                self.tr("Mark iris edges and their light reflections: the 3D light direction of each eye, pasted faces disagree"),
                self.tr("Straight-on view and real measurements of a plane from one rectangle of known size; pasted text and signs off its perspective stand out"),
                self.tr("Edges straight in the world must all straighten with one lens distortion; a pasted edge bent for another place stands out"),
                self.tr("Measure the blur width and sharpening halos of every edge: pasted objects with other focus and hand blurred or sharpened regions stand out"),
            ]
        )
        tool_progress.extend([2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3])

        # [10]
        group_names.append(self.tr("[Evidence]"))
        tool_names.append(
            [
                self.tr("Region Test"),
                self.tr("Blind Spots"),
                self.tr("Calibrated Scores"),
                self.tr("Processing History"),
                self.tr("Encoder Signature"),
                self.tr("Claims vs Evidence"),
                self.tr("Content Credentials"),
            ]
        )
        tool_infos.append(
            [
                self.tr("Test whether a region you outline scores higher than the rest of the image"),
                self.tr("Map where each tool could have caught an edit, so clean areas can be trusted"),
                self.tr("Turn tool scores into p values against clean photos from the same camera or app"),
                self.tr("Reconstruct compression, cropping and resizing steps as a timeline"),
                self.tr("Identify the software that wrote the JPEG last from its encoder choices"),
                self.tr("Line up what the metadata claims against what the file shows"),
                self.tr("Read the C2PA manifest and check the file still matches what was signed"),
            ]
        )
        tool_progress.extend([3, 3, 3, 3, 3, 3, 3])

        # [11]
        group_names.append(self.tr("[Steganography]"))
        tool_names.append(
            [
                self.tr("Hidden Data"),
                self.tr("Hidden Content"),
                self.tr("LSB Steganalysis"),
                self.tr("LSB Extraction"),
                self.tr("JPEG Steganalysis"),
                self.tr("Palette Steganalysis"),
                self.tr("Printer Tracking Dots"),
                self.tr("Invisible Watermark"),
                self.tr("PVD Steganalysis"),
                self.tr("BPCS Steganalysis"),
                self.tr("Text Steganography"),
                self.tr("Hidden Codes"),
                self.tr("Trained Steganalysis"),
            ]
        )
        tool_infos.append(
            [
                self.tr("Find files, text and data hidden in the file structure, outside the image"),
                self.tr("Reveal content stored in the pixels but invisible: faint marks, transparent areas, palettes"),
                self.tr("Estimate how much of the pixels' lowest bits carry a hidden message"),
                self.tr("Read messages and files out of the pixels' lowest bits"),
                self.tr("Detect messages hidden in JPEG coefficients (JSteg and F5 style)"),
                self.tr("GIF and 8 bit PNG: messages in the palette positions (EzStego style), the palette order and unused entries"),
                self.tr("Scans of colour laser prints: find the hidden yellow dot code and decode the Xerox DocuColor pattern"),
                self.tr("Read the invisible DWT DCT watermark Stable Diffusion tools embed and name the generator"),
                self.tr("Detect and read messages hidden by pixel value differencing (Wu and Tsai PVD)"),
                self.tr("Detect and read data hidden in the noisy blocks of every bit plane (BPCS)"),
                self.tr("Find and decode text hidden in the file's text fields: invisible Unicode, zero width encoders, whitespace, homoglyphs"),
                self.tr("Find and decode QR codes and barcodes hidden in bit planes, alpha, palette parity or low contrast"),
                self.tr("Machine learned detector for LSB matching and content adaptive hiding, which leave no simple statistical trace"),
            ]
        )
        tool_progress.extend([3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3])

        # [12]
        group_names.append(self.tr("[Hiding]"))
        tool_names.append(
            [
                self.tr("Hide QR Code"),
                self.tr("Hide LSB Message"),
                self.tr("Hide with Password"),
                self.tr("Hide Image in Image"),
                self.tr("Faint Overlay"),
                self.tr("Hide in Text Field"),
                self.tr("Append Hidden File"),
                self.tr("Classic Embedders"),
                self.tr("Hide in JPEG Coefficients"),
                self.tr("Hide in Palette"),
                self.tr("Print Tracking Dots"),
                self.tr("Adaptive Hiding (STC)"),
            ]
        )
        tool_infos.append(
            [
                self.tr("Write a QR code or EAN-13 barcode into one bit plane of a channel or the alpha channel"),
                self.tr("Write a message or file into the lowest bits, in any channel order and bit layout, by replacement or LSB matching"),
                self.tr("Scatter a message over pixels chosen by a password; only the password reads it back"),
                self.tr("Hide a picture in the top bits of another picture's low bits"),
                self.tr("Add text or a QR code at a contrast too low to see, where a contrast stretch reveals it"),
                self.tr("Hide a message in the file's text with invisible Unicode, zero width characters, whitespace or homoglyphs"),
                self.tr("Append a file or a ZIP archive after the end of the image, where viewers ignore it"),
                self.tr("Pixel value differencing, BPCS, stealth pnginfo and the dwtDct invisible watermark"),
                self.tr("Write a JPEG whose DCT coefficients hold a message, the JSteg, F5 or OutGuess way"),
                self.tr("EzStego: a message in the pixels' positions in a sorted palette (8 bit PNG)"),
                self.tr("Print a Xerox DocuColor date, time and serial number code as faint yellow dots"),
                self.tr("Content adaptive plus or minus one embedding with HILL costs and syndrome trellis codes"),
            ]
        )
        tool_progress.extend([3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3])

        count = 0
        for i, group in enumerate(group_names):
            group_item = QTreeWidgetItem()
            group_item.setText(0, group)
            font = group_item.font(0)
            font.setBold(True)
            group_item.setFont(0, font)
            group_item.setData(0, Qt.UserRole, False)
            group_item.setIcon(0, themed_icon(f"{i}.svg"))
            for j, tool in enumerate(tool_names[i]):
                tool_item = QTreeWidgetItem(group_item)
                tool_item.setText(0, tool)
                tool_item.setData(0, Qt.UserRole, True)
                tool_item.setData(0, Qt.UserRole + 1, i)
                tool_item.setData(0, Qt.UserRole + 2, j)
                tool_item.setToolTip(0, tool_infos[i][j])
                if tool_progress[count] == 0:
                    modify_font(tool_item, italic=True)
                count += 1
            self.addTopLevelItem(group_item)
        self.expandAll()
        self.setColumnCount(1)
        self.header().setVisible(False)
        self.setMaximumWidth(300)
        self.version = f"{sum(tool_progress) / 100:.2f}f"

    def set_bold(self, tool, enabled):
        items = self.findItems(tool, Qt.MatchFixedString | Qt.MatchRecursive)
        if items:
            modify_font(items[0], bold=enabled)
