# Tools

What every tool does and how it works. What each one has been measured to find, and how
reliably, is in [capabilities.md](capabilities.md) (generated, the same labels as the tool tree).
References for the algorithms: [references.md](references.md).

## General

### Original Image

Display the unaltered reference image for visual inspection.

### File Digest

Retrieve physical file information, crypto and perceptual hashes.

### Hex Editor

Open an external hexadecimal editor to show and edit raw bytes.

### Similarity Search

Browse online search services to find visually similar images.

### Donor Search

Select a suspect region (or the whole image) and a folder of candidate photos; RootSIFT features (Arandjelovic and Zisserman, CVPR 2012), ratio test, one to one matching and a RANSAC similarity find the photo the region was pasted from, outline where it sits there and report how it was scaled and turned (image provenance analysis, Moreira et al., IEEE TIP 2018). On 32 real splices (camera photos, region 15% of the donor width, scaled 0.6 to 1.4, turned up to 20 degrees, saved at JPEG quality 85) searched among 70 photos the donor came first in 15 of 16 textured regions and all 13 strongly textured ones; flat regions (sky, walls) are missed. None of 128 regions from photos outside the folder matched anything (at most 4 chance matches against a threshold of 8)

## Metadata

### Header Structure

Dump the file header structure and display an interactive view.

### EXIF Full Dump

Scan through file metadata and gather all available information.

### Thumbnail Analysis

Extract optional embedded thumbnail and compare with original.

### Geolocation data

Retrieve optional geolocation data and show it on a world map.

### XMP Edit History

The editing record that software writes into the XMP metadata, read from JPEG (including extended XMP split over several APP1 segments), PNG iTXt (also compressed), WebP and any other format by searching for the packet. Reports the creator tool and dates; every save in xmpMM:History with its software, time and changed parts (saves marked /metadata changed only captions, keywords or ratings, saves marked / or /content wrote the image); exports from a layered Photoshop document and raw development; photoshop:DocumentAncestors and xmpMM:Ingredients/Pantry as documents pasted or placed into the image; Photoshop's text history log with the tools that move or replace pixels (clone stamp, healing, paste, transform, generative fill); Camera Raw and Lightroom crop, spot healing and clone areas (drawn on the image with their source) and local brush, gradient and mask corrections; the IPTC digital source type (trainedAlgorithmicMedia and the other generated content values) and generator names; the XMP copies of camera make, model and capture time against the EXIF; history events before the capture time; further packets that belong to other documents. Feeds Claims vs Evidence. On the 102 camera photos of the test set, 26 carry XMP (`eval/eval_xmp_history.py`): 6 hold only metadata saves (rating or keyword edits in Camera Raw), 3 were saved by an editor (two Lightroom exports, one Photoshop CC save after raw conversion), the others carry camera or viewer packets with no history; none is reported as composite or generated. XMP is easy to remove or forge: its absence proves nothing.

### Generator Metadata

The generation recipe that AI image tools store in their output: AUTOMATIC1111 web UI, Forge and SD.Next infotext (PNG parameters chunk, EXIF UserComment in JPEG and WebP), ComfyUI node graphs (prompt and workflow chunks), InvokeAI, NovelAI, Fooocus and SwarmUI JSON, Midjourney descriptions with a Job ID, and stealth pnginfo: the same text hidden in the least significant bits of the alpha channel (or of R, G and B), column by column after a stealth_png/rgb info/comp signature and a 32 bit length, gzip compressed for the comp variants, which survives hosts that strip text chunks. Lists the prompt, negative prompt, seed, sampler, models and LoRAs, the file names of images the recipe loaded, and what it did with them: image to image, inpainting, face swap or face restoration nodes (ReActor, InstantID, PuLID, IP-Adapter FaceID, ADetailer), ControlNet, upscaling; compares the generated size with the image (cropped or resized afterwards) and flags a camera named in the EXIF of a generated image. Feeds Claims vs Evidence. Tested on 8 example images of the ComfyUI_examples repository (`eval/eval_gen_metadata.py`) (all read, including the image to image and inpainting recipes with their source file names), on files written to each tool's documented layout, and with a stealth writer checked bit for bit against an independent port of the extension's writer; no false finding on 502 camera photos and other PNG files.

### Embedded Media

Every picture and clip stored inside the file besides the main image: Exif and maker note previews, MPF second images (the large preview of many cameras), depth and gain maps, Apple Live Photo and Samsung Motion Photo video (first, middle and last frames), and JPEG, PNG or MP4 data appended after the end of the image. ExifTool extracts the binary tags, a scan after the image end finds the rest. Every picture is located on the main image over four rotations, as the same framing or as a crop (scale search with a template match, then a cell wise median correlation so a changed area does not break the match), letterbox bars are removed, and the aligned difference (histogram matched, ECC affine aligned, block threshold from the median and MAD) maps regions that differ. A preview written by the camera is not updated by most editors, so an edit or a crop made afterwards shows as a difference. On 97 camera photos with 145 embedded pictures: 138 same, 1 crop (a genuinely cropped Nikon D60 file), 2 different, 2 with regions marked, 1 blank, 1 too small. After painting a 6% ellipse over the main image, the change was marked against the largest preview in 84 of 97 and against the smallest in 82; a crop to 49% of the area was reported as a crop in 93 of 97; a pasted 3% patch was marked in 91 of 97. Editors that rebuild or remove the previews leave nothing to compare.

### Device Identifiers

Body, lens and accessory serial numbers, internal serials, firmware and software, shutter and file counters, owner and artist names and the picture and document IDs (Exif ImageUniqueID, XMP DocumentID and DerivedFrom, Apple ContentIdentifier and burst IDs) that ExifTool finds in the Exif, maker notes and XMP. Across a folder the same values link pictures to one camera body, one lens, one owner or one source document (per file IDs and copyright lines are not used as links), and per camera body the counters must follow the capture times: a pair with a higher shutter count and an earlier date means the clock was set back or a date was edited. On the 102 camera photos of the test set (`eval/eval_identifiers.py`, a few seconds) every body serial was unique and the shared artist of the two Panasonic files was found. Metadata is easy to remove or forge, so a missing link proves nothing.

## Inspection

### Enhancing Magnifier

Magnifying glass with enhancements for better identifying forgeries.

### Channel Histogram

Display single color channels or RGB composite interactive histogram.

### Global Adjustments

Apply standard image adjustments (brightness, hue, saturation, ...)

### Reference Comparison

Open a synchronized double view for comparison with another picture.

## Detail

### Luminance Gradient

Analyze horizontal/vertical brightness variations across the image.

### Echo Edge Filter

Use derivative filters to reveal artificial out-of-focus regions.

### Wavelet Threshold

Reconstruct image with different wavelet coefficient thresholds.

### Frequency Split

Split image luminance into high and low frequency components.

## Colors

### RGB/HSV Plots

Display interactive 2D and 3D plots of RGB and HSV pixel values.

### Space Conversion

Convert RGB channels into HSV/YCbCr/Lab/Luv/CMYK/Gray spaces.

### PCA Projection

Use color PCA to project pixel onto most salient components.

### Pixel Statistics

Compute minimum/maximum/average RGB values for every pixel.

## Noise

### Signal Separation

Estimate and extract different kind of image noise components.

### Min/Max Deviation

Highlight pixels deviating from block-based min/max statistics.

### Bit Plane Values

Show individual bit planes to find inconsistent noise patterns.

### Wavelet Blocking

Shows averaged noise levels in an image to find noise inconsistencies.

### PRNU Identification

Exploit sensor pattern noise introduced by different cameras (wavelet residuals, ML fingerprint estimate, PCE matching), map regions where the camera pattern is missing, and group an unlabeled folder of photos by source camera.

### Noise Level Function

Camera noise grows with brightness, so every 32 x 32 block's noise (Immerkaer's Laplacian residual on its flat pixels) is compared with the image's own noise curve at the same brightness, not with one global level. A scatter plot shows all blocks against the fitted curve, and regions at least twice as clean (smoothed, upscaled, inpainted, generated) or twice as noisy (pasted from a noisier source) as their brightness predicts are marked as candidates. In camera noise reduction varies with content, so on 102 untouched camera JPEGs 45% got at least one candidate, covering 1.4% of the image on average; a blurred 512 px patch saved at quality 97 was found in 53% of them. A final JPEG save below about quality 95 removes much of the noise this tool reads.

## JPEG

### Quality Estimation

Extract quantization tables and estimate last saved JPEG quality.

### Error Level Analysis

Show pixel-level difference against fixed compression levels.

### Multiple Compression

Aligned double JPEG compression from the double quantization pattern of the DCT histograms. One libjpeg table is fitted to 15 frequencies at once, giving the quality of the earlier save, and a block map marks blocks that lack the pattern (pasted in after the first compression)

### JPEG Ghost Maps

Highlight traces of different compression levels in difference images.

### JPEG Grid Map

Every pixel votes for the 8 x 8 grid origin whose DCT blocks hold the most zero coefficients, and an a contrario test (Nikoukhah et al., IPOL 2021) decides which grid is real. The main grid gives how many rows and columns were cropped off; windows with no grid (pasted from an uncompressed or resampled source) or a significant other grid (pasted from another JPEG off the 8 x 8 alignment) are mapped. A final JPEG save on the same grid at moderate quality overwrites the evidence.

### JPEG Compatibility

For PNG, TIFF or BMP files that were a JPEG once. Decoded JPEG blocks keep their DCT coefficients on the quantization lattice up to rounding noise; any later edit moves them off. The grid comes from the JPEG Grid Map, every luminance step is estimated from the coefficients (the largest step whose lattice explains them, following Fan and de Queiroz, IEEE TIP 2003) and matched to a libjpeg quality, and every 8 x 8 block is tested against the lattice with a binomial tail (the compatibility idea of Fridrich, Goljan and Du, SPIE 2001); lone blocks need overwhelming evidence. Measured on 1200 px crops of 102 camera photos saved losslessly after editing a 160 px square: after a quality 80 JPEG (34 photos) quality 80 was found every time and pasted, cloned and blurred squares were marked in 94%, 88% and 82%; straight from the camera (qualities 90 to 98) a JPEG history was found in 83 of 102 and pastes, clones and blurs were marked in 82%, 73% and 22%, because steps of 1 to 3 hide under the rounding noise. False blocks: 1 of 34 and 3 of 102 clean photos had any. A brightness offset changes only the DC coefficient and is invisible; a JPEG file is always compatible with its own last save, so use it on lossless files.

## Tampering

### Contrast Enhancement

Analyze color distribution to detect contrast enhancements.

### Copy-Move Forgery

Use invariant feature descriptors for cloned area detection.

### Composite Splicing

Noiseprint (Cozzolino and Verdoliva, IEEE TIFS 2020), a CNN that extracts a camera model fingerprint from the noise residual; the blind step clusters its local statistics and maps regions whose fingerprint differs from the rest of the image (pasted from another camera, generated, heavily retouched). Ported from TensorFlow 1 to PyTorch; slow on CPU, seconds on a GPU.

### Image Resampling

Estimate 2D pixel interpolation for detecting resampling traces.

### Dense Copy-Move

Every pixel is matched instead of keypoints, so clones of smooth or weakly textured content, small clones and patches copied to hide an object are found too. Rotation invariant Zernike moments of a 17 px disk describe each pixel; PatchMatch with first order propagation and hashing seeds finds the most similar disk elsewhere; a copied region shows as a smooth (affine) offset field, verified by dense linear fitting (Cozzolino, Poggi and Verdoliva, IEEE TIFS 2015). Both copy and source are marked and paired, with the shift, rotation and scale of the copy. Measured on 102 untouched camera photos at 1.5 megapixels with one planted clone each, JPEG saved at quality 75 to 95: 30 of 33 unscaled clones of 96 px or more on textured content were found, 46 of 72 over all sizes, rotations and 5% scaling on textured content (64 px clones: 4 of 24), and 5 of 102 clean photos showed a false copied pair (a symmetric sun glow, repeated printed text, facade panels). Repeating patterns that match themselves are listed separately. Features are not scale invariant (scaled clones are for Copy-Move Forgery), flat areas cannot be matched, and a 1.5 megapixel image takes about 10 s.

### Glyph Clones

An edited figure on a scanned or photographed invoice, statement or certificate is usually made by copying digits or letters from elsewhere on the same page, because they then match font, size, colour and blur. Characters are found as connected components of a local threshold (convex blobs and straight bars are dropped), every pair of nearly the same size is compared within a one pixel shift, and the page itself sets the baseline: what its closest genuine repeats differ by, since every genuine character carries its own paper and sensor noise and its own sub pixel position. Pairs below 0.7 times that are listed and shown side by side with their difference. Measured on simulated pages (2.5 to 6 grey levels of noise, 12 pages each of four kinds): 0 false pairs in 48 clean pages, 44 of 48 single pasted characters found when saved lossless; after a quality 90 JPEG 10 of 12 on photo like pages and 8 of 12 on scans, but almost none on very clean pages or after quality 75; on 34 ordinary camera photos 3 showed a false pair. Born-digital pages repeat characters exactly and are reported as not applicable; characters pasted from another document are missed.

### Text Lines

A word changed on a printed document (a typed over amount, a replaced name or date) is rarely placed with sub pixel accuracy and rarely printed with the same toner and blur as its neighbours. Characters are chained into lines, every character's bottom is measured to sub pixel precision from the grey levels, a robust baseline (started from a Theil Sen line, Tukey weights, so descenders and a moved word do not pull it) is fitted per line, and each word's baseline offset and tilt are compared with the words beside it, its ink darkness and edge sharpness with the six nearest words, lines above and below included, so page curl, defocus and uneven light cancel. The page's own spread sets the scale; words beyond 6 robust sd (and a minimum of 0.5 px, 0.6°, 5% darkness or 8% sharpness) are flagged. Simulated pages (16 to 27 px characters): 0 false words of 5623 on scans; one word moved down by 0.75 px found 9 of 10 times, by 1.5 px 10 of 10, tilted 1° 10 of 10, printed 20 grey levels darker or with 0.5 px more blur 10 of 10. Printed and then photographed with perspective, page curl, a defocus gradient and uneven light: 2 false words of 8004 on 30 pages, a 1.5 px shift found 28 of 30, a 1° tilt 27 of 30. 2 of 34 ordinary camera photos without text got a flag. Symbols that genuinely sit off the baseline (bullets, chevrons, quotes) and text added in a separate pass (stamps, forms filled in later) stand out too.

### Halftone Screen

A scan of printed matter (magazine, newspaper, printed photo, brochure, colour copy) carries the printer's dot screen as a few sharp, isolated peaks in the power spectrum. The page's screen is found from the averaged block spectrum (Welch's method; lines through the centre from straight edges and the 8 px JPEG grid are rejected), then every 64 px block (half overlapping) is scored by how far its power at the screen's fundamental frequencies rises above the power at the same radius. Screen strength depends on tone (paper white and solid ink have no dots), so each block is compared with the page's own blocks of the same ink coverage. Blocks where the screen is gone (pasted after scanning, retouched with smoothing) and blocks whose strongest periodic structure lies where the page has none (cut from another print) are marked when two or more touch. The screen's period and angle are reported, with lines per inch when the file states its resolution. Measured on 36 camera photos printed in simulation (clustered dot, period 4.5 to 8 px, 0 to 75°, scanned with blur and noise, JPEG 90) with a 160 px region changed: a region pasted from the unprinted photo found 32 of 36 times, one cut from another print (other period and angle) 25 of 36 (15 at JPEG 75), one smoothed with a blur 30 of 36; 1 of 36 untouched pages showed a false mark; a screen was never reported in the 36 photos themselves. Colour prints (four screens at 0, 15, 45, 75°): 23, 26 and 26 of 36, with 2 of 36 untouched pages marked. Solid ink beside paper (signs, logos) has no dots and can be marked; a print made from an already edited file has the screen everywhere and shows nothing.

## AI Solutions

### TruFor

TruFor (Guillaro, Cozzolino, Sud, Dufour and Verdoliva, CVPR 2023), a transformer that combines the RGB image with a Noiseprint++ fingerprint to give a localization map, a confidence map and an integrity score. It needs the TruFor project folder and its weights next to Sherloq (the tool explains how) and the `trufor` extra.

## Various

### Median Filtering

Detect processing traces left by nonlinear median filtering.

### Illuminant Map

The light colour of every cell, from its greyest pixels (Yang, Gao and Li, CVPR 2015) or the gray edge estimate, shown as colour, angle to the whole image, or disagreement with neighbouring cells. A pasted object lit by other light, or recoloured to blend in, tends to disagree with its surroundings; surface colours also move the estimates, so test a suspicious object with Region Test. On the benchmark's six test photos (18 forgeries per type) its pixel AUC was 0.75 on splices and 0.60 on recoloured regions, against 0.66 and 0.51 for Noiseprint.

### Dead/Hot Pixels

Find isolated pixels that disagree with all their neighbours (colour channels and luma), repair them, and compare their positions with another photo or a folder: the number of shared positions is tested against the Poisson count expected by chance, so shared sensor defects link a photo to a camera.

### Stereogram Decoder

Decode 3D images concealed in crossed-eye autostereograms.

### Shadows & Perspective

Mark cast shadows, reflections in a flat mirror or water surface and parallel edges, then check that one light source explains every shadow, one mirror every reflection (lines from reflected to real points share the vanishing point of the mirror's normal, O'Brien and Farid, ACM TOG 2012) and each set of edges meets at one vanishing point. When the file has a capture time and GPS position, the sun's position at that moment (NOAA solar equations) is compared with the light direction the shadows imply, using the EXIF focal length, vertical edges for the camera tilt and the EXIF compass heading for the azimuth. When the three line sets follow perpendicular scene directions (two walls and the vertical), their vanishing points give the camera's focal length and optical centre (Caprile and Torre, IJCV 1990), with Monte Carlo uncertainty from the click tolerance. An optical centre far from the image centre means an off centre crop or lines taken from different photos (the principal point test of Johnson and Farid, IWDW 2007); a focal length longer than the EXIF 35 mm equivalent predicts gives the crop factor, a shorter one is impossible for that camera. In simulation with four long edges per direction and 1 px click noise the focal length is within 2% (median), a corner crop keeping 75% of the frame is flagged in 72% of scenes, and 2 of 199 uncropped scenes are falsely flagged.

### CFA Traces

A Bayer sensor sees green on half the pixels and demosaicing interpolates the rest, so a linear prediction from the four green neighbours fits the interpolated lattice far better than the acquired one. Per block, the log ratio of the two prediction error energies, turned into a probability by a two component mixture (Ferrara, Bianchi, De Rosa and Piva, IEEE TIFS 2012), marks regions without the trace (pasted from a resized or blurred source, synthesized) and regions carrying it on the other lattice (pasted at an odd offset). JPEG below about quality 95 and resizing erase the trace from the whole image; the tool reports when that happened instead of showing a meaningless map.

### Chromatic Aberration

A lens scales the red and blue images slightly against the green one about its optical centre, so each colour channel's shift grows with the distance from that centre and points along the radius. The shift is measured block by block to hundredths of a pixel (iterative Lucas Kanade on contrast normalized channels), one radial model per channel is fitted with robust weights, and each block's departure is shown as a robust z score and as arrows (measured against model). A region pasted from elsewhere keeps the shifts of the place it came from (Johnson and Farid, ACM MM&Sec 2006). Works through JPEG compression; many cameras correct the aberration before saving, and the tool says when too little is left to test.

### Spectral Fingerprint

Image generators and upscalers leave periodic patterns in the noise residual that the eye never sees: a decoder or upsampling layer repeats its grid every 2, 4 or 8 pixels and puts sharp peaks into the power spectrum. The residual (image minus a 3x3 median) is cut into Hann windowed tiles of 256 px, the tile spectra are averaged and whitened by a median background, and the peaks standing far above it are listed with their period (Corvi, Cozzolino, Zingarini, Poggi, Nagano and Verdoliva, ICASSP 2023). Peaks on the 8 pixel grid are only reported as suspicious when no JPEG history explains them. A local map measures the energy at the found frequencies in sliding windows, so a generated or upscaled region pasted into a camera image lights up.

### JPEG Dimples

Many camera encoders compute the DCT with a floor or ceiling instead of rounding, which leaves one slightly darker or brighter pixel at the upper left of every 8 x 8 block (Agarwal and Farid, IEEE WIFS 2017). The residual of every block is averaged per pixel position and a t statistic picks out the dimple, down to about 0.2 grey levels on a 1 MP image; its position gives the JPEG grid and how many rows and columns were cropped off. Windows of 128 px then show how much of the dimple each region keeps: pasted, generated, resampled or retouched content lacks it, and content pasted from another JPEG carries it on another grid. libjpeg and most editors round to nearest and add no dimple, so the camera's dimples survive a high quality resave; resizing erases them, and many phones never make them.

### Light Direction

Trace the outline of rounded matte objects (a cheek, an arm, a ball, a bottle) with a few clicks. Along an outline the surface normal lies in the image plane, so the shading just inside it fixes the light direction in that plane by least squares (Johnson and Farid, ACM MM&Sec 2005). Each clicked point snaps to the strongest edge within 4 px, brightness is extrapolated to the outline from 2 to 6 px inside, and points in the attached shadow are dropped. Objects photographed together share one light; outlines whose light departs from the common direction by more than the tolerance plus twice their own uncertainty are marked. On rendered spheres with texture, specular highlights, JPEG compression, 2 px click jitter and outlines covering 120 degrees, the median error is 4 degrees (90% under 11). Only the direction in the image plane is measured; shiny or textured surfaces, interreflections and nearby lamps bend it.

### Object Heights

Mark the horizon (two points), optionally two or more vertical edges for a tilted camera, and the base and top of people or objects standing on the same ground. Single view metrology (Criminisi, Reid and Zisserman, IJCV 2000) gives every height in units of the camera height, or in metres once one object's height is set; click errors are propagated by Monte Carlo into an uncertainty. Objects outside an expected range (adults: 1.5 to 2.05 m) are marked, the typical sign of a person pasted at the wrong scale or position. In a simulated camera with 1 px click noise heights come out within 3 cm, and a person pasted 35% too large reads 2.34 m. Needs flat common ground; sitting, leaning or raised people read wrong.

### Eye Highlights

For each eye, click around the iris edge and then on the reflection of the main light. The cornea is a spherical mirror, so the highlight's position relative to the fitted iris ellipse gives the light's 3D direction (Johnson and Farid, Information Hiding 2007); a tilted eye gives two candidates and the check keeps the one that agrees. Eyes whose light departs from the common direction by more than the tolerance are marked: a face pasted from another photo usually keeps its own highlights. On simulated eyes with a 20 px iris radius and 0.5 px click error the median error is 3 degrees for eyes facing the camera and 8 degrees when gazes vary by up to 8 degrees; small eyes (10 px) give 20 degrees or more, so only gross disagreements count there.

### Plane Rectification

Click the four corners of a rectangle of known size on a flat surface (a sheet of paper, a license plate, a sign, a door) and get a straight-on view of the whole plane, a grid on it and real distances between points on it (metric rectification, Liebowitz and Zisserman, CVPR 1998). With only the width known, the height follows from the perspective (square pixels, centred lens, EXIF or estimated focal length). Any other outline that should be a rectangle on the same plane (a text box, a poster, a label) is tested for right angles after rectification: text or graphics pasted onto a sign rarely follow its perspective (Conotter, Boato and Farid, ICIP 2010). Click errors are propagated by Monte Carlo. In simulation with 1 px click noise distances are within 0.15% (median, the stated uncertainty is calibrated), the estimated height within 0.8%, no genuine second rectangle of 300 is flagged, and a box pasted with a perspective 5 or 10 degrees off is flagged in 55% or 84% of scenes.

### Lens Distortion

A lens bends straight lines more the farther they lie from the optical centre, and one coefficient (division model) holds for the whole photo, so every edge that is straight in the world must straighten with the same coefficient. Click points along such edges (building corners, frames, poles, the horizon): each edge gets the coefficient that makes it straightest, measured as the clicked points' distance from the straightened line mapped back into the photo, with Monte Carlo uncertainty from the click noise. Edges are combined by inverse variance weighting; the worst edge beyond the tolerance (3 sd) is removed and the rest compared again while a majority remains. Curves drawn on the photo show each edge's own and the common coefficient; the optical centre can be searched for cropped photos. Simulated 4000 x 3000 photos with 5 edges of 800 to 2000 px clicked at 7 points with 1 px noise: coefficient error median 0.003; 3 of 500 genuine edges flagged (per edge errors over sd: sd 1.03); an edge pasted from another place in a photo with the same lens found 31 to 33 of 41 times when moved 0.4 to 0.6 half diagonals (12 to 23 of 31 at 0.2 to 0.4, rarely below), an edge from an undistorted or corrected photo found 78 of 100 (k = -0.08) to 92 of 100 (k = -0.2). Phones and many cameras correct distortion in the camera, which leaves nothing to compare.

### Blur & Sharpness

The blur width and the sharpening halos of every clean edge, cell by cell. Blur width from the gradient an edge loses when blurred again (Zhuo and Sim, 2011), converted to pixels with a table computed for sampled step edges (within 0.1 px of the true Gaussian width from 1 to 3 px on test edges); sharpening from the bright and dark rims unsharp masking leaves on each side of an edge, relative to the edge step. Cells without edges are filled from measured neighbours and every cell is compared with the median of a 21 x 21 cell window, so depth of field that changes smoothly over a scene stays quiet while an object with other focus stands out. Views: deviation maps, blur width, rim height, and the measured edges coloured by blur. On 20 photos of the benchmark (6 test images and 14 camera photos, PNG and JPEG 90) the blur map's pixel AUC was 0.80 on splices (Wavelet Blocking 0.63, Min/Max Deviation 0.61, ELA 0.57), 0.67 on regions blurred by 1 to 2.5 px (Min/Max Deviation 0.73) and 0.48 on sharpened regions; the sharpening map reached only 0.59 on sharpened regions (ELA 0.73). Image level AUCs were about 0.5: it localizes, it does not decide whether a photo is edited. Both maps are Region Test detectors.

## Evidence

### Region Test

Outline the area you suspect; every selected tool runs once and the region's mean score is ranked against the same shape placed everywhere else in the image, giving one p value per tool and a combined (Bonferroni) verdict.

### Blind Spots

Plants small synthetic edits of a chosen kind across the image, reruns the tools and colours every cell green where the edit would have stood out and red where the tools are blind, so a clean map can be read as evidence only where it is green.

### Calibrated Scores

Point it at clean photos from the same camera or app; each tool's score for the questioned photo becomes a conformal p value (the share of clean photos scoring at least as high), with an exact false alarm guarantee when the references are comparable, plus warnings when size or JPEG quality differ.

### Processing History

Orders the clues into a timeline, oldest first: earlier JPEG compression and its quality, cropping (from a shifted 8x8 block grid), upscaling (from interpolation periodicity), the final save with its quantization tables and chroma subsampling, and the EXIF software; each step carries its evidence and strength, and the report lists what the checks cannot see.

### Encoder Signature

Parses the JPEG marker structure (quantization tables, standard or optimized Huffman tables, progressive coding, chroma subsampling, restart interval, application segment order, comments, data after the end of image) to tell which kind of software wrote the file last, and ranks a library of reference signatures you build from files of known origin.

### Claims vs Evidence

One table lining up what the metadata claims (camera, original file, capture time, place) against the checks that confirm or contradict it: encoder signature, processing history, embedded preview versus main image, stored versus actual dimensions, modification versus capture time, GPS versus camera clock, scene light versus the sun, Content Credentials, XMP edit history; exports an HTML report. Scene light versus the sun: the exposure settings give the scene's light level (EV at ISO 100 = log2(N^2 / t) minus log2(ISO / 100), plus the exposure compensation; full sun about 15, heavy overcast 12, night street scenes 7 to 8 in the usual exposure tables), the claimed time and GPS position give the sun's elevation, and an exposure of EV 11 or more with the sun over 6 degrees below the horizon, or EV 14 or more with the sun below it, is reported as inconsistent (time, date, place or zone edited, or a wrong clock). Measured on the 15 camera photos of the test set that carry GPS and exposure data: all consistent at their stored time; with the clock moved by 12 hours, all 6 taken in daylight (EV 11 or more) are flagged, and 2 to 5 of 15 with shifts of 6 or 9 hours. Night and indoor photos cannot be caught this way (a dark exposure fits any hour)

### Content Credentials

Reads the C2PA manifest embedded in a JPEG, PNG, WebP or TIFF file without any C2PA library: signer, software, declared source (camera capture or AI generated), recorded edit actions and ingredients. It recomputes the signed SHA-256 data hash, so a file changed after signing is caught, and checks the COSE signature when the optional `cryptography` package is installed. The signer's certificate is not checked against a trust list.

## Steganography

### Hidden Data

Walks the file container (JPEG segments, PNG chunks, GIF blocks, WebP chunks, BMP layout) and reports what no decoder shows: files and text appended after the end marker (with phone MPF images, motion photo videos and known trailers named as such), files stored inside metadata segments, images that are also ZIP archives, unknown or private segments and chunks, comments and text chunks (base64 or hex blobs flagged), bytes between segments, PNG chunk checksums that no longer match, data after the end of the compressed pixel stream, rows below the declared PNG height, invalid row filter bytes, messages spelled by the sequence of PNG row filter types (each row's filter is the encoder's free choice and leaves the pixels unchanged; read as the lowest bit of each type, type other than None, two bits per type or one of two used types, either bit order, and reported only for a file signature or worded text: none of 510 PNG encodings of the 102 test photos by OpenCV and Pillow, default, optimized, fast and palette, gave a finding), and BMP header gaps or nonzero row padding. Every finding with data can be saved.

### Hidden Content

Content stored in the pixels but invisible on screen. A random colour map gives every exact value its own colour (per channel, alpha, palette index or full colour), so text drawn one level off its background stands out; faint marks on uniform backgrounds are also found automatically. Further views show the colours stored under fully transparent pixels, amplified small differences, equalized channels, and the full height of a PNG whose header hides rows; palette images are checked for used entries with identical colours.

### LSB Steganalysis

Estimates how much of each channel's lowest bit plane carries a message, with RS analysis (Fridrich, Goljan and Du, ACM MM&Sec 2001) and sample pair analysis (Dumitrescu, Wu and Wang, IEEE Trans. Signal Processing 2003); both must agree to flag. A sliding chi square attack (Westfeld and Pfitzmann, Information Hiding 1999) shows where a message written in row order ends, and a block map shows where a message that does not fill the image sits. Detects LSB replacement from about 0.06 bits per pixel; LSB matching is not detected. JPEG files are reported as not applicable.

### LSB Extraction

Reads the bit stream of every common layout (bit plane 1, 2 or both, single channels and RGB, BGR, RGBA orders, rows or columns, either bit order) from the file's stored samples, alpha and palette indices included, and lists those that start with a file signature (PNG, JPEG, ZIP, PDF, 7z, RAR, ELF and others), readable text, or a length header followed by either. The payload is cut at its header length or the end of the embedded file and can be saved; any layout can also be read by hand.

### JPEG Steganalysis

Recovers the quantized DCT coefficients from the decoded luminance and the file's own table (with a check that they sit on the 8 pixel grid), runs the chi square attack on the coefficient pairs to find JSteg style embedding and how far it reaches (on the coefficients of baseline files read straight from the file with Sherloq's own Huffman decoder: on large camera files the recovered ones drift enough to hide a JSteg message in about half of them), and estimates F5 style shrinkage by calibration (Fridrich, Goljan and Hogea, Information Hiding 2002): crop 4 pixels, quantize again, and fit the stego histogram of the low frequency modes. On simulated embedding the beta estimate is within 0.03 of the truth. The calibration keeps the recovered coefficients, since its reference comes from the pixels too: exact coefficients on one side only raised the false flags on clean camera files (F5 from 7 to 9 of 102, OutGuess from 2 to 6). OutGuess, which corrects the histogram and so escapes both, is attacked through the block borders (Fridrich, Goljan and Hogea, ACM MM&Sec 2002): its changes add discontinuities across the 8x8 borders, and a second simulated full embedding adds fewer of them to an image that already holds a message, compared against the calibrated image. The score tracks the share of the capacity used (0.21, 0.45 and 0.89 for a quarter, half and full message over 102 photos at quality 50 to 90); it flags 97% to 100% of half capacity messages and 1% of the clean covers. Of 102 original camera JPEGs (mostly quality 95 and up, where a message barely moves the borders), 73 are measurable and 2 cross the flag (0.31 and 0.67). For JPEG files the luminance plane is read straight from the decoder, before color conversion, which brings the coefficients closer to the integers. Model based and modern adaptive methods (nsF5, J-UNIWARD, UERD) are not detected.

### Palette Steganalysis

For GIF, 8 bit PNG and other palette files (and true colour files with at most 256 colours), tests the lowest bit of each pixel's position in three palette orders: by luminance, along a short path through the colours (greedy nearest neighbour from the darkest, an approximation of how EzStego sorts its palette, Westfeld and Pfitzmann, Information Hiding 1999) and the stored index. Sample pair, RS and chi square tests run on each position plane, and the extraction of LSB Extraction reads it, so short messages that hide from the statistics are still found when they are text or a known file. The palette itself is checked for unused entries, text in its bytes, entries of the same colour, and an order that looks random, as a Gifshuffle permutation leaves (some quantizers also leave unordered palettes, so this is a hint only). Measured on 72 quantized camera photos (median cut, maximum coverage, octree; 64 to 256 colours; GIF and PNG) with simulated embedding at random positions: 1 clean image flagged (rate 0.16); 0.25 bits per pixel found in 70 to 72 of 72 for each order, 0.5 and full rate in 72 of 72, 0.1 in 8 to 18 of 72. On the fixed web palette, dithering between cube neighbours looks like embedding, so only rates above 0.65 count there: 0 of 24 clean flagged, full rate found in 20 to 24 of 24, half rate in 3 to 4 of 24. Text written into unused entries was found in 26 of 26, and a random permutation of the palette was reported as unordered in 95 of 96 (but also 37 of 72 clean palettes, all from maximum coverage or octree quantizers). A tool whose palette sort differs from these three orders is not covered.

### Printer Tracking Dots

Colour laser printers and copiers print a faint grid of yellow dots over every page that encodes the printer's serial number and often the date and time (the Machine Identification Code). On a colour scan the tool enhances yellow against the paper ((R + G) / 2 - B above the local background), detects the small dots, fits their lattice (most frequent neighbour displacements, refined outwards by least squares), samples every lattice cell on paper and folds the repeating pattern into one tile by majority vote over its repeats, so dots lost under text or toner are restored. The tile is then read as a Xerox DocuColor pattern (15 x 8 dots with odd parity in every row and column, as in the EFF decoder) in every rotation and offset; a window that passes all parity checks, or passes after one repaired bit, gives minute, hour, day, month, year and serial number. Other manufacturers' patterns are shown as the folded tile with their pitch, not decoded. A mirrored scan reads mirrored (parity cannot tell left from right). Measured on simulated scans only (no real printouts were available): pages of text with a DocuColor grid of 0.1 mm yellow dots at 1 mm pitch, repeated every 20 x 12 cells, scanned with blur, noise and JPEG 90 at 600 dpi: pattern found and decoded correctly on 19 of 20 pages, 20 of 20 rotated 1.5 degrees, 19 of 20 rotated 90 and 180 degrees, 19 of 20 with a highlighter stripe and yellow specks, 16 of 20 with fainter dots (blue lowered by 30 instead of 40) and 9 of 20 at 1200 dpi on a small page with few repeats. No pattern was reported on 200 clean pages. Not found: fainter dots still (2 of 20 at 20), 300 dpi scans (0 of 20) and JPEG 75 (1 of 20), whose colour subsampling erases dots this small.

### Invisible Watermark

Stable Diffusion's reference scripts and the diffusers SDXL pipeline mark every image they save with the open source invisible-watermark package (method dwtDct): the U chroma channel is reduced to the LL band of a Haar wavelet, cut into 4 x 4 blocks, and in each block the largest coefficient is quantized to a remainder of 9 (bit 0) or 27 (bit 1) modulo 36, block k carrying bit k of the message, repeated. The tool reads every block's vote, scores every message length from 8 to 256 bits by how strongly the blocks of each bit agree, reads the bits (with a split between the groups, since quantizing down often hands the maximum to another coefficient so zeros vote only about 55 percent) and matches the known messages: 0xB3EC907BB19E (Stability AI generative-models and diffusers SDXL) and the bytes "StableDiffusionV1" (CompVis txt2img), by a two proportion z test that tolerates misread bits. Cropped images are searched over every 8 pixel grid offset and the bit shift a crop leaves between block rows; that search is confirmed by the quantization residue (on the true grid far more blocks sit on the 36 step levels than on the other 63 offsets). A length that only reflects natural column structure is rejected the same way. Measured on simulated marks (the package itself was not installed; its embedding was reimplemented from its source) in 30 camera photos at 512, 768 and 1024 pixels, a third each with the SDXL message, the SD v1 message and a random 32 bit message: lossless, mark found 30 of 30, generator named 20 of 20, every bit right 22 of 30; cropped by 8 x 16 pixels 30 of 30 found and 19 of 20 named; cropped by 3 x 5 pixels 30 of 30 found and 20 of 20 named; JPEG 95 5 of 30; JPEG 90, JPEG 75 and resizing to 90 percent 0 of 30. No mark was reported on any of the 30 unmarked photos under any of these operations, nor on 102 camera photos at four sizes, half of them JPEG 90. The mark is therefore evidence only for images saved losslessly by the generator; its absence means little. Other watermarks (dwtDctSvd, rivaGan, Stable Signature, SynthID) are not detected.

### PVD Steganalysis

Pixel value differencing (Wu and Tsai) hides more bits where the image is busy: pixels are taken in pairs, the difference of each pair falls in a range of a fixed table (widths 8, 8, 16, 32, 64, 128) and is replaced by the range's lower bound plus the next message bits, so the embedded pairs' differences spread evenly over their range and the difference histogram turns into steps (Zhang and Wang). The tool fits that flattening: the histogram of the embedding pairs (pixels 0 and 1, 2 and 3, ...) against two references that keep their natural shape, the pairs shifted by one pixel (leaving out pairs across an 8 pixel JPEG block edge) and the perpendicular pairs, with nuisance terms for a wider or blurrier spread and a z score inflated by the excess scatter; the smaller of the two estimates counts, since each reference alone is biased on some images (chroma subsampling, anisotropy). Every channel and the three interleaved, row and column order, the usual and a finer table (widths 2, 2, 4, 4, 4, 8, ...) and the leading 5 to 50 percent of the pairs are tested, and the message is read out of every layout (the falling off check repeated, bits most significant first) and checked for a file signature or text. Measured on 102 camera photos at 512 to 1024 pixels, half saved once as JPEG 90, a seventh converted to gray: none flagged. On 24 of them with simulated PVD (channel, order and table varied; random bytes in half, plain text in the other half): random bytes found 12 of 12 down to a tenth of the capacity, 10 of 12 at 5 percent and 5 of 12 at 2 percent; text read 12 of 12 at every rate down to 2 percent. The layout was named right in 18 to 21 of 24 above 5 percent. Messages written in another pair order (random, or zigzag on an odd width; zigzag on an even width gives the same pairs), with another table or encrypted and short are not found; any lossy saving destroys a PVD message.

### BPCS Steganalysis

Bit plane complexity segmentation (Kawaguchi and Eason) hides data in every bit plane, not only the lowest: each plane (usually in Gray code) is cut into 8 x 8 blocks and every block whose complexity (changes between neighbouring bits, over the 112 possible) reaches a threshold alpha0 is overwritten with 64 message bits, simple message blocks being conjugated with a checkerboard. Random message blocks have complexity near 0.5, so the natural blocks just above alpha0 disappear. For every channel, Gray code and plain binary planes and every alpha0 from 0.2 to 0.46, the blocks in the 8 complexity steps above the threshold are compared with the trend of the two groups of 8 below it (groups of 8 because whole line patterns pile up on multiples of 8), allowing for the random blocks that land there; three planes emptied at the same threshold make a detection. The complex blocks are also read out as BPCS reads them (planes from the lowest, raster order, conjugation undone for blocks above 1 - alpha0) with every threshold, and checked for a file signature or text. Measured on 102 camera photos at 512 to 1024 pixels, half JPEG 90, a seventh gray: none flagged. On 24 of them with simulated BPCS (alpha0 0.25, 0.3, 0.36, 0.4; Gray code and binary): random data filling every complex block found 12 of 12 (alpha0 named right in 8), text read 12 of 12 at every length down to a tenth of the capacity. Not found: random or encrypted data filling only part of the capacity (0 of 12 at half), since BPCS fills the noisy low planes first, where replacing noise by noise leaves no trace, and text that only fills part of the capacity is found by reading, not by the statistics. Tools with another block order or a stored conjugation map in another layout are not read.

### Text Steganography

Images carry text (file name, EXIF descriptions and the Windows XP tags, IPTC, every XMP property, PNG text chunks, JPEG and GIF comments), and text can hold a message nobody sees. Every field is read, the raw bytes are also scanned for the UTF-8 forms of invisible characters (so text in segments no parser reads is found too), and five carriers are decoded: Unicode tag characters (ASCII smuggling, the trick used to slip hidden instructions to language models), runs of variation selectors (one byte per selector, Paul Butler 2025), zero width characters (StegCloak streams read, or reported as encrypted when they are, and any two to four symbol binary, separator or base 4 encoding found by trying every symbol assignment), SNOW trailing whitespace (plain or with its Huffman table) and homoglyph substitution (Cyrillic or Greek letters inside Latin words). Normal uses are explained, not flagged: a byte order mark, emoji joined by U+200D, joiners in Arabic or Indic text, single variation selectors, emoji subdivision flags. Each scheme is checked against an independent encoder; 8,634 images (camera photos, generated and benchmark images) gave no finding. Encrypted payloads cannot be read, and hiding in ordinary visible text (word choice, acrostics) is not detected.

### Hidden Codes

A QR code or barcode written into a low bit plane, into the alpha channel or into the parity of palette indices is invisible in the picture and plain in the right view. The image, each channel, bit planes 0 to 3 of every channel and all planes of a varying alpha channel (each also inverted, since a code stored with 1 for dark modules shows reversed), palette index parity and a contrast residual are searched with OpenCV's QR detectors and its 1D barcode detector (at full, half and quarter size, since it only reads bars of a certain width; only in the image and the exact bit planes, and only when the scan lines across the bars agree at six heights, since striped texture in camera photos passed EAN and UPC check digits: real bars score 0.99 and more, those misreads 0.67 and less); each decoded code is reported with its view and outlined there, and a code seen only outside the plain image is marked hidden. On 40 camera photos at 1600 x 1200 every QR code with modules of 2 or 3 pixels was found in the lowest plane of a colour channel, stored inverted, in plane 2 and in the alpha channel, and visible codes were reported as visible (40 of 40 each); codes with one pixel modules, too fine for the detector, are found by matching the QR finder pattern exactly in the bit planes and enlarging that region (40 of 40 in plane 0 or 1). Codes added to textured areas at a few levels of contrast (6 of 30 at 8 levels). None of 426 other images (camera photos, generated and benchmark images) gave a code, nor the 102 camera photos at full size. About 4 seconds per 2 megapixel image.

### Trained Steganalysis

LSB matching and content adaptive hiding change pixel values by plus or minus one, so the histogram attacks of LSB Steganalysis see nothing. They do loosen the tie between the red, green and blue noise of a pixel that camera demosaicing creates. For seven residual filters of the spatial rich model (Fridrich and Kodovsky, IEEE TIFS 2012) the joint histogram of the three colour residuals at each pixel, rounded and truncated at 2, gives 875 features per 256 px tile, in the spirit of the colour rich model (Goljan, Fridrich and Cogranne, IEEE WIFS 2014). Two ensembles of 101 Fisher linear discriminants on random feature subsets (Kodovsky, Fridrich and Holub, IEEE TIFS 2012) were trained on 102 camera photos, at full size and reduced to 1024 px, against simulated LSB matching and HILL embedding at 0.1, 0.2 and 0.4 bits per colour value; up to 64 tiles per image vote, and the threshold on the mean vote, set per tile count, gives 5% false alarms on photos left out of training (`python -m gui.sherloq_app.bench.train_stego PHOTOS` retrains them). Measured with Sherloq's own hiders on photos left out of training: Hide with Password (LSB matching) at 0.05, 0.1 and 0.2 bits per value was flagged by the LSB matching or HILL model in 71, 100 and 101 of 102 full size photos, 38, 84 and 96 of 102 at 1024 px and, at 0.1, 0.2 and 0.35, in 71, 91 and 95 of 102 crops of 512 px; Adaptive Hiding (STC) in 512 px crops at 0.1, 0.2 and 0.35 in 10, 40 and 80 of 102 (HILL model). Clean photos were flagged by each model in 1 to 6 of 99. Adaptive Hiding uses at most 600,000 values, so in a large photo its changes are far too sparse to detect. The models know decoded camera JPEGs only: of 9 PNG files from the ComfyUI examples (generator outputs, workflow screenshots and one photo edited in GIMP), 2 were flagged without any hidden data, and grey images are not analysed. Comparison: on the same simulated tiles SPAM features (Pevny, Bas and Fridrich, IEEE TIFS 2010) reached an AUC of 0.84 against 0.99 for the colour features on LSB matching at 0.4, and 0.61 against 0.96 on HILL.

## Hiding

Tools that hide data in the loaded image, under the Hiding group and the Hide menu. Each shows the result against the cover (or the changed pixels amplified), saves it, and has a Verify button that runs Sherloq's own detector for the method on the result, so every method doubles as a test of its detector.

### Hide QR Code

A QR code or an EAN-13 barcode written into one bit plane of the red, green, blue or alpha channel (an added alpha channel of 255 and 254 is opaque to the eye), stored with light or dark modules as 1, in the most textured area of the picture or at a chosen place. Measured on 30 camera photos at 1200 x 900: QR codes with 3 pixel modules in red plane 0, green plane 1 inverted, blue plane 3 and the alpha channel, and with 1 pixel modules in red plane 0, were all found by Hidden Codes (30 of 30 each). EAN-13 barcodes need bars of 4 pixels (30 of 30; 11 of 30 at 3 pixels, so the tool uses at least 4)

### Hide LSB Message

A message or a file in the lowest bits in the plain layouts simple tools use (RGB, BGR or one channel, bit 1, 2 or both, rows or columns, either bit order, optional 4 byte length), by replacing the bits or by LSB matching, which adds or subtracts one at random instead (Sharp, Information Hiding 2001) and defeats the pair based LSB attacks. LSB Extraction read back 500 byte messages in all 18 channel, bit and order layouts tried on 30 camera photos.

### Hide with Password

The message (with a magic and length header) scattered by LSB matching over pixels chosen by a SHA-256 seeded permutation of the password, so no fixed layout reads it; Reveal reads it back. On 30 photos the right password read every message and a wrong one read nothing.

### Hide Image in Image

The top 1 to 4 bits of a second picture kept in the cover's lowest bits; the cover changes by at most 2 to 16 levels and the hidden picture appears in the low bit planes (Bit Plane Values) or, stretched, after Verify.

### Faint Overlay

Text or a QR code added at one to a few levels of brightness, invisible at a glance and plain after a contrast stretch (Hidden Content). A QR code raises its light modules and quiet zone, so it has a clean border, and goes in the flattest areas that are not clipped (blown out sky takes no extra brightness), trying up to 24 until Hidden Codes' contrast view of the whole image decodes it. With 3 pixel modules on 31 camera photos at 1200 x 900 a code was placed and then found by Hidden Codes in 4 at 2 levels, 12 at 3, 14 at 4 and 18 at 6 levels (a few seconds each); sensor noise and texture defeat the others, and the tool says so.

### Hide in Text Field

The message hidden inside the text of a PNG iTXt chunk or a JPEG comment, which reads normally: Unicode tag characters, emoji variation selectors (Paul Butler's byte per selector scheme), zero width binary, StegCloak's unencrypted format, SNOW trailing whitespace or Cyrillic homoglyphs. Every scheme is read back by Text Steganography, in PNG and JPEG.

### Append Hidden File

Text or a file appended after the end of the image data, optionally as a ZIP archive that unzip tools open straight from the image; Hidden Data finds it.

### Hide in JPEG Coefficients

A message or a file in the quantized DCT coefficients, written out as a JPEG by Sherloq's own baseline encoder: a JPEG cover keeps its exact coefficients and tables, other images are compressed first. Three classic schemes: JSteg (the lowest bit of every luminance AC coefficient except 0 and 1, in file order, with a 4 byte length), F5 (Westfeld, Information Hiding 2001: coefficients in password order, matrix encoding that carries k bits in a group of 2 to the power k minus 1 coefficients by changing at most one of them, magnitudes only lowered, and the shrinkage of ones to zero handled by writing the bit again) and OutGuess (Provos, USENIX Security 2001: password order, and a share of the coefficients kept back to restore the histogram of value pairs). Measured on 26 original camera JPEGs from 26 camera models (closest standard quality 92 to 100, 4 to 28 MP), with random payloads at 5%, 10%, 25%, 50% and 100% of each method's capacity: every message read back (390 of 390), and JPEG Steganalysis flagged JSteg in 22, 26, 26, 26 and 26 of 26, F5 in 0, 1, 9, 26 and 26 of 26 (matrix encoding makes short F5 messages very sparse) and OutGuess in 2, 0, 4, 23 and 22 of the 21 to 23 measurable files. None of the 26 clean originals was flagged; over all 102 camera originals JSteg flags none, F5 7 and OutGuess 2. Writing a 24 MP file takes a few seconds, and F5 embedding 2 to 6 s more.

### Hide in Palette

EzStego: the palette is sorted so that neighbours look alike (along a colour path, or by luminance) and each pixel's position in that order carries one message bit in its lowest bit, so a pixel only ever moves to the neighbouring colour; with a password the bits are scattered instead of running from the first pixel. Writes an 8 bit PNG, reducing true colour images to a palette first (median cut with dithering). Measured on 31 camera photos at 800 x 600 reduced to 256 colours, with random payloads at 5%, 10%, 25%, 50% and 100% of one bit per pixel: Palette Steganalysis flagged the colour path order in 0, 1, 17, 31 and 31 of 31 written from the first pixel and 0, 0, 30, 31 and 31 when scattered, and the luminance order in 1, 2, 14, 31 and 31 and 1, 2, 31, 31 and 31; clean palettes were flagged 0 and 1 times.

### Adaptive Hiding (STC)

Modern content adaptive embedding: each pixel gets a HILL cost (cheap in noisy texture, dear in smooth areas; Li, Wang, Huang and Li, ICIP 2014) and a syndrome trellis code (Filler, Judas and Fridrich, IEEE TIFS 2011) finds the cheapest set of plus or minus one changes whose syndrome is the message, so a change often carries several bits (about 5 at 0.05 bits per value). Only the password, which fixes the pixel order and the code, reads it back. It is here to show where the detectors stop: on 31 camera photos at 800 x 600 with messages of 0.05, 0.1, 0.2 and 0.4 bits per used value (3.75 kB to 30 kB), LSB Steganalysis flagged it in 1, 1, 2 and 1 of 31 (1 clean photo is flagged), against 1, 5, 31 and 31 for the same message written by plain LSB replacement and 1, 1, 1 and 4 for LSB matching; every message read back. The trellis takes about 5 s for 800 x 600 and uses at most 600,000 values.

### Print Tracking Dots

The Xerox DocuColor tracking code (minute, hour, day, month, year and serial number in a 15 x 8 grid with odd parity, as decoded by the EFF) printed over a scanned page as faint yellow dots on a 1 mm lattice and repeated across the page; dots only land on light paper. Measured on 12 simulated scans with text at 300 and 600 dpi: Printer Tracking Dots decoded every field in 12 of 12 for strengths of 20 to 40 levels of blue (10 of 12 at 10 levels and 300 dpi) and found no code on the clean page. The result is saved as PNG: JPEG chroma subsampling erases dots this small (0 to 6 of 12 after quality 90 with 4:2:0), while quality 95 without subsampling keeps them at 600 dpi (12 of 12) but not reliably at 300 (1 to 7 of 12)

### Classic Embedders

Pixel value differencing (Wu and Tsai), BPCS (Kawaguchi and Eason), stealth pnginfo in the alpha channel and the invisible-watermark dwtDct mark, each read back by its Sherloq tool (the watermark at the message's own length, since ASCII text repeats every 8 bits and the blind length search can take that period for the message)
