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
- [Bibliography](#bibliography)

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
- Export both visual and textual results of the analysis
- Extensive online help with explanations and tutorials

## Tools

### General
- __Original Image__: display the unaltered reference image for visual inspection
- __File Digest__: retrieve physical file information, crypto and perceptual hashes
- __Hex Editor__: open an external hexadecimal editor to show and edit raw bytes
- __Similar Search__: browse online search services to find visually similar images
- __Donor Search__: select a suspect region (or the whole image) and a folder of candidate photos; RootSIFT features (Arandjelovic and Zisserman, CVPR 2012), ratio test, one to one matching and a RANSAC similarity find the photo the region was pasted from, outline where it sits there and report how it was scaled and turned (image provenance analysis, Moreira et al., IEEE TIP 2018). On 32 real splices (camera photos, region 15% of the donor width, scaled 0.6 to 1.4, turned up to 20 degrees, saved at JPEG quality 85) searched among 70 photos the donor came first in 15 of 16 textured regions and all 13 strongly textured ones; flat regions (sky, walls) are missed. None of 128 regions from photos outside the folder matched anything (at most 4 chance matches against a threshold of 8)

### Metadata
- __Header Structure__: dump the file header structure and display an interactive view
- __EXIF Full Dump__: scan through file metadata and gather all available information
- __Thumbnail Analysis__: extract optional embedded thumbnail and compare with original
- __Geolocation Data__: retrieve optional geolocation data and show it on a world map
- __XMP Edit History__: the editing record that software writes into the XMP metadata, read from JPEG (including extended XMP split over several APP1 segments), PNG iTXt (also compressed), WebP and any other format by searching for the packet. Reports the creator tool and dates; every save in xmpMM:History with its software, time and changed parts (saves marked /metadata changed only captions, keywords or ratings, saves marked / or /content wrote the image); exports from a layered Photoshop document and raw development; photoshop:DocumentAncestors and xmpMM:Ingredients/Pantry as documents pasted or placed into the image; Photoshop's text history log with the tools that move or replace pixels (clone stamp, healing, paste, transform, generative fill); Camera Raw and Lightroom crop, spot healing and clone areas (drawn on the image with their source) and local brush, gradient and mask corrections; the IPTC digital source type (trainedAlgorithmicMedia and the other generated content values) and generator names; the XMP copies of camera make, model and capture time against the EXIF; history events before the capture time; further packets that belong to other documents. Feeds Claims vs Evidence. On the 102 camera photos of the test set, 25 carry XMP: 6 hold only metadata saves (rating or keyword edits in Camera Raw), 3 were saved by an editor (two Lightroom exports, one Photoshop CC save after raw conversion), the others carry camera or viewer packets with no history; none is reported as composite or generated. XMP is easy to remove or forge: its absence proves nothing
- __Generator Metadata__: the generation recipe that AI image tools store in their output: AUTOMATIC1111 web UI, Forge and SD.Next infotext (PNG parameters chunk, EXIF UserComment in JPEG and WebP), ComfyUI node graphs (prompt and workflow chunks), InvokeAI, NovelAI, Fooocus and SwarmUI JSON, Midjourney descriptions with a Job ID, and stealth pnginfo: the same text hidden in the least significant bits of the alpha channel (or of R, G and B), column by column after a stealth_png/rgb info/comp signature and a 32 bit length, gzip compressed for the comp variants, which survives hosts that strip text chunks. Lists the prompt, negative prompt, seed, sampler, models and LoRAs, the file names of images the recipe loaded, and what it did with them: image to image, inpainting, face swap or face restoration nodes (ReActor, InstantID, PuLID, IP-Adapter FaceID, ADetailer), ControlNet, upscaling; compares the generated size with the image (cropped or resized afterwards) and flags a camera named in the EXIF of a generated image. Feeds Claims vs Evidence. Tested on 8 example images of the ComfyUI_examples repository (all read, including the image to image and inpainting recipes with their source file names), on files written to each tool's documented layout, and with a stealth writer checked bit for bit against an independent port of the extension's writer; no false finding on 502 camera photos and other PNG files

### Inspection
- __Enhancing Magnifier__: magnifying glass with enhancements for better identifying forgeries
- __Channel Histogram__: display single color channels or RGB composite interactive histogram
- __Global Adjustments__: apply standard image adjustments (brightness, hue, saturation, ...)
- __Reference Comparison__: open a synchronized double view for comparison with another picture

### Detail
- __Luminance Gradient__: analyze horizontal/vertical brightness variations across the image
- __Echo Edge Filter__: use derivative filters to reveal artificial out-of-focus regions
- __Wavelet Threshold__: reconstruct image with different wavelet coefficient thresholds
- __Frequency Split__: split image luminance into high and low frequency components

### Colors
- __RGB/HSV Plots__: display interactive 2D and 3D plots of RGB and HSV pixel values
- __Space Conversion__: convert RGB channels into HSV/YCbCr/Lab/Luv/CMYK/Gray spaces
- __PCA Projection__: use color PCA to project pixel onto most salient components
- __Pixel Statistics__: compute minimum/maximum/average RGB values for every pixel

### Noise
- __Noise Separation__: estimate and extract different kind of image noise components
- __Min/Max Deviation__: highlight pixels deviating from block-based min/max statistics
- __Bit Planes Values__: show individual bit planes to find inconsistent noise patterns
- __Wavelet Blocking__: shows averaged noise levels in an image to find noise inconsistencies
- __PRNU Identification__: exploit sensor pattern noise introduced by different cameras (wavelet residuals, ML fingerprint estimate, PCE matching), map regions where the camera pattern is missing, and group an unlabeled folder of photos by source camera
- __Noise Level Function__: camera noise grows with brightness, so every 32 x 32 block's noise (Immerkaer's Laplacian residual on its flat pixels) is compared with the image's own noise curve at the same brightness, not with one global level. A scatter plot shows all blocks against the fitted curve, and regions at least twice as clean (smoothed, upscaled, inpainted, generated) or twice as noisy (pasted from a noisier source) as their brightness predicts are marked as candidates. In camera noise reduction varies with content, so on 102 untouched camera JPEGs 45% got at least one candidate, covering 1.4% of the image on average; a blurred 512 px patch saved at quality 97 was found in 53% of them. A final JPEG save below about quality 95 removes much of the noise this tool reads

### JPEG
- __Quality Estimation__: extract quantization tables and estimate last saved JPEG quality
- __Error Level Analysis__: show pixel-level difference against fixed compression levels
- __Multiple Compression__: aligned double JPEG compression from the double quantization pattern of the DCT histograms. One libjpeg table is fitted to 15 frequencies at once, giving the quality of the earlier save, and a block map marks blocks that lack the pattern (pasted in after the first compression)
- __JPEG Ghost Maps__: highlight traces of different compression levels in difference images
- __JPEG Grid Map__: every pixel votes for the 8 x 8 grid origin whose DCT blocks hold the most zero coefficients, and an a contrario test (Nikoukhah et al., IPOL 2021) decides which grid is real. The main grid gives how many rows and columns were cropped off; windows with no grid (pasted from an uncompressed or resampled source) or a significant other grid (pasted from another JPEG off the 8 x 8 alignment) are mapped. A final JPEG save on the same grid at moderate quality overwrites the evidence
- __JPEG Compatibility__: for PNG, TIFF or BMP files that were a JPEG once. Decoded JPEG blocks keep their DCT coefficients on the quantization lattice up to rounding noise; any later edit moves them off. The grid comes from the JPEG Grid Map, every luminance step is estimated from the coefficients (the largest step whose lattice explains them, following Fan and de Queiroz, IEEE TIP 2003) and matched to a libjpeg quality, and every 8 x 8 block is tested against the lattice with a binomial tail (the compatibility idea of Fridrich, Goljan and Du, SPIE 2001); lone blocks need overwhelming evidence. Measured on 1200 px crops of 102 camera photos saved losslessly after editing a 160 px square: after a quality 80 JPEG (34 photos) quality 80 was found every time and pasted, cloned and blurred squares were marked in 94%, 88% and 82%; straight from the camera (qualities 90 to 98) a JPEG history was found in 83 of 102 and pastes, clones and blurs were marked in 82%, 73% and 22%, because steps of 1 to 3 hide under the rounding noise. False blocks: 1 of 34 and 3 of 102 clean photos had any. A brightness offset changes only the DC coefficient and is invisible; a JPEG file is always compatible with its own last save, so use it on lossless files

### Tampering
- __Contrast Enhancement__: analyze color distribution to detect contrast enhancements
- __Copy-Move Forgery__: use invariant feature descriptors for cloned area detection
- __Composite Splicing__: Noiseprint (Cozzolino and Verdoliva, IEEE TIFS 2020), a CNN that extracts a camera model fingerprint from the noise residual; the blind step clusters its local statistics and maps regions whose fingerprint differs from the rest of the image (pasted from another camera, generated, heavily retouched). Ported from TensorFlow 1 to PyTorch; slow on CPU, seconds on a GPU
- __Image Resampling__: estimate 2D pixel interpolation for detecting resampling traces
- __Dense Copy-Move__: every pixel is matched instead of keypoints, so clones of smooth or weakly textured content, small clones and patches copied to hide an object are found too. Rotation invariant Zernike moments of a 17 px disk describe each pixel; PatchMatch with first order propagation and hashing seeds finds the most similar disk elsewhere; a copied region shows as a smooth (affine) offset field, verified by dense linear fitting (Cozzolino, Poggi and Verdoliva, IEEE TIFS 2015). Both copy and source are marked and paired, with the shift, rotation and scale of the copy. Measured on 102 untouched camera photos at 1.5 megapixels with one planted clone each, JPEG saved at quality 75 to 95: 30 of 33 unscaled clones of 96 px or more on textured content were found, 46 of 72 over all sizes, rotations and 5% scaling on textured content (64 px clones: 4 of 24), and 5 of 102 clean photos showed a false copied pair (a symmetric sun glow, repeated printed text, facade panels). Repeating patterns that match themselves are listed separately. Features are not scale invariant (scaled clones are for Copy-Move Forgery), flat areas cannot be matched, and a 1.5 megapixel image takes about 10 s
- __Glyph Clones__: an edited figure on a scanned or photographed invoice, statement or certificate is usually made by copying digits or letters from elsewhere on the same page, because they then match font, size, colour and blur. Characters are found as connected components of a local threshold (convex blobs and straight bars are dropped), every pair of nearly the same size is compared within a one pixel shift, and the page itself sets the baseline: what its closest genuine repeats differ by, since every genuine character carries its own paper and sensor noise and its own sub pixel position. Pairs below 0.7 times that are listed and shown side by side with their difference. Measured on simulated pages (2.5 to 6 grey levels of noise, 12 pages each of four kinds): 0 false pairs in 48 clean pages, 44 of 48 single pasted characters found when saved lossless; after a quality 90 JPEG 10 of 12 on photo like pages and 8 of 12 on scans, but almost none on very clean pages or after quality 75; on 34 ordinary camera photos 3 showed a false pair. Born-digital pages repeat characters exactly and are reported as not applicable; characters pasted from another document are missed
- __Text Lines__: a word changed on a printed document (a typed over amount, a replaced name or date) is rarely placed with sub pixel accuracy and rarely printed with the same toner and blur as its neighbours. Characters are chained into lines, every character's bottom is measured to sub pixel precision from the grey levels, a robust baseline (started from a Theil Sen line, Tukey weights, so descenders and a moved word do not pull it) is fitted per line, and each word's baseline offset and tilt are compared with the words beside it, its ink darkness and edge sharpness with the six nearest words, lines above and below included, so page curl, defocus and uneven light cancel. The page's own spread sets the scale; words beyond 6 robust sd (and a minimum of 0.5 px, 0.6°, 5% darkness or 8% sharpness) are flagged. Simulated pages (16 to 27 px characters): 0 false words of 5623 on scans; one word moved down by 0.75 px found 9 of 10 times, by 1.5 px 10 of 10, tilted 1° 10 of 10, printed 20 grey levels darker or with 0.5 px more blur 10 of 10. Printed and then photographed with perspective, page curl, a defocus gradient and uneven light: 2 false words of 8004 on 30 pages, a 1.5 px shift found 28 of 30, a 1° tilt 27 of 30. 2 of 34 ordinary camera photos without text got a flag. Symbols that genuinely sit off the baseline (bullets, chevrons, quotes) and text added in a separate pass (stamps, forms filled in later) stand out too
- __Halftone Screen__: a scan of printed matter (magazine, newspaper, printed photo, brochure, colour copy) carries the printer's dot screen as a few sharp, isolated peaks in the power spectrum. The page's screen is found from the averaged block spectrum (Welch's method; lines through the centre from straight edges and the 8 px JPEG grid are rejected), then every 64 px block (half overlapping) is scored by how far its power at the screen's fundamental frequencies rises above the power at the same radius. Screen strength depends on tone (paper white and solid ink have no dots), so each block is compared with the page's own blocks of the same ink coverage. Blocks where the screen is gone (pasted after scanning, retouched with smoothing) and blocks whose strongest periodic structure lies where the page has none (cut from another print) are marked when two or more touch. The screen's period and angle are reported, with lines per inch when the file states its resolution. Measured on 36 camera photos printed in simulation (clustered dot, period 4.5 to 8 px, 0 to 75°, scanned with blur and noise, JPEG 90) with a 160 px region changed: a region pasted from the unprinted photo found 32 of 36 times, one cut from another print (other period and angle) 25 of 36 (15 at JPEG 75), one smoothed with a blur 30 of 36; 1 of 36 untouched pages showed a false mark; a screen was never reported in the 36 photos themselves. Colour prints (four screens at 0, 15, 45, 75°): 23, 26 and 26 of 36, with 2 of 36 untouched pages marked. Solid ink beside paper (signs, logos) has no dots and can be marked; a print made from an already edited file has the screen everywhere and shows nothing


### Various
- __Median Filtering__: detect processing traces left by nonlinear median filtering
- __Illuminant Map__: the light colour of every cell, from its greyest pixels (Yang, Gao and Li, CVPR 2015) or the gray edge estimate, shown as colour, angle to the whole image, or disagreement with neighbouring cells. A pasted object lit by other light, or recoloured to blend in, tends to disagree with its surroundings; surface colours also move the estimates, so test a suspicious object with Region Test. On the benchmark's six test photos (18 forgeries per type) its pixel AUC was 0.75 on splices and 0.60 on recoloured regions, against 0.66 and 0.51 for Noiseprint
- __Dead/Hot Pixels__: find isolated pixels that disagree with all their neighbours (colour channels and luma), repair them, and compare their positions with another photo or a folder: the number of shared positions is tested against the Poisson count expected by chance, so shared sensor defects link a photo to a camera
- __Stereogram Decoder__: decode 3D images concealed in crossed-eye autostereograms
- __Shadows & Perspective__: mark cast shadows, reflections in a flat mirror or water surface and parallel edges, then check that one light source explains every shadow, one mirror every reflection (lines from reflected to real points share the vanishing point of the mirror's normal, O'Brien and Farid, ACM TOG 2012) and each set of edges meets at one vanishing point. When the file has a capture time and GPS position, the sun's position at that moment (NOAA solar equations) is compared with the light direction the shadows imply, using the EXIF focal length, vertical edges for the camera tilt and the EXIF compass heading for the azimuth. When the three line sets follow perpendicular scene directions (two walls and the vertical), their vanishing points give the camera's focal length and optical centre (Caprile and Torre, IJCV 1990), with Monte Carlo uncertainty from the click tolerance. An optical centre far from the image centre means an off centre crop or lines taken from different photos (the principal point test of Johnson and Farid, IWDW 2007); a focal length longer than the EXIF 35 mm equivalent predicts gives the crop factor, a shorter one is impossible for that camera. In simulation with four long edges per direction and 1 px click noise the focal length is within 2% (median), a corner crop keeping 75% of the frame is flagged in 72% of scenes, and 2 of 199 uncropped scenes are falsely flagged
- __CFA Traces__: a Bayer sensor sees green on half the pixels and demosaicing interpolates the rest, so a linear prediction from the four green neighbours fits the interpolated lattice far better than the acquired one. Per block, the log ratio of the two prediction error energies, turned into a probability by a two component mixture (Ferrara, Bianchi, De Rosa and Piva, IEEE TIFS 2012), marks regions without the trace (pasted from a resized or blurred source, synthesized) and regions carrying it on the other lattice (pasted at an odd offset). JPEG below about quality 95 and resizing erase the trace from the whole image; the tool reports when that happened instead of showing a meaningless map
- __Chromatic Aberration__: a lens scales the red and blue images slightly against the green one about its optical centre, so each colour channel's shift grows with the distance from that centre and points along the radius. The shift is measured block by block to hundredths of a pixel (iterative Lucas Kanade on contrast normalized channels), one radial model per channel is fitted with robust weights, and each block's departure is shown as a robust z score and as arrows (measured against model). A region pasted from elsewhere keeps the shifts of the place it came from (Johnson and Farid, ACM MM&Sec 2006). Works through JPEG compression; many cameras correct the aberration before saving, and the tool says when too little is left to test
- __Spectral Fingerprint__: image generators and upscalers leave periodic patterns in the noise residual that the eye never sees: a decoder or upsampling layer repeats its grid every 2, 4 or 8 pixels and puts sharp peaks into the power spectrum. The residual (image minus a 3x3 median) is cut into Hann windowed tiles of 256 px, the tile spectra are averaged and whitened by a median background, and the peaks standing far above it are listed with their period (Corvi, Cozzolino, Zingarini, Poggi, Nagano and Verdoliva, ICASSP 2023). Peaks on the 8 pixel grid are only reported as suspicious when no JPEG history explains them. A local map measures the energy at the found frequencies in sliding windows, so a generated or upscaled region pasted into a camera image lights up
- __JPEG Dimples__: many camera encoders compute the DCT with a floor or ceiling instead of rounding, which leaves one slightly darker or brighter pixel at the upper left of every 8 x 8 block (Agarwal and Farid, IEEE WIFS 2017). The residual of every block is averaged per pixel position and a t statistic picks out the dimple, down to about 0.2 grey levels on a 1 MP image; its position gives the JPEG grid and how many rows and columns were cropped off. Windows of 128 px then show how much of the dimple each region keeps: pasted, generated, resampled or retouched content lacks it, and content pasted from another JPEG carries it on another grid. libjpeg and most editors round to nearest and add no dimple, so the camera's dimples survive a high quality resave; resizing erases them, and many phones never make them
- __Light Direction__: trace the outline of rounded matte objects (a cheek, an arm, a ball, a bottle) with a few clicks. Along an outline the surface normal lies in the image plane, so the shading just inside it fixes the light direction in that plane by least squares (Johnson and Farid, ACM MM&Sec 2005). Each clicked point snaps to the strongest edge within 4 px, brightness is extrapolated to the outline from 2 to 6 px inside, and points in the attached shadow are dropped. Objects photographed together share one light; outlines whose light departs from the common direction by more than the tolerance plus twice their own uncertainty are marked. On rendered spheres with texture, specular highlights, JPEG compression, 2 px click jitter and outlines covering 120 degrees, the median error is 4 degrees (90% under 11). Only the direction in the image plane is measured; shiny or textured surfaces, interreflections and nearby lamps bend it
- __Object Heights__: mark the horizon (two points), optionally two or more vertical edges for a tilted camera, and the base and top of people or objects standing on the same ground. Single view metrology (Criminisi, Reid and Zisserman, IJCV 2000) gives every height in units of the camera height, or in metres once one object's height is set; click errors are propagated by Monte Carlo into an uncertainty. Objects outside an expected range (adults: 1.5 to 2.05 m) are marked, the typical sign of a person pasted at the wrong scale or position. In a simulated camera with 1 px click noise heights come out within 3 cm, and a person pasted 35% too large reads 2.34 m. Needs flat common ground; sitting, leaning or raised people read wrong
- __Eye Highlights__: for each eye, click around the iris edge and then on the reflection of the main light. The cornea is a spherical mirror, so the highlight's position relative to the fitted iris ellipse gives the light's 3D direction (Johnson and Farid, Information Hiding 2007); a tilted eye gives two candidates and the check keeps the one that agrees. Eyes whose light departs from the common direction by more than the tolerance are marked: a face pasted from another photo usually keeps its own highlights. On simulated eyes with a 20 px iris radius and 0.5 px click error the median error is 3 degrees for eyes facing the camera and 8 degrees when gazes vary by up to 8 degrees; small eyes (10 px) give 20 degrees or more, so only gross disagreements count there
- __Plane Rectification__: click the four corners of a rectangle of known size on a flat surface (a sheet of paper, a license plate, a sign, a door) and get a straight-on view of the whole plane, a grid on it and real distances between points on it (metric rectification, Liebowitz and Zisserman, CVPR 1998). With only the width known, the height follows from the perspective (square pixels, centred lens, EXIF or estimated focal length). Any other outline that should be a rectangle on the same plane (a text box, a poster, a label) is tested for right angles after rectification: text or graphics pasted onto a sign rarely follow its perspective (Conotter, Boato and Farid, ICIP 2010). Click errors are propagated by Monte Carlo. In simulation with 1 px click noise distances are within 0.15% (median, the stated uncertainty is calibrated), the estimated height within 0.8%, no genuine second rectangle of 300 is flagged, and a box pasted with a perspective 5 or 10 degrees off is flagged in 55% or 84% of scenes
- __Lens Distortion__: a lens bends straight lines more the farther they lie from the optical centre, and one coefficient (division model) holds for the whole photo, so every edge that is straight in the world must straighten with the same coefficient. Click points along such edges (building corners, frames, poles, the horizon): each edge gets the coefficient that makes it straightest, measured as the clicked points' distance from the straightened line mapped back into the photo, with Monte Carlo uncertainty from the click noise. Edges are combined by inverse variance weighting; the worst edge beyond the tolerance (3 sd) is removed and the rest compared again while a majority remains. Curves drawn on the photo show each edge's own and the common coefficient; the optical centre can be searched for cropped photos. Simulated 4000 x 3000 photos with 5 edges of 800 to 2000 px clicked at 7 points with 1 px noise: coefficient error median 0.003; 3 of 500 genuine edges flagged (per edge errors over sd: sd 1.03); an edge pasted from another place in a photo with the same lens found 31 to 33 of 41 times when moved 0.4 to 0.6 half diagonals (12 to 23 of 31 at 0.2 to 0.4, rarely below), an edge from an undistorted or corrected photo found 78 of 100 (k = -0.08) to 92 of 100 (k = -0.2). Phones and many cameras correct distortion in the camera, which leaves nothing to compare
- __Blur & Sharpness__: the blur width and the sharpening halos of every clean edge, cell by cell. Blur width from the gradient an edge loses when blurred again (Zhuo and Sim, 2011), converted to pixels with a table computed for sampled step edges (within 0.1 px of the true Gaussian width from 1 to 3 px on test edges); sharpening from the bright and dark rims unsharp masking leaves on each side of an edge, relative to the edge step. Cells without edges are filled from measured neighbours and every cell is compared with the median of a 21 x 21 cell window, so depth of field that changes smoothly over a scene stays quiet while an object with other focus stands out. Views: deviation maps, blur width, rim height, and the measured edges coloured by blur. On 20 photos of the benchmark (6 test images and 14 camera photos, PNG and JPEG 90) the blur map's pixel AUC was 0.80 on splices (Wavelet Blocking 0.63, Min/Max Deviation 0.61, ELA 0.57), 0.67 on regions blurred by 1 to 2.5 px (Min/Max Deviation 0.73) and 0.48 on sharpened regions; the sharpening map reached only 0.59 on sharpened regions (ELA 0.73). Image level AUCs were about 0.5: it localizes, it does not decide whether a photo is edited. Both maps are Region Test detectors

### Evidence
- __Region Test__: outline the area you suspect; every selected tool runs once and the region's mean score is ranked against the same shape placed everywhere else in the image, giving one p value per tool and a combined (Bonferroni) verdict
- __Blind Spots__: plants small synthetic edits of a chosen kind across the image, reruns the tools and colours every cell green where the edit would have stood out and red where the tools are blind, so a clean map can be read as evidence only where it is green
- __Calibrated Scores__: point it at clean photos from the same camera or app; each tool's score for the questioned photo becomes a conformal p value (the share of clean photos scoring at least as high), with an exact false alarm guarantee when the references are comparable, plus warnings when size or JPEG quality differ
- __Processing History__: orders the clues into a timeline, oldest first: earlier JPEG compression and its quality, cropping (from a shifted 8x8 block grid), upscaling (from interpolation periodicity), the final save with its quantization tables and chroma subsampling, and the EXIF software; each step carries its evidence and strength, and the report lists what the checks cannot see
- __Encoder Signature__: parses the JPEG marker structure (quantization tables, standard or optimized Huffman tables, progressive coding, chroma subsampling, restart interval, application segment order, comments, data after the end of image) to tell which kind of software wrote the file last, and ranks a library of reference signatures you build from files of known origin
- __Claims vs Evidence__: one table lining up what the metadata claims (camera, original file, capture time, place) against the checks that confirm or contradict it: encoder signature, processing history, embedded preview versus main image, stored versus actual dimensions, modification versus capture time, GPS versus camera clock, scene light versus the sun, Content Credentials, XMP edit history; exports an HTML report. Scene light versus the sun: the exposure settings give the scene's light level (EV at ISO 100 = log2(N^2 / t) minus log2(ISO / 100), plus the exposure compensation; full sun about 15, heavy overcast 12, night street scenes 7 to 8 in the usual exposure tables), the claimed time and GPS position give the sun's elevation, and an exposure of EV 11 or more with the sun over 6 degrees below the horizon, or EV 14 or more with the sun below it, is reported as inconsistent (time, date, place or zone edited, or a wrong clock). Measured on the 15 camera photos of the test set that carry GPS and exposure data: all consistent at their stored time; with the clock moved by 12 hours, all 6 taken in daylight (EV 11 or more) are flagged, and 2 to 5 of 15 with shifts of 6 or 9 hours. Night and indoor photos cannot be caught this way (a dark exposure fits any hour)
- __Content Credentials__: reads the C2PA manifest embedded in a JPEG, PNG, WebP or TIFF file without any C2PA library: signer, software, declared source (camera capture or AI generated), recorded edit actions and ingredients. It recomputes the signed SHA-256 data hash, so a file changed after signing is caught, and checks the COSE signature when the optional `cryptography` package is installed. The signer's certificate is not checked against a trust list

### Steganography
- __Hidden Data__: walks the file container (JPEG segments, PNG chunks, GIF blocks, WebP chunks, BMP layout) and reports what no decoder shows: files and text appended after the end marker (with phone MPF images, motion photo videos and known trailers named as such), files stored inside metadata segments, images that are also ZIP archives, unknown or private segments and chunks, comments and text chunks (base64 or hex blobs flagged), bytes between segments, PNG chunk checksums that no longer match, data after the end of the compressed pixel stream, rows below the declared PNG height, invalid row filter bytes, messages spelled by the sequence of PNG row filter types (each row's filter is the encoder's free choice and leaves the pixels unchanged; read as the lowest bit of each type, type other than None, two bits per type or one of two used types, either bit order, and reported only for a file signature or worded text: none of 510 PNG encodings of the 102 test photos by OpenCV and Pillow, default, optimized, fast and palette, gave a finding), and BMP header gaps or nonzero row padding. Every finding with data can be saved
- __Hidden Content__: content stored in the pixels but invisible on screen. A random colour map gives every exact value its own colour (per channel, alpha, palette index or full colour), so text drawn one level off its background stands out; faint marks on uniform backgrounds are also found automatically. Further views show the colours stored under fully transparent pixels, amplified small differences, equalized channels, and the full height of a PNG whose header hides rows; palette images are checked for used entries with identical colours
- __LSB Steganalysis__: estimates how much of each channel's lowest bit plane carries a message, with RS analysis (Fridrich, Goljan and Du, ACM MM&Sec 2001) and sample pair analysis (Dumitrescu, Wu and Wang, IEEE Trans. Signal Processing 2003); both must agree to flag. A sliding chi square attack (Westfeld and Pfitzmann, Information Hiding 1999) shows where a message written in row order ends, and a block map shows where a message that does not fill the image sits. Detects LSB replacement from about 0.06 bits per pixel; LSB matching is not detected. JPEG files are reported as not applicable
- __LSB Extraction__: reads the bit stream of every common layout (bit plane 1, 2 or both, single channels and RGB, BGR, RGBA orders, rows or columns, either bit order) from the file's stored samples, alpha and palette indices included, and lists those that start with a file signature (PNG, JPEG, ZIP, PDF, 7z, RAR, ELF and others), readable text, or a length header followed by either. The payload is cut at its header length or the end of the embedded file and can be saved; any layout can also be read by hand
- __JPEG Steganalysis__: recovers the quantized DCT coefficients from the decoded luminance and the file's own table (with a check that they sit on the 8 pixel grid), runs the chi square attack on the coefficient pairs to find JSteg style embedding and how far it reaches, and estimates F5 style shrinkage by calibration (Fridrich, Goljan and Hogea, Information Hiding 2002): crop 4 pixels, quantize again, and fit the stego histogram of the low frequency modes. On simulated embedding the beta estimate is within 0.03 of the truth. OutGuess, which corrects the histogram and so escapes both, is attacked through the block borders (Fridrich, Goljan and Hogea, ACM MM&Sec 2002): its changes add discontinuities across the 8x8 borders, and a second simulated full embedding adds fewer of them to an image that already holds a message, compared against the calibrated image. The score tracks the share of the capacity used (0.21, 0.45 and 0.89 for a quarter, half and full message over 102 photos at quality 50 to 90); it flags 97% to 100% of half capacity messages and 1% of the clean covers. Of 102 original camera JPEGs (mostly quality 95 and up, where a message barely moves the borders), 73 are measurable and 2 cross the flag (0.31 and 0.67). For JPEG files the luminance plane is read straight from the decoder, before color conversion, which brings the coefficients closer to the integers. Model based and modern adaptive methods (nsF5, J-UNIWARD, UERD) are not detected
- __Palette Steganalysis__: for GIF, 8 bit PNG and other palette files (and true colour files with at most 256 colours), tests the lowest bit of each pixel's position in three palette orders: by luminance, along a short path through the colours (greedy nearest neighbour from the darkest, an approximation of how EzStego sorts its palette, Westfeld and Pfitzmann, Information Hiding 1999) and the stored index. Sample pair, RS and chi square tests run on each position plane, and the extraction of LSB Extraction reads it, so short messages that hide from the statistics are still found when they are text or a known file. The palette itself is checked for unused entries, text in its bytes, entries of the same colour, and an order that looks random, as a Gifshuffle permutation leaves (some quantizers also leave unordered palettes, so this is a hint only). Measured on 72 quantized camera photos (median cut, maximum coverage, octree; 64 to 256 colours; GIF and PNG) with simulated embedding at random positions: 1 clean image flagged (rate 0.16); 0.25 bits per pixel found in 70 to 72 of 72 for each order, 0.5 and full rate in 72 of 72, 0.1 in 8 to 18 of 72. On the fixed web palette, dithering between cube neighbours looks like embedding, so only rates above 0.65 count there: 0 of 24 clean flagged, full rate found in 20 to 24 of 24, half rate in 3 to 4 of 24. Text written into unused entries was found in 26 of 26, and a random permutation of the palette was reported as unordered in 95 of 96 (but also 37 of 72 clean palettes, all from maximum coverage or octree quantizers). A tool whose palette sort differs from these three orders is not covered
- __Printer Tracking Dots__: colour laser printers and copiers print a faint grid of yellow dots over every page that encodes the printer's serial number and often the date and time (the Machine Identification Code). On a colour scan the tool enhances yellow against the paper ((R + G) / 2 - B above the local background), detects the small dots, fits their lattice (most frequent neighbour displacements, refined outwards by least squares), samples every lattice cell on paper and folds the repeating pattern into one tile by majority vote over its repeats, so dots lost under text or toner are restored. The tile is then read as a Xerox DocuColor pattern (15 x 8 dots with odd parity in every row and column, as in the EFF decoder) in every rotation and offset; a window that passes all parity checks, or passes after one repaired bit, gives minute, hour, day, month, year and serial number. Other manufacturers' patterns are shown as the folded tile with their pitch, not decoded. A mirrored scan reads mirrored (parity cannot tell left from right). Measured on simulated scans only (no real printouts were available): pages of text with a DocuColor grid of 0.1 mm yellow dots at 1 mm pitch, repeated every 20 x 12 cells, scanned with blur, noise and JPEG 90 at 600 dpi: pattern found and decoded correctly on 19 of 20 pages, 20 of 20 rotated 1.5 degrees, 19 of 20 rotated 90 and 180 degrees, 19 of 20 with a highlighter stripe and yellow specks, 16 of 20 with fainter dots (blue lowered by 30 instead of 40) and 9 of 20 at 1200 dpi on a small page with few repeats. No pattern was reported on 200 clean pages. Not found: fainter dots still (2 of 20 at 20), 300 dpi scans (0 of 20) and JPEG 75 (1 of 20), whose colour subsampling erases dots this small
- __Invisible Watermark__: Stable Diffusion's reference scripts and the diffusers SDXL pipeline mark every image they save with the open source invisible-watermark package (method dwtDct): the U chroma channel is reduced to the LL band of a Haar wavelet, cut into 4 x 4 blocks, and in each block the largest coefficient is quantized to a remainder of 9 (bit 0) or 27 (bit 1) modulo 36, block k carrying bit k of the message, repeated. The tool reads every block's vote, scores every message length from 8 to 256 bits by how strongly the blocks of each bit agree, reads the bits (with a split between the groups, since quantizing down often hands the maximum to another coefficient so zeros vote only about 55 percent) and matches the known messages: 0xB3EC907BB19E (Stability AI generative-models and diffusers SDXL) and the bytes "StableDiffusionV1" (CompVis txt2img), by a two proportion z test that tolerates misread bits. Cropped images are searched over every 8 pixel grid offset and the bit shift a crop leaves between block rows; that search is confirmed by the quantization residue (on the true grid far more blocks sit on the 36 step levels than on the other 63 offsets). A length that only reflects natural column structure is rejected the same way. Measured on simulated marks (the package itself was not installed; its embedding was reimplemented from its source) in 30 camera photos at 512, 768 and 1024 pixels, a third each with the SDXL message, the SD v1 message and a random 32 bit message: lossless, mark found 30 of 30, generator named 20 of 20, every bit right 22 of 30; cropped by 8 x 16 pixels 30 of 30 found and 19 of 20 named; cropped by 3 x 5 pixels 30 of 30 found and 20 of 20 named; JPEG 95 5 of 30; JPEG 90, JPEG 75 and resizing to 90 percent 0 of 30. No mark was reported on any of the 30 unmarked photos under any of these operations, nor on 102 camera photos at four sizes, half of them JPEG 90. The mark is therefore evidence only for images saved losslessly by the generator; its absence means little. Other watermarks (dwtDctSvd, rivaGan, Stable Signature, SynthID) are not detected
- __PVD Steganalysis__: pixel value differencing (Wu and Tsai) hides more bits where the image is busy: pixels are taken in pairs, the difference of each pair falls in a range of a fixed table (widths 8, 8, 16, 32, 64, 128) and is replaced by the range's lower bound plus the next message bits, so the embedded pairs' differences spread evenly over their range and the difference histogram turns into steps (Zhang and Wang). The tool fits that flattening: the histogram of the embedding pairs (pixels 0 and 1, 2 and 3, ...) against two references that keep their natural shape, the pairs shifted by one pixel (leaving out pairs across an 8 pixel JPEG block edge) and the perpendicular pairs, with nuisance terms for a wider or blurrier spread and a z score inflated by the excess scatter; the smaller of the two estimates counts, since each reference alone is biased on some images (chroma subsampling, anisotropy). Every channel and the three interleaved, row and column order, the usual and a finer table (widths 2, 2, 4, 4, 4, 8, ...) and the leading 5 to 50 percent of the pairs are tested, and the message is read out of every layout (the falling off check repeated, bits most significant first) and checked for a file signature or text. Measured on 102 camera photos at 512 to 1024 pixels, half saved once as JPEG 90, a seventh converted to gray: none flagged. On 24 of them with simulated PVD (channel, order and table varied; random bytes in half, plain text in the other half): random bytes found 12 of 12 down to a tenth of the capacity, 10 of 12 at 5 percent and 5 of 12 at 2 percent; text read 12 of 12 at every rate down to 2 percent. The layout was named right in 18 to 21 of 24 above 5 percent. Messages written in another pair order (random, or zigzag on an odd width; zigzag on an even width gives the same pairs), with another table or encrypted and short are not found; any lossy saving destroys a PVD message
- __BPCS Steganalysis__: bit plane complexity segmentation (Kawaguchi and Eason) hides data in every bit plane, not only the lowest: each plane (usually in Gray code) is cut into 8 x 8 blocks and every block whose complexity (changes between neighbouring bits, over the 112 possible) reaches a threshold alpha0 is overwritten with 64 message bits, simple message blocks being conjugated with a checkerboard. Random message blocks have complexity near 0.5, so the natural blocks just above alpha0 disappear. For every channel, Gray code and plain binary planes and every alpha0 from 0.2 to 0.46, the blocks in the 8 complexity steps above the threshold are compared with the trend of the two groups of 8 below it (groups of 8 because whole line patterns pile up on multiples of 8), allowing for the random blocks that land there; three planes emptied at the same threshold make a detection. The complex blocks are also read out as BPCS reads them (planes from the lowest, raster order, conjugation undone for blocks above 1 - alpha0) with every threshold, and checked for a file signature or text. Measured on 102 camera photos at 512 to 1024 pixels, half JPEG 90, a seventh gray: none flagged. On 24 of them with simulated BPCS (alpha0 0.25, 0.3, 0.36, 0.4; Gray code and binary): random data filling every complex block found 12 of 12 (alpha0 named right in 8), text read 12 of 12 at every length down to a tenth of the capacity. Not found: random or encrypted data filling only part of the capacity (0 of 12 at half), since BPCS fills the noisy low planes first, where replacing noise by noise leaves no trace, and text that only fills part of the capacity is found by reading, not by the statistics. Tools with another block order or a stored conjugation map in another layout are not read
- __Text Steganography__: images carry text (file name, EXIF descriptions and the Windows XP tags, IPTC, every XMP property, PNG text chunks, JPEG and GIF comments), and text can hold a message nobody sees. Every field is read, the raw bytes are also scanned for the UTF-8 forms of invisible characters (so text in segments no parser reads is found too), and five carriers are decoded: Unicode tag characters (ASCII smuggling, the trick used to slip hidden instructions to language models), runs of variation selectors (one byte per selector, Paul Butler 2025), zero width characters (StegCloak streams read, or reported as encrypted when they are, and any two to four symbol binary, separator or base 4 encoding found by trying every symbol assignment), SNOW trailing whitespace (plain or with its Huffman table) and homoglyph substitution (Cyrillic or Greek letters inside Latin words). Normal uses are explained, not flagged: a byte order mark, emoji joined by U+200D, joiners in Arabic or Indic text, single variation selectors, emoji subdivision flags. Each scheme is checked against an independent encoder; 8,634 images (camera photos, generated and benchmark images) gave no finding. Encrypted payloads cannot be read, and hiding in ordinary visible text (word choice, acrostics) is not detected
- __Hidden Codes__: a QR code or barcode written into a low bit plane, into the alpha channel or into the parity of palette indices is invisible in the picture and plain in the right view. The image, each channel, bit planes 0 to 3 of every channel and all planes of a varying alpha channel (each also inverted, since a code stored with 1 for dark modules shows reversed), palette index parity and a contrast residual are searched with OpenCV's QR detectors and its 1D barcode detector (at full, half and quarter size, since it only reads bars of a certain width; only in the image and the exact bit planes, and only when the scan lines across the bars agree at six heights, since striped texture in camera photos passed EAN and UPC check digits: real bars score 0.99 and more, those misreads 0.67 and less); each decoded code is reported with its view and outlined there, and a code seen only outside the plain image is marked hidden. On 40 camera photos at 1600 x 1200 every QR code with modules of 2 or 3 pixels was found in the lowest plane of a colour channel, stored inverted, in plane 2 and in the alpha channel, and visible codes were reported as visible (40 of 40 each); codes with one pixel modules, too fine for the detector, are found by matching the QR finder pattern exactly in the bit planes and enlarging that region (40 of 40 in plane 0 or 1). Codes added to textured areas at a few levels of contrast (6 of 30 at 8 levels). None of 426 other images (camera photos, generated and benchmark images) gave a code, nor the 102 camera photos at full size. About 4 seconds per 2 megapixel image

### Hiding
Tools that hide data in the loaded image, under the Hiding group and the Hide menu. Each shows the result against the cover (or the changed pixels amplified), saves it, and has a Verify button that runs Sherloq's own detector for the method on the result, so every method doubles as a test of its detector.
- __Hide QR Code__: a QR code or an EAN-13 barcode written into one bit plane of the red, green, blue or alpha channel (an added alpha channel of 255 and 254 is opaque to the eye), stored with light or dark modules as 1, in the most textured area of the picture or at a chosen place. Measured on 30 camera photos at 1200 x 900: QR codes with 3 pixel modules in red plane 0, green plane 1 inverted, blue plane 3 and the alpha channel, and with 1 pixel modules in red plane 0, were all found by Hidden Codes (30 of 30 each). EAN-13 barcodes need bars of 4 pixels (30 of 30; 11 of 30 at 3 pixels, so the tool uses at least 4)
- __Hide LSB Message__: a message or a file in the lowest bits in the plain layouts simple tools use (RGB, BGR or one channel, bit 1, 2 or both, rows or columns, either bit order, optional 4 byte length), by replacing the bits or by LSB matching, which adds or subtracts one at random instead (Sharp, Information Hiding 2001) and defeats the pair based LSB attacks. LSB Extraction read back 500 byte messages in all 18 channel, bit and order layouts tried on 30 camera photos
- __Hide with Password__: the message (with a magic and length header) scattered by LSB matching over pixels chosen by a SHA-256 seeded permutation of the password, so no fixed layout reads it; Reveal reads it back. On 30 photos the right password read every message and a wrong one read nothing
- __Hide Image in Image__: the top 1 to 4 bits of a second picture kept in the cover's lowest bits; the cover changes by at most 2 to 16 levels and the hidden picture appears in the low bit planes (Bit Plane Values) or, stretched, after Verify
- __Faint Overlay__: text or a QR code added at one to a few levels of brightness, invisible at a glance and plain after a contrast stretch (Hidden Content). A QR code raises its light modules and quiet zone, so it has a clean border, and goes in the flattest areas that are not clipped (blown out sky takes no extra brightness), trying up to 24 until Hidden Codes' contrast view of the whole image decodes it. With 3 pixel modules on 31 camera photos at 1200 x 900 a code was placed and then found by Hidden Codes in 4 at 2 levels, 12 at 3, 14 at 4 and 18 at 6 levels (a few seconds each); sensor noise and texture defeat the others, and the tool says so
- __Hide in Text Field__: the message hidden inside the text of a PNG iTXt chunk or a JPEG comment, which reads normally: Unicode tag characters, emoji variation selectors (Paul Butler's byte per selector scheme), zero width binary, StegCloak's unencrypted format, SNOW trailing whitespace or Cyrillic homoglyphs. Every scheme is read back by Text Steganography, in PNG and JPEG
- __Append Hidden File__: text or a file appended after the end of the image data, optionally as a ZIP archive that unzip tools open straight from the image; Hidden Data finds it
- __Print Tracking Dots__: the Xerox DocuColor tracking code (minute, hour, day, month, year and serial number in a 15 x 8 grid with odd parity, as decoded by the EFF) printed over a scanned page as faint yellow dots on a 1 mm lattice and repeated across the page; dots only land on light paper. Measured on 12 simulated scans with text at 300 and 600 dpi: Printer Tracking Dots decoded every field in 12 of 12 for strengths of 20 to 40 levels of blue (10 of 12 at 10 levels and 300 dpi) and found no code on the clean page. The result is saved as PNG: JPEG chroma subsampling erases dots this small (0 to 6 of 12 after quality 90 with 4:2:0), while quality 95 without subsampling keeps them at 600 dpi (12 of 12) but not reliably at 300 (1 to 7 of 12)
- __Classic Embedders__: pixel value differencing (Wu and Tsai), BPCS (Kawaguchi and Eason), stealth pnginfo in the alpha channel and the invisible-watermark dwtDct mark, each read back by its Sherloq tool (the watermark at the message's own length, since ASCII text repeats every 8 bits and the blind length search can take that period for the message)


# Screenshots
<p align="center">
  <img src="screenshots/0_general.png" alt="General"/>
  <br><b>General</b>: Original Image, Hex Editor, File Digest, Similar Search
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
$ uv pip install -r gui/requirements.txt
```

Noiseprint (used by Composite Splicing) runs on PyTorch. On Linux the default PyTorch wheel also downloads several GB of CUDA libraries; if you have no NVIDIA GPU, install the CPU build first:

```console
$ uv pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Some experimental AI-backed tools need additional packages. Install them only if you plan to use those tools:

```console
$ uv pip install -r gui/requirements_ai_solutions.txt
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
$ uv pip install pytest
$ python -m pytest tests
```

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
- `tools/`: analysis widgets grouped by toolbox category (`general`, `metadata`, `inspection`, `detail`, `colors`, `noise`, `jpeg`, `tampering`, `various`).
- `paths.py`: centralized access to icons, models and bundled native helpers so code no longer depends on launching from `gui`.

Large bundled assets and third-party research components remain under `gui/icons`, `gui/models`, `gui/noiseprint`, `gui/pyexiftool`, `gui/butteraugli`, `gui/ssimulacra` and optional `gui/TruFor_main`.

See [docs/project-structure.md](docs/project-structure.md) for a contributor-oriented map.

# Updates
When a new version is released, update the local working copy with Git or by downloading the latest source, then refresh the environment from the Sherloq root folder:

```console
$ uv pip install --upgrade -r gui/requirements.txt
```

If you installed the optional AI dependencies, refresh them too:

```console
$ uv pip install --upgrade -r gui/requirements_ai_solutions.txt
```

# Recommended Resources for Getting Started
- Paper with practical examples and thoughtful analysis for techniques that have since been implemented in Sherloq: "A Picture's Worth: Digital Image Analysis and Forensics" ([Neal Krawetz](https://www.hackerfactor.com/)) [[paper](http://blackhat.com/presentations/bh-dc-08/Krawetz/Whitepaper/bh-dc-08-krawetz-WP.pdf)]
- Thesis with practical examples and thoughtful analysis for using the "JPEG Ghosts", "Image Resampling" and "Noise Wavelet Blocking" tools implemented in Sherloq. This work also offers insights towards the use and reliability of AI driven approaches in Digital Image Forensics. ([UHstudent](https://github.com/UHstudent)) [[paper](https://github.com/UHstudent/digital_image_forensics_thesis/blob/main/Thesis%20text_Digital%20Image%20Forensics-A%20Comparative%20Study%20between%20AI%20and%20traditional%20approaches.pdf)]

# References for Algorithms Implemented in Sherloq
- Image Resampling: "Exposing Digital Forgeries by Detecting Traces of Re-sampling" (Alin C. Popescu and Hany Farid) [[paper](https://farid.berkeley.edu/downloads/publications/sp05.pdf)]
- Dense Copy-Move: "Efficient Dense-Field Copy-Move Forgery Detection" (Davide Cozzolino, Giovanni Poggi, Luisa Verdoliva), IEEE TIFS 10(11), 2015 [[doi](https://doi.org/10.1109/TIFS.2015.2455334)]
- Glyph Clones: "An Evaluation of Popular Copy-Move Forgery Detection Approaches" (Vincent Christlein, Christian Riess, Johannes Jordan, Corinna Riess, Elli Angelopoulou), IEEE TIFS 7(6), 2012 [[doi](https://doi.org/10.1109/TIFS.2012.2218597)]; "Fast Noise Variance Estimation" (John Immerkær), Computer Vision and Image Understanding 1996 [[doi](https://doi.org/10.1006/cviu.1996.0060)]
- Text Lines: "Text-line examination for document forgery detection" (Joost van Beusekom, Faisal Shafait, Thomas M. Breuel), IJDAR 16, 2013 [[doi](https://doi.org/10.1007/s10032-011-0181-5)]
- Halftone Screen: "Digital Halftoning" (Robert Ulichney), MIT Press 1987, ISBN 9780262210096; "The use of fast Fourier transform for the estimation of power spectra: A method based on time averaging over short, modified periodograms" (Peter D. Welch), IEEE Transactions on Audio and Electroacoustics 15(2), 1967 [[doi](https://doi.org/10.1109/TAU.1967.1161901)]
- JPEG Ghosts: "Exposing Digital Forgeries from JPEG Ghosts" (H. Farid) [[paper](https://farid.berkeley.edu/downloads/publications/tifs09.pdf)]
- Noise Wavelet Blocking: "Using noise inconsistencies for blind image forensics" (Babak Mahdian and Stanislav Saic) [[paper](https://www.utia.cas.cz/files/Soutez_09/Saic/Mahdian%20Saic%20_2009_Image-and-Vision-Computingfinal%20final%20version%20.pdf)]
- CFA Traces: "Image Forgery Localization via Fine-Grained Analysis of CFA Artifacts" (Pasquale Ferrara, Tiziano Bianchi, Alessia De Rosa, Alessandro Piva), IEEE TIFS 2012 [[paper](https://iris.polito.it/bitstream/11583/2505936/2/ferr_TIFS12_OA.pdf)]
- Chromatic Aberration: "Exposing Digital Forgeries Through Chromatic Aberration" (Micah K. Johnson, Hany Farid), ACM MM&Sec 2006 [[paper](https://people.csail.mit.edu/kimo/publications/chromatic/chromatic.html)]
- Spectral Fingerprint: "On the detection of synthetic images generated by diffusion models" (Riccardo Corvi, Davide Cozzolino, Giada Zingarini, Giovanni Poggi, Koki Nagano, Luisa Verdoliva), ICASSP 2023 [[paper](https://arxiv.org/abs/2211.00680)]
- JPEG Dimples: "Photo Forensics from JPEG Dimples" (Shruti Agarwal, Hany Farid), IEEE WIFS 2017 [[paper](https://farid.berkeley.edu/downloads/publications/wifs17.pdf)]
- Noise Level Function: "Fast Noise Variance Estimation" (John Immerkær), Computer Vision and Image Understanding 1996 [[doi](https://doi.org/10.1006/cviu.1996.0060)]; "Exposing Image Splicing with Inconsistent Local Noise Variances" (Xunyu Pan, Xing Zhang, Siwei Lyu), IEEE ICCP 2012 [[paper](https://cse.buffalo.edu/~siweilyu/papers/iccp12.pdf)]
- JPEG Grid Map: "ZERO: a Local JPEG Grid Origin Detector Based on the Number of DCT Zeros and its Applications in Image Forensics" (Tina Nikoukhah, Jérémy Anger, Miguel Colom, Jean-Michel Morel, Rafael Grompone von Gioi), IPOL 2021 [[paper](https://www.ipol.im/pub/art/2021/390/)]
- JPEG Compatibility: "Identification of Bitmap Compression History: JPEG Detection and Quantizer Estimation" (Zhigang Fan, Ricardo L. de Queiroz), IEEE Transactions on Image Processing 12(2), 2003 [[paper](https://image.unb.br/queiroz/papers/quant_estimation_jpeg.pdf)]; "Steganalysis Based on JPEG Compatibility" (Jessica Fridrich, Miroslav Goljan, Rui Du), SPIE Multimedia Systems and Applications IV, 2001 [[list](https://ws.binghamton.edu/fridrich/publications.html)]
- Light Direction: "Exposing Digital Forgeries by Detecting Inconsistencies in Lighting" (Micah K. Johnson, Hany Farid), ACM MM&Sec 2005 [[paper](https://people.csail.mit.edu/kimo/publications/lighting/lighting.html)]
- Donor Search: "Image Provenance Analysis at Scale" (Daniel Moreira et al.), IEEE Transactions on Image Processing 27(12), 2018 [[doi](https://doi.org/10.1109/TIP.2018.2865674)]; "Three Things Everyone Should Know to Improve Object Retrieval" (Relja Arandjelovic, Andrew Zisserman), CVPR 2012 [[doi](https://doi.org/10.1109/CVPR.2012.6248018)]
- Reflections: "Exposing Photo Manipulation with Inconsistent Reflections" (James F. O'Brien, Hany Farid), ACM Transactions on Graphics 31(1), 2012 [[doi](https://doi.org/10.1145/2077341.2077345)]
- Camera from vanishing points: "Using vanishing points for camera calibration" (Bruno Caprile, Vincent Torre), International Journal of Computer Vision 4(2), 1990 [[doi](https://doi.org/10.1007/BF00127813)]; "Detecting Photographic Composites of People" (Micah K. Johnson, Hany Farid), IWDW 2007, LNCS 5041 [[doi](https://doi.org/10.1007/978-3-540-92238-4_3)]
- Object Heights: "Single View Metrology" (Antonio Criminisi, Ian Reid, Andrew Zisserman), International Journal of Computer Vision 40(2), 2000 [[doi](https://doi.org/10.1023/A:1026598000963)]
- Eye Highlights: "Exposing Digital Forgeries Through Specular Highlights on the Eye" (Micah K. Johnson, Hany Farid), Information Hiding 2007, LNCS 4567 [[doi](https://doi.org/10.1007/978-3-540-77370-2_21)]
- Plane Rectification: "Metric Rectification for Perspective Images of Planes" (David Liebowitz, Andrew Zisserman), CVPR 1998 [[doi](https://doi.org/10.1109/CVPR.1998.698649)]; "Detecting Photo Manipulation on Signs and Billboards" (Valentina Conotter, Giulia Boato, Hany Farid), ICIP 2010
- Lens Distortion: "Simultaneous linear estimation of multiple view geometry and lens distortion" (Andrew W. Fitzgibbon), CVPR 2001 [[doi](https://doi.org/10.1109/CVPR.2001.990465)]
- LSB Steganalysis (chi square): "Attacks on Steganographic Systems" (Andreas Westfeld, Andreas Pfitzmann), Information Hiding 1999 [[doi](https://doi.org/10.1007/10719724_5)]
- LSB Steganalysis (RS): "Reliable detection of LSB steganography in color and grayscale images" (Jessica Fridrich, Miroslav Goljan, Rui Du), ACM MM&Sec 2001 [[dblp](https://dblp.org/rec/conf/mmsec/FridrichGD01)]
- LSB Steganalysis (sample pairs): "Detection of LSB steganography via sample pair analysis" (Sorina Dumitrescu, Xiaolin Wu, Zhe Wang), IEEE Trans. Signal Processing 2003 [[paper](https://www.ece.mcmaster.ca/~sorina/papers/LSBfinalTSP.pdf)]
- JPEG Steganalysis (F5): "Steganalysis of JPEG Images: Breaking the F5 Algorithm" (Jessica Fridrich, Miroslav Goljan, Dorin Hogea), Information Hiding 2002 [[doi](https://doi.org/10.1007/3-540-36415-3_20)]
- JPEG Steganalysis (OutGuess): "Attacking the OutGuess" (Jessica Fridrich, Miroslav Goljan, Dorin Hogea), ACM Workshop on Multimedia and Security 2002, cited in [[OutGuess](https://en.wikipedia.org/wiki/OutGuess)]; OutGuess itself: "Defending Against Statistical Steganalysis" (Niels Provos), 10th USENIX Security Symposium 2001 [[page](https://www.usenix.org/legacy/publications/library/proceedings/sec01/provos.html)]
- Palette Steganalysis: EzStego and the chi square attack on it in "Attacks on Steganographic Systems" (Andreas Westfeld, Andreas Pfitzmann), Information Hiding 1999, LNCS 1768 [[doi](https://doi.org/10.1007/10719724_5)]; Gifshuffle (Matthew Kwan) [[description](https://darkside.com.au/gifshuffle/description.html)]
- Printer Tracking Dots: "Forensic Analysis and Anonymisation of Printed Documents" (Timo Richter, Stephan Escher, Dagmar Schönfeld, Thorsten Strufe), ACM IH&MMSec 2018 [[doi](https://doi.org/10.1145/3206004.3206019)]; DocuColor Tracking Dot Decoding Guide, Electronic Frontier Foundation, 2005 [[page](https://w2.eff.org/Privacy/printers/docucolor/)]
- Invisible Watermark: invisible-watermark (ShieldMnt), method dwtDct [[code](https://github.com/ShieldMnt/invisible-watermark/blob/main/imwatermark/maxDct.py)]; SDXL watermark message in diffusers [[code](https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/stable_diffusion_xl/watermark.py)] and Stability AI generative-models [[code](https://github.com/Stability-AI/generative-models/blob/main/sgm/inference/helpers.py)]; Stable Diffusion v1 txt2img script [[code](https://github.com/CompVis/stable-diffusion/blob/main/scripts/txt2img.py)]
- PVD Steganalysis: "A steganographic method for images by pixel-value differencing" (Da-Chun Wu, Wen-Hsiang Tsai), Pattern Recognition Letters 24(9-10), 2003 [[doi](https://doi.org/10.1016/S0167-8655(02)00402-6)]; "Vulnerability of pixel-value differencing steganography to histogram analysis and modification for enhanced security" (Xinpeng Zhang, Shuozhong Wang), Pattern Recognition Letters 25(3), 2004 [[doi](https://doi.org/10.1016/j.patrec.2003.10.014)]
- Claims vs Evidence, scene light: exposure value table, Wikipedia "Exposure value" [[page](https://en.wikipedia.org/wiki/Exposure_value)]; sun position from the NOAA solar calculator equations after J. Meeus, Astronomical Algorithms, Willmann-Bell, 1991
- Text Steganography: Unicode tag characters, Unicode Technical Standard #51 [[spec](https://unicode.org/reports/tr51/)], and ASCII smuggling (Johann Rehberger, 2024) [[AWS](https://aws.amazon.com/blogs/security/defending-llm-applications-against-unicode-character-smuggling)]; "Smuggling arbitrary data through an emoji" (Paul Butler, 2025) [[post](https://paulbutler.org/2025/smuggling-arbitrary-data-through-an-emoji/)]; StegCloak (KuroLabs) [[source](https://github.com/KuroLabs/stegcloak)] with LZUTF8 (Rotem Dan) [[source](https://github.com/rotemdan/lzutf8.js)]; SNOW (Matthew Kwan) [[source](https://github.com/mattkwan-zz/snow)], whose Huffman table (Apache License 2.0) is included
- BPCS Steganalysis: "Principles and applications of BPCS steganography" (Eiji Kawaguchi, Richard O. Eason), Proc. SPIE 3528, Multimedia Systems and Applications, 1999 [[doi](https://doi.org/10.1117/12.337436)]
- Hiding (LSB matching): "An Implementation of Key-Based Digital Signal Steganography" (Toby Sharp), Information Hiding 2001, LNCS 2137, 13 to 26 [[doi](https://doi.org/10.1007/3-540-45496-9_2)]
- XMP Edit History: XMP Media Management namespace and ResourceEvent type, Adobe XMP documentation [[xmpMM](https://developer.adobe.com/xmp/docs/xmp-namespaces/xmp-mm/)] [[ResourceEvent](https://developer.adobe.com/xmp/docs/xmp-namespaces/xmp-data-types/resource-event/)]; Photoshop namespace, DocumentAncestors [[page](https://developer.adobe.com/xmp/docs/xmp-namespaces/photoshop/)]; ExifTool XMP tag names, crs namespace [[page](https://exiftool.org/TagNames/XMP.html)]; IPTC NewsCodes Digital Source Type vocabulary [[page](https://cv.iptc.org/newscodes/digitalsourcetype/)]
- Generator Metadata: AUTOMATIC1111 web UI infotext parser and EXIF UserComment storage [[infotext_utils.py](https://raw.githubusercontent.com/AUTOMATIC1111/stable-diffusion-webui/master/modules/infotext_utils.py)] [[images.py](https://raw.githubusercontent.com/AUTOMATIC1111/stable-diffusion-webui/master/modules/images.py)]; stealth pnginfo (ashen-sensored) [[code](https://raw.githubusercontent.com/ashen-sensored/sd_webui_stealth_pnginfo/main/scripts/stealth_pnginfo.py)]; NovelAI image metadata reader [[code](https://raw.githubusercontent.com/NovelAI/novelai-image-metadata/main/nai_meta.py)]; ComfyUI example images [[repository](https://raw.githubusercontent.com/comfyanonymous/ComfyUI_examples/master/README.md)]
- Blur & Sharpness: "Defocus map estimation from a single image" (Shaojie Zhuo, Terence Sim), Pattern Recognition 44(9), 1852 to 1858, 2011 [[dblp](https://dblp.uni-trier.de/rec/journals/pr/ZhuoS11.html)]; "Detection of image sharpening based on histogram aberration and ringing artifacts" (Gang Cao, Yao Zhao, Rongrong Ni), IEEE ICME 2009, pp. 1026 to 1029


# Bibliography
- "Noiseprint: a CNN-based camera model fingerprint" (Davide Cozzolino, Luisa Verdoliva) [[website](http://www.grip.unina.it/research/83-multimedia_forensics/107-noiseprint.html)]
- "Two Improved Forensic Methods of Detecting Contrast Enhancement in Digital Images" (Xufeng Lin, Xingjie Wei and Chang-Tsun Li) [[paper](https://d1wqtxts1xzle7.cloudfront.net/45863267/Two_Improved_Forensic_Methods_of_Detecti20160522-6998-1xf1cu.pdf?1463954131=&response-content-disposition=inline%3B+filename%3DTwo_improved_forensic_methods_of_detecti.pdf&Expires=1598306603&Signature=dYuKum8UF2NJS~2Jz2pFObtzdjKfYIcYD4GksLVNN0izhm2k10TVPV~UHKS0DbMLXKaurZPq7uvG~qQwQwwF4JKbY0zoCqZI-p9KZsEMYhlRJrYM8nNQL0V7sHMTLd3aYjNLWup~-i1RzJcJdRqzjU9doGxRJvHdsX6tbwIxNRq3JiYyldaXei4xJSJAbX7EoUOut2uh~jsPnsAbDOIrYpwUhebut-XsN2c5MXargD2UhKxZ3Ifwo4hJvz8Bl2sPys~E8P6vDlqOeEHoeByZms6JQON97EGsCTT5GYF98rQLDbqj0NroYE2zDMGcu9IUp8VV1Fotqci1G6eELTXx6w__&Key-Pair-Id=APKAJLOHF5GGSLRBV4ZA)]
