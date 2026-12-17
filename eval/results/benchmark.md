# Sherloq benchmark

1152 images. AUC 0.5 = chance, 1.0 = perfect. Best F1 uses the best threshold for each image, so it is optimistic.

## Pixel AUC by forgery type

| Detector | splice | copy_move | resample | median | contrast | noise | relight | blur | sharpen | double_jpeg | all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ela | 0.56 | 0.56 | 0.49 | 0.36 | 0.56 | 0.80 | 0.58 | 0.27 | 0.76 | 0.77 | 0.56 |
| wavelet_noise | 0.69 | 0.51 | 0.55 | 0.60 | 0.53 | 0.72 | 0.53 | 0.70 | 0.72 | 0.52 | 0.61 |
| noiseprint | 0.72 | 0.58 | 0.58 | 0.63 | 0.55 | 0.83 | 0.57 | 0.73 | 0.73 | 0.81 | 0.67 |
| jpeg_ghost | 0.50 | 0.50 | 0.49 | 0.50 | 0.50 | 0.50 | 0.50 | 0.51 | 0.50 | 0.70 | 0.51 |
| minmax | 0.71 | 0.52 | 0.55 | 0.67 | 0.53 | 0.83 | 0.52 | 0.74 | 0.76 | 0.60 | 0.64 |
| median_filter | 0.50 | 0.48 | 0.57 | 0.69 | 0.50 | 0.30 | 0.47 | 0.69 | 0.28 | 0.40 | 0.49 |
| copy_move | 0.50 | 0.73 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.52 |
| illuminant | 0.63 | 0.54 | 0.50 | 0.51 | 0.52 | 0.52 | 0.66 | 0.53 | 0.52 | 0.51 | 0.55 |
| cfa | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| chromatic | 0.52 | 0.51 | 0.51 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| spectral | 0.60 | 0.54 | 0.55 | 0.50 | 0.58 | 0.59 | 0.54 | 0.45 | 0.58 | 0.56 | 0.55 |
| dimples | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| jpeg_grid | 0.56 | 0.51 | 0.56 | 0.60 | 0.52 | 0.40 | 0.52 | 0.67 | 0.54 | 0.59 | 0.55 |
| dense_copy_move | 0.50 | 0.80 | 0.50 | 0.50 | 0.50 | 0.51 | 0.50 | 0.50 | 0.50 | 0.50 | 0.53 |
| jpeg_compat | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.73 | 0.52 |
| nlf | 0.59 | 0.47 | 0.58 | 0.68 | 0.53 | 0.67 | 0.54 | 0.70 | 0.62 | 0.58 | 0.59 |
| blur | 0.75 | 0.58 | 0.57 | 0.58 | 0.60 | 0.53 | 0.50 | 0.74 | 0.55 | 0.56 | 0.60 |
| sharpen | 0.55 | 0.54 | 0.52 | 0.46 | 0.57 | 0.55 | 0.49 | 0.41 | 0.67 | 0.52 | 0.53 |
| double_quant | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.84 | 0.52 |

## Best F1 by forgery type

| Detector | splice | copy_move | resample | median | contrast | noise | relight | blur | sharpen | double_jpeg | all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ela | 0.18 | 0.16 | 0.09 | 0.07 | 0.10 | 0.28 | 0.11 | 0.08 | 0.26 | 0.31 | 0.16 |
| wavelet_noise | 0.23 | 0.15 | 0.11 | 0.13 | 0.10 | 0.31 | 0.11 | 0.29 | 0.24 | 0.11 | 0.18 |
| noiseprint | 0.26 | 0.19 | 0.14 | 0.17 | 0.12 | 0.52 | 0.13 | 0.31 | 0.27 | 0.40 | 0.25 |
| jpeg_ghost | 0.08 | 0.12 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.10 | 0.07 | 0.21 | 0.09 |
| minmax | 0.28 | 0.16 | 0.11 | 0.20 | 0.10 | 0.47 | 0.11 | 0.31 | 0.31 | 0.17 | 0.23 |
| median_filter | 0.16 | 0.16 | 0.16 | 0.29 | 0.14 | 0.09 | 0.12 | 0.32 | 0.08 | 0.09 | 0.16 |
| copy_move | 0.06 | 0.48 | 0.06 | 0.07 | 0.07 | 0.08 | 0.07 | 0.08 | 0.07 | 0.07 | 0.11 |
| illuminant | 0.25 | 0.16 | 0.09 | 0.09 | 0.11 | 0.15 | 0.20 | 0.12 | 0.11 | 0.10 | 0.14 |
| cfa | 0.06 | 0.11 | 0.06 | 0.06 | 0.06 | 0.07 | 0.06 | 0.08 | 0.06 | 0.07 | 0.07 |
| chromatic | 0.07 | 0.12 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.09 | 0.07 | 0.07 | 0.08 |
| spectral | 0.15 | 0.15 | 0.11 | 0.09 | 0.12 | 0.12 | 0.10 | 0.12 | 0.12 | 0.11 | 0.12 |
| dimples | 0.06 | 0.11 | 0.06 | 0.06 | 0.06 | 0.07 | 0.06 | 0.08 | 0.06 | 0.07 | 0.07 |
| jpeg_grid | 0.17 | 0.15 | 0.13 | 0.17 | 0.11 | 0.07 | 0.10 | 0.27 | 0.15 | 0.22 | 0.15 |
| dense_copy_move | 0.06 | 0.69 | 0.06 | 0.06 | 0.07 | 0.09 | 0.07 | 0.08 | 0.07 | 0.07 | 0.13 |
| jpeg_compat | 0.06 | 0.11 | 0.06 | 0.06 | 0.06 | 0.07 | 0.06 | 0.08 | 0.06 | 0.53 | 0.10 |
| nlf | 0.27 | 0.15 | 0.17 | 0.28 | 0.15 | 0.40 | 0.13 | 0.36 | 0.30 | 0.18 | 0.24 |
| blur | 0.28 | 0.20 | 0.13 | 0.15 | 0.16 | 0.12 | 0.11 | 0.38 | 0.15 | 0.13 | 0.18 |
| sharpen | 0.13 | 0.16 | 0.10 | 0.08 | 0.12 | 0.12 | 0.10 | 0.09 | 0.20 | 0.12 | 0.12 |
| double_quant | 0.06 | 0.11 | 0.06 | 0.06 | 0.06 | 0.07 | 0.06 | 0.08 | 0.06 | 0.58 | 0.11 |

## Image level AUC (forged vs pristine)

| Detector | splice | copy_move | resample | median | contrast | noise | relight | blur | sharpen | double_jpeg | all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ela | 0.53 | 0.51 | 0.50 | 0.50 | 0.50 | 0.49 | 0.50 | 0.50 | 0.53 | 0.55 | 0.51 |
| wavelet_noise | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.52 | 0.50 | 0.52 | 0.50 |
| noiseprint | 0.55 | 0.49 | 0.50 | 0.51 | 0.49 | 0.66 | 0.50 | 0.55 | 0.53 | 0.67 | 0.54 |
| jpeg_ghost | 0.52 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.51 | 0.52 | 0.80 | 0.52 |
| minmax | 0.52 | 0.50 | 0.50 | 0.50 | 0.50 | 0.56 | 0.50 | 0.51 | 0.51 | 0.54 | 0.51 |
| median_filter | 0.51 | 0.50 | 0.50 | 0.53 | 0.50 | 0.50 | 0.50 | 0.53 | 0.50 | 0.54 | 0.51 |
| copy_move | 0.49 | 0.74 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.49 | 0.52 |
| illuminant | 0.55 | 0.52 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.49 | 0.51 |
| cfa | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| chromatic | 0.49 | 0.49 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.49 | 0.49 |
| spectral | 0.53 | 0.50 | 0.51 | 0.49 | 0.52 | 0.50 | 0.51 | 0.52 | 0.53 | 0.56 | 0.51 |
| dimples | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| jpeg_grid | 0.51 | 0.50 | 0.50 | 0.51 | 0.50 | 0.50 | 0.50 | 0.53 | 0.51 | 0.43 | 0.52 |
| dense_copy_move | 0.50 | 0.92 | 0.49 | 0.49 | 0.50 | 0.51 | 0.49 | 0.49 | 0.49 | 0.48 | 0.54 |
| jpeg_compat | 0.49 | 0.50 | 0.50 | 0.50 | 0.49 | 0.49 | 0.50 | 0.50 | 0.49 | 0.92 | 0.52 |
| nlf | 0.54 | 0.49 | 0.52 | 0.55 | 0.51 | 0.63 | 0.50 | 0.60 | 0.56 | 0.60 | 0.55 |
| blur | 0.52 | 0.52 | 0.50 | 0.50 | 0.52 | 0.49 | 0.50 | 0.56 | 0.51 | 0.48 | 0.51 |
| sharpen | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.49 | 0.50 | 0.49 | 0.50 | 0.45 | 0.49 |
| double_quant | 0.47 | 0.50 | 0.51 | 0.46 | 0.47 | 0.50 | 0.47 | 0.47 | 0.46 | 0.89 | 0.51 |

## Pixel AUC by final compression

| Detector | PNG | JPEG 80 | JPEG 95 |
|---|---|---|---|
| ela | 0.56 | 0.55 | 0.57 |
| wavelet_noise | 0.66 | 0.56 | 0.61 |
| noiseprint | 0.66 | 0.64 | 0.69 |
| jpeg_ghost | 0.50 | 0.50 | 0.54 |
| minmax | 0.67 | 0.62 | 0.64 |
| median_filter | 0.52 | 0.46 | 0.50 |
| copy_move | 0.53 | 0.52 | 0.53 |
| illuminant | 0.55 | 0.55 | 0.54 |
| cfa | 0.50 | 0.50 | 0.50 |
| chromatic | 0.51 | 0.50 | 0.50 |
| spectral | 0.54 | 0.56 | 0.54 |
| dimples | 0.50 | 0.50 | 0.50 |
| jpeg_grid | 0.50 | 0.53 | 0.60 |
| dense_copy_move | 0.54 | 0.53 | 0.53 |
| jpeg_compat | 0.50 | 0.51 | 0.53 |
| nlf | 0.63 | 0.57 | 0.59 |
| blur | 0.59 | 0.60 | 0.61 |
| sharpen | 0.53 | 0.53 | 0.52 |
| double_quant | 0.50 | 0.54 | 0.53 |

## Detectors

| Detector | Tool | Score rule | Mean seconds per image |
|---|---|---|---|
| ela | Error Level Analysis | 8x8 mean of the quality 75 ELA response | 0.14 |
| wavelet_noise | Wavelet Blocking | \|log noise level - median\| per block | 0.10 |
| noiseprint | Composite Splicing | Noiseprint blind heat map as is | 11.61 |
| jpeg_ghost | JPEG Ghost Maps | distance of each block's ghost quality from the dominant one | 0.13 |
| minmax | Min/Max Deviation | \|local density of strict extrema - median\|, 32x32 window | 0.09 |
| median_filter | Median Filtering | block probability, flat blocks zeroed; image score = max | 1.05 |
| copy_move | Copy-Move Forgery | disks at clustered keypoints; image score = clustered matches | 3.03 |
| illuminant | Illuminant Map | cell light colour angle to its neighbours (grey pixels); image score = 99th percentile | 0.12 |
| cfa | CFA Traces | probability a 32 x 32 block lacks the demosaicing trace (0 when the image has none); image score = robust peak | 0.06 |
| chromatic | Chromatic Aberration | robust z of each 96 x 96 block's colour shift against one radial lens model (0 when the aberration is too small to measure); image score = max | 0.26 |
| spectral | Spectral Fingerprint | 64 x 64 tile excess of residual power at the image's spectral peaks (or the 8 pixel grid frequencies); image score = robust peak | 0.19 |
| dimples | JPEG Dimples | share of the camera encoder's corner dimple a 128 x 128 window lacks (1 on another grid, 0 when the image has none); image score = 99th percentile | 0.07 |
| jpeg_grid | JPEG Grid Map | share of the image's JPEG grid (DCT zero votes) a 64 x 64 window lacks, 1 where another grid wins (0 without a grid); image score = 99th percentile | 0.32 |
| dense_copy_move | Dense Copy-Move | copy and source regions 1, self-matching regions (repeating patterns) 0.5 (Zernike disks, PatchMatch, affine field fit); image score = share of the image in separate copied pairs | 4.73 |
| jpeg_compat | JPEG Compatibility | 8 x 8 blocks off the estimated earlier JPEG lattice (lossless files only, 0 without JPEG history); image score = share of incompatible blocks | 0.43 |
| nlf | Noise Level Function | \|log ratio\| of 3 x 3 block (96 px) noise to the image's noise curve at the same brightness, capped at 1; image score = 99th percentile | 0.09 |
| blur | Blur & Sharpness | \|log edge blur width - median of a 21 x 21 window of 32 px cells\| in robust units, cells without edges filled from their neighbours; image score = 99th percentile | 0.17 |
| sharpen | Blur & Sharpness | sharpening rim height above the median of a 21 x 21 cell window, in robust units; image score = 99th percentile | 0.17 |
| double_quant | Multiple Compression | probability a block was compressed once (aligned double JPEG); image score = share of misfit a first libjpeg table explains | 0.25 |
