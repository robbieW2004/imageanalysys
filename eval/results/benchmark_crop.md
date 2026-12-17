# Sherloq benchmark

1152 images. AUC 0.5 = chance, 1.0 = perfect. Best F1 uses the best threshold for each image, so it is optimistic.

## Pixel AUC by forgery type

| Detector | splice | copy_move | resample | median | contrast | noise | relight | blur | sharpen | double_jpeg | all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cfa | 0.53 | 0.52 | 0.53 | 0.52 | 0.51 | 0.52 | 0.50 | 0.51 | 0.50 | 0.50 | 0.51 |
| chromatic | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| dimples | 0.55 | 0.53 | 0.55 | 0.56 | 0.51 | 0.51 | 0.51 | 0.56 | 0.48 | 0.49 | 0.53 |
| jpeg_compat | 0.57 | 0.54 | 0.57 | 0.56 | 0.53 | 0.62 | 0.50 | 0.51 | 0.57 | 0.71 | 0.56 |
| double_quant | 0.52 | 0.51 | 0.52 | 0.53 | 0.52 | 0.52 | 0.50 | 0.53 | 0.52 | 0.81 | 0.54 |
| jpeg_grid | 0.60 | 0.61 | 0.74 | 0.86 | 0.62 | 0.56 | 0.53 | 0.91 | 0.60 | 0.50 | 0.66 |
| jpeg_ghost | 0.50 | 0.50 | 0.50 | 0.51 | 0.51 | 0.51 | 0.51 | 0.52 | 0.50 | 0.70 | 0.52 |

## Best F1 by forgery type

| Detector | splice | copy_move | resample | median | contrast | noise | relight | blur | sharpen | double_jpeg | all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cfa | 0.10 | 0.14 | 0.10 | 0.10 | 0.07 | 0.08 | 0.07 | 0.09 | 0.07 | 0.07 | 0.09 |
| chromatic | 0.07 | 0.11 | 0.06 | 0.07 | 0.06 | 0.06 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 |
| dimples | 0.13 | 0.14 | 0.12 | 0.14 | 0.07 | 0.08 | 0.08 | 0.13 | 0.07 | 0.07 | 0.10 |
| jpeg_compat | 0.21 | 0.19 | 0.21 | 0.19 | 0.13 | 0.29 | 0.07 | 0.09 | 0.23 | 0.51 | 0.20 |
| double_quant | 0.10 | 0.13 | 0.09 | 0.10 | 0.08 | 0.09 | 0.07 | 0.09 | 0.10 | 0.56 | 0.13 |
| jpeg_grid | 0.29 | 0.31 | 0.42 | 0.57 | 0.19 | 0.34 | 0.11 | 0.66 | 0.26 | 0.10 | 0.33 |
| jpeg_ghost | 0.08 | 0.11 | 0.07 | 0.08 | 0.07 | 0.07 | 0.08 | 0.09 | 0.08 | 0.24 | 0.09 |

## Image level AUC (forged vs pristine)

| Detector | splice | copy_move | resample | median | contrast | noise | relight | blur | sharpen | double_jpeg | all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cfa | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.47 | 0.50 |
| chromatic | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| dimples | 0.51 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.51 | 0.50 | 0.47 | 0.50 |
| jpeg_compat | 0.71 | 0.71 | 0.69 | 0.64 | 0.66 | 0.64 | 0.50 | 0.63 | 0.64 | 0.87 | 0.66 |
| double_quant | 0.48 | 0.47 | 0.48 | 0.49 | 0.48 | 0.51 | 0.49 | 0.50 | 0.46 | 0.90 | 0.51 |
| jpeg_grid | 0.58 | 0.62 | 0.62 | 0.69 | 0.53 | 0.60 | 0.50 | 0.73 | 0.54 | 0.54 | 0.59 |
| jpeg_ghost | 0.52 | 0.50 | 0.51 | 0.51 | 0.51 | 0.51 | 0.51 | 0.52 | 0.51 | 0.80 | 0.53 |

## Pixel AUC by final compression

| Detector | PNG | JPEG 80 | JPEG 95 |
|---|---|---|---|
| cfa | 0.52 | 0.50 | 0.52 |
| chromatic | 0.50 | 0.50 | 0.50 |
| dimples | 0.53 | 0.52 | 0.53 |
| jpeg_compat | 0.64 | 0.51 | 0.55 |
| double_quant | 0.52 | 0.54 | 0.55 |
| jpeg_grid | 0.84 | 0.53 | 0.61 |
| jpeg_ghost | 0.51 | 0.50 | 0.55 |

## Detectors

| Detector | Tool | Score rule | Mean seconds per image |
|---|---|---|---|
| cfa | CFA Traces | probability a 32 x 32 block lacks the demosaicing trace (0 when the image has none); image score = robust peak | 0.30 |
| chromatic | Chromatic Aberration | robust z of each 96 x 96 block's colour shift against one radial lens model (0 when the aberration is too small to measure); image score = max | 2.01 |
| dimples | JPEG Dimples | share of the camera encoder's corner dimple a 128 x 128 window lacks (1 on another grid, 0 when the image has none); image score = 99th percentile | 0.24 |
| jpeg_compat | JPEG Compatibility | 8 x 8 blocks off the estimated earlier JPEG lattice (lossless files only, 0 without JPEG history); image score = share of incompatible blocks | 3.03 |
| double_quant | Multiple Compression | probability a block was compressed once (aligned double JPEG); image score = share of misfit a first libjpeg table explains | 1.26 |
| jpeg_grid | JPEG Grid Map | share of the image's JPEG grid (DCT zero votes) a 64 x 64 window lacks, 1 where another grid wins (0 without a grid); image score = 99th percentile | 2.21 |
| jpeg_ghost | JPEG Ghost Maps | distance of each block's ghost quality from the dominant one | 0.73 |
