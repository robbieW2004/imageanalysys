# Sherloq benchmark

138 images. AUC 0.5 = chance, 1.0 = perfect. Best F1 uses the best threshold for each image, so it is optimistic.

## Pixel AUC by forgery type

| Detector | splice | copy_move | resample | median | contrast | noise | double_jpeg | all |
|---|---|---|---|---|---|---|---|---|
| ela | 0.62 | 0.58 | 0.51 | 0.38 | 0.63 | 0.74 | 0.77 | 0.59 |
| wavelet_noise | 0.57 | 0.44 | 0.49 | 0.49 | 0.46 | 0.65 | 0.49 | 0.51 |
| noiseprint | 0.68 | 0.56 | 0.58 | 0.53 | 0.65 | 0.65 | 0.73 | 0.62 |
| jpeg_ghost | 0.50 | 0.48 | 0.50 | 0.49 | 0.48 | 0.48 | 0.66 | 0.51 |
| minmax | 0.54 | 0.43 | 0.52 | 0.57 | 0.50 | 0.74 | 0.59 | 0.55 |
| median_filter | 0.53 | 0.48 | 0.56 | 0.66 | 0.48 | 0.42 | 0.40 | 0.51 |
| copy_move | 0.49 | 0.65 | 0.49 | 0.50 | 0.49 | 0.51 | 0.49 | 0.52 |

## Best F1 by forgery type

| Detector | splice | copy_move | resample | median | contrast | noise | double_jpeg | all |
|---|---|---|---|---|---|---|---|---|
| ela | 0.15 | 0.15 | 0.08 | 0.08 | 0.12 | 0.21 | 0.32 | 0.15 |
| wavelet_noise | 0.14 | 0.13 | 0.10 | 0.11 | 0.09 | 0.17 | 0.10 | 0.12 |
| noiseprint | 0.34 | 0.17 | 0.21 | 0.20 | 0.16 | 0.36 | 0.39 | 0.25 |
| jpeg_ghost | 0.09 | 0.11 | 0.07 | 0.08 | 0.07 | 0.07 | 0.13 | 0.08 |
| minmax | 0.17 | 0.12 | 0.11 | 0.20 | 0.09 | 0.39 | 0.15 | 0.18 |
| median_filter | 0.14 | 0.14 | 0.13 | 0.22 | 0.10 | 0.11 | 0.08 | 0.14 |
| copy_move | 0.07 | 0.33 | 0.06 | 0.08 | 0.06 | 0.08 | 0.05 | 0.11 |

## Image level AUC (forged vs pristine)

| Detector | splice | copy_move | resample | median | contrast | noise | double_jpeg | all |
|---|---|---|---|---|---|---|---|---|
| ela | 0.56 | 0.54 | 0.52 | 0.50 | 0.49 | 0.47 | 0.67 | 0.52 |
| wavelet_noise | 0.48 | 0.49 | 0.49 | 0.48 | 0.49 | 0.47 | 0.51 | 0.49 |
| noiseprint | 0.77 | 0.60 | 0.65 | 0.56 | 0.50 | 0.78 | 0.79 | 0.66 |
| jpeg_ghost | 0.50 | 0.50 | 0.49 | 0.50 | 0.49 | 0.50 | 0.73 | 0.52 |
| minmax | 0.51 | 0.48 | 0.51 | 0.48 | 0.49 | 0.65 | 0.56 | 0.53 |
| median_filter | 0.50 | 0.51 | 0.50 | 0.51 | 0.50 | 0.50 | 0.53 | 0.51 |
| copy_move | 0.50 | 0.68 | 0.47 | 0.50 | 0.50 | 0.50 | 0.50 | 0.52 |

## Pixel AUC by final compression

| Detector | PNG | JPEG 80 | JPEG 95 |
|---|---|---|---|
| ela | 0.58 | 0.59 | 0.61 |
| wavelet_noise | 0.54 | 0.49 | 0.52 |
| noiseprint | 0.69 | 0.52 | 0.68 |
| jpeg_ghost | 0.49 | 0.49 | 0.54 |
| minmax | 0.56 | 0.54 | 0.56 |
| median_filter | 0.55 | 0.52 | 0.47 |
| copy_move | 0.53 | 0.52 | 0.52 |

## Detectors

| Detector | Tool | Score rule | Mean seconds per image |
|---|---|---|---|
| ela | Error Level Analysis | 8x8 mean of the quality 75 ELA response | 0.09 |
| wavelet_noise | Wavelet Blocking | \|log noise level - median\| per block | 0.07 |
| noiseprint | Composite Splicing | Noiseprint blind heat map as is | 2.84 |
| jpeg_ghost | JPEG Ghost Maps | distance of each block's ghost quality from the dominant one | 0.13 |
| minmax | Min/Max Deviation | \|local density of strict extrema - median\|, 32x32 window | 0.06 |
| median_filter | Median Filtering | block probability, flat blocks zeroed; image score = max | 0.55 |
| copy_move | Copy-Move Forgery | disks at clustered keypoints; image score = clustered matches | 0.12 |
