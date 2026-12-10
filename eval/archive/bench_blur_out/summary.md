# Sherloq benchmark

160 images. AUC 0.5 = chance, 1.0 = perfect. Best F1 uses the best threshold for each image, so it is optimistic.

## Pixel AUC by forgery type

| Detector | splice | blur | sharpen | all |
|---|---|---|---|---|
| blur | 0.62 | 0.55 | 0.47 | 0.55 |
| sharpen | 0.66 | 0.51 | 0.49 | 0.55 |
| ela | 0.57 | 0.24 | 0.73 | 0.52 |
| wavelet_noise | 0.63 | 0.72 | 0.68 | 0.67 |
| minmax | 0.61 | 0.73 | 0.71 | 0.68 |
| median_filter | 0.49 | 0.65 | 0.34 | 0.50 |

## Best F1 by forgery type

| Detector | splice | blur | sharpen | all |
|---|---|---|---|---|
| blur | 0.21 | 0.14 | 0.10 | 0.15 |
| sharpen | 0.17 | 0.09 | 0.12 | 0.13 |
| ela | 0.14 | 0.06 | 0.23 | 0.14 |
| wavelet_noise | 0.15 | 0.28 | 0.26 | 0.23 |
| minmax | 0.20 | 0.26 | 0.34 | 0.27 |
| median_filter | 0.14 | 0.24 | 0.10 | 0.16 |

## Image level AUC (forged vs pristine)

| Detector | splice | blur | sharpen | all |
|---|---|---|---|---|
| blur | 0.57 | 0.53 | 0.48 | 0.52 |
| sharpen | 0.53 | 0.51 | 0.49 | 0.51 |
| ela | 0.52 | 0.50 | 0.51 | 0.51 |
| wavelet_noise | 0.49 | 0.51 | 0.49 | 0.50 |
| minmax | 0.51 | 0.52 | 0.55 | 0.53 |
| median_filter | 0.50 | 0.51 | 0.50 | 0.50 |

## Pixel AUC by final compression

| Detector | PNG | JPEG 90 |
|---|---|---|
| blur | 0.55 | 0.55 |
| sharpen | 0.55 | 0.55 |
| ela | 0.50 | 0.53 |
| wavelet_noise | 0.73 | 0.62 |
| minmax | 0.71 | 0.65 |
| median_filter | 0.54 | 0.45 |

## Detectors

| Detector | Tool | Score rule | Mean seconds per image |
|---|---|---|---|
| blur | Blur & Sharpness | \|log edge blur width - median of the surrounding 32 px cells\| in robust units; image score = 99th percentile | 0.13 |
| sharpen | Blur & Sharpness | \|sharpening rim height - median of the surrounding cells\| in robust units; image score = 99th percentile | 0.13 |
| ela | Error Level Analysis | 8x8 mean of the quality 75 ELA response | 0.12 |
| wavelet_noise | Wavelet Blocking | \|log noise level - median\| per block | 0.09 |
| minmax | Min/Max Deviation | \|local density of strict extrema - median\|, 32x32 window | 0.08 |
| median_filter | Median Filtering | block probability, flat blocks zeroed; image score = max | 0.63 |
