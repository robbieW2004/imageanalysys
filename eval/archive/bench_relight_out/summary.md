# Sherloq benchmark

54 images. AUC 0.5 = chance, 1.0 = perfect. Best F1 uses the best threshold for each image, so it is optimistic.

## Pixel AUC by forgery type

| Detector | splice | relight | all |
|---|---|---|---|
| illuminant | 0.75 | 0.60 | 0.68 |
| ela | 0.61 | 0.56 | 0.59 |
| wavelet_noise | 0.61 | 0.43 | 0.52 |
| minmax | 0.55 | 0.45 | 0.50 |
| jpeg_ghost | 0.52 | 0.49 | 0.50 |
| noiseprint | 0.66 | 0.51 | 0.59 |

## Best F1 by forgery type

| Detector | splice | relight | all |
|---|---|---|---|
| illuminant | 0.34 | 0.15 | 0.25 |
| ela | 0.19 | 0.10 | 0.15 |
| wavelet_noise | 0.16 | 0.09 | 0.12 |
| minmax | 0.16 | 0.09 | 0.13 |
| jpeg_ghost | 0.12 | 0.08 | 0.10 |
| noiseprint | 0.34 | 0.12 | 0.23 |

## Image level AUC (forged vs pristine)

| Detector | splice | relight | all |
|---|---|---|---|
| illuminant | 0.62 | 0.53 | 0.57 |
| ela | 0.62 | 0.49 | 0.55 |
| wavelet_noise | 0.46 | 0.50 | 0.48 |
| minmax | 0.49 | 0.50 | 0.50 |
| jpeg_ghost | 0.52 | 0.49 | 0.50 |
| noiseprint | 0.66 | 0.56 | 0.61 |

## Pixel AUC by final compression

| Detector | PNG | JPEG 80 | JPEG 95 |
|---|---|---|---|
| illuminant | 0.66 | 0.64 | 0.73 |
| ela | 0.60 | 0.52 | 0.63 |
| wavelet_noise | 0.48 | 0.57 | 0.52 |
| minmax | 0.45 | 0.54 | 0.51 |
| jpeg_ghost | 0.51 | 0.50 | 0.50 |
| noiseprint | 0.60 | 0.66 | 0.51 |

## Detectors

| Detector | Tool | Score rule | Mean seconds per image |
|---|---|---|---|
| illuminant | Illuminant Map | cell light colour angle to its neighbours (grey pixels); image score = 99th percentile | 0.13 |
| ela | Error Level Analysis | 8x8 mean of the quality 75 ELA response | 0.07 |
| wavelet_noise | Wavelet Blocking | \|log noise level - median\| per block | 0.06 |
| minmax | Min/Max Deviation | \|local density of strict extrema - median\|, 32x32 window | 0.05 |
| jpeg_ghost | JPEG Ghost Maps | distance of each block's ghost quality from the dominant one | 0.16 |
| noiseprint | Composite Splicing | Noiseprint blind heat map as is | 4.21 |
