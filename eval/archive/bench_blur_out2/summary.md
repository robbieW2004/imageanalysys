# Sherloq benchmark

160 images. AUC 0.5 = chance, 1.0 = perfect. Best F1 uses the best threshold for each image, so it is optimistic.

## Pixel AUC by forgery type

| Detector | splice | blur | sharpen | all |
|---|---|---|---|---|
| blur | 0.80 | 0.67 | 0.48 | 0.65 |
| sharpen | 0.51 | 0.44 | 0.59 | 0.51 |

## Best F1 by forgery type

| Detector | splice | blur | sharpen | all |
|---|---|---|---|---|
| blur | 0.29 | 0.28 | 0.11 | 0.23 |
| sharpen | 0.10 | 0.08 | 0.16 | 0.11 |

## Image level AUC (forged vs pristine)

| Detector | splice | blur | sharpen | all |
|---|---|---|---|---|
| blur | 0.50 | 0.53 | 0.50 | 0.51 |
| sharpen | 0.51 | 0.50 | 0.50 | 0.50 |

## Pixel AUC by final compression

| Detector | PNG | JPEG 90 |
|---|---|---|
| blur | 0.67 | 0.63 |
| sharpen | 0.51 | 0.52 |

## Detectors

| Detector | Tool | Score rule | Mean seconds per image |
|---|---|---|---|
| blur | Blur & Sharpness | \|log edge blur width - median of a 21 x 21 window of 32 px cells\| in robust units, cells without edges filled from their neighbours; image score = 99th percentile | 0.16 |
| sharpen | Blur & Sharpness | sharpening rim height above the median of a 21 x 21 cell window, in robust units; image score = 99th percentile | 0.15 |
