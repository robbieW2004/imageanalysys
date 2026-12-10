# Sherloq benchmark

138 images. AUC 0.5 = chance, 1.0 = perfect. Best F1 uses the best threshold for each image, so it is optimistic.

## Pixel AUC by forgery type

| Detector | splice | copy_move | resample | median | contrast | noise | double_jpeg | all |
|---|---|---|---|---|---|---|---|---|
| noiseprint | 0.68 | 0.52 | 0.55 | 0.50 | 0.57 | 0.80 | 0.70 | 0.61 |

## Best F1 by forgery type

| Detector | splice | copy_move | resample | median | contrast | noise | double_jpeg | all |
|---|---|---|---|---|---|---|---|---|
| noiseprint | 0.34 | 0.17 | 0.14 | 0.22 | 0.13 | 0.47 | 0.37 | 0.26 |

## Image level AUC (forged vs pristine)

| Detector | splice | copy_move | resample | median | contrast | noise | double_jpeg | all |
|---|---|---|---|---|---|---|---|---|
| noiseprint | 0.67 | 0.53 | 0.53 | 0.66 | 0.52 | 0.73 | 0.74 | 0.63 |

## Pixel AUC by final compression

| Detector | PNG | JPEG 80 | JPEG 95 |
|---|---|---|---|
| noiseprint | 0.66 | 0.56 | 0.62 |

## Detectors

| Detector | Tool | Score rule | Mean seconds per image |
|---|---|---|---|
| noiseprint | Composite Splicing | Noiseprint blind heat map as is | 2.94 |
