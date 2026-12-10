# Sherloq benchmark

138 images. AUC 0.5 = chance, 1.0 = perfect. Best F1 uses the best threshold for each image, so it is optimistic.

## Pixel AUC by forgery type

| Detector | splice | copy_move | resample | median | contrast | noise | double_jpeg | all |
|---|---|---|---|---|---|---|---|---|
| double_quant | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.82 | 0.53 |
| ela | 0.62 | 0.58 | 0.51 | 0.38 | 0.63 | 0.74 | 0.77 | 0.59 |

## Best F1 by forgery type

| Detector | splice | copy_move | resample | median | contrast | noise | double_jpeg | all |
|---|---|---|---|---|---|---|---|---|
| double_quant | 0.07 | 0.10 | 0.06 | 0.07 | 0.06 | 0.07 | 0.50 | 0.11 |
| ela | 0.15 | 0.15 | 0.08 | 0.08 | 0.12 | 0.21 | 0.32 | 0.15 |

## Image level AUC (forged vs pristine)

| Detector | splice | copy_move | resample | median | contrast | noise | double_jpeg | all |
|---|---|---|---|---|---|---|---|---|
| double_quant | 0.42 | 0.38 | 0.46 | 0.45 | 0.49 | 0.36 | 0.99 | 0.48 |
| ela | 0.56 | 0.54 | 0.52 | 0.50 | 0.49 | 0.47 | 0.67 | 0.52 |

## Pixel AUC by final compression

| Detector | PNG | JPEG 80 | JPEG 95 |
|---|---|---|---|
| double_quant | 0.50 | 0.57 | 0.53 |
| ela | 0.58 | 0.59 | 0.61 |

## Detectors

| Detector | Tool | Score rule | Mean seconds per image |
|---|---|---|---|
| double_quant | Multiple Compression | probability a block was compressed once (aligned double JPEG); image score = share of misfit a first libjpeg table explains | 0.17 |
| ela | Error Level Analysis | 8x8 mean of the quality 75 ELA response | 0.09 |
