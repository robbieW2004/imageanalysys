# Evaluation datasets

The measured numbers in `docs/tools.md` come from three external image sets
and from sets derived from them by scripts. None of the images are stored
in this repository; `eval/datasets.json` lists every file with its source
path and SHA256, and

    python eval/fetch_datasets.py DATA

rebuilds them under `DATA/` from pinned commits and checks every hash (117
files, about 520 MB, under a minute on a fast connection). The archived
scripts in `eval/archive` expect these folders next to them, under the
names below.

## External sets

| Folder | Files | Source | Used as |
|---|---|---|---|
| `cam/real` | 102 JPEGs, one per camera model (Apple, Canon, Nikon, Olympus, Panasonic, Samsung and others; 0.3 to 28 MP, several MPO) | [drewnoakes/metadata-extractor-images](https://github.com/drewnoakes/metadata-extractor-images) at commit `7b56b649`, the `jpg/` folder, spaces in names replaced by underscores | clean camera originals: false alarm rates, covers for hiding, sources for simulated forgeries, training photos of the trained steganalysis models |
| `gen` | 9 PNGs | [comfyanonymous/ComfyUI_examples](https://github.com/comfyanonymous/ComfyUI_examples) at commit `f9431bb0`, named `<folder>_<file>` | generator outputs (flux, hidream, sd3.5, sdxl, esrgan upscale), workflow screenshots with embedded ComfyUI recipes, and the inpainting input `yosemite_inpaint_example.png` (a photo with part erased to alpha in GIMP, not generated) |
| `bench_src` | 6 PNGs | scikit-image sample images (astronaut, chelsea, coffee, immunohistochemistry, retina, rocket), written from the installed package | sources of the forgery benchmark (`python -m gui.sherloq_app.bench generate`) |

Two camera photos are not what their names suggest: the Panasonic DMC-LX7
file is a photo of a computer screen and the Samsung SM-G950F (Galaxy S8)
file is a close up of woven fabric.

## Derived sets

Rebuilt by the scripts named (except where the origin was not recorded) from the sets above.

| Folder | Made by | Content |
|---|---|---|
| `bench_data`, `bench_relight`, `bench_blur` | `python -m gui.sherloq_app.bench generate` from `bench_src` or a subset of `cam/real` | forgeries with ground truth masks: splice, copy move, resample, median, contrast, noise, double JPEG, relight, blur, sharpen; PNG, JPEG 80, 90 and 95 |
| benchmark work folder (temporary unless `--work`) | `eval/eval_benchmark.py` | 36 photos spread evenly over `cam/real`, shrunk to 1024 px or (`--crop 2048`) centre cropped at native resolution on a 16 px grid; one pristine copy and one forgery of each of the ten types per format (PNG, JPEG 95, JPEG 80), generator seed 0 |
| `calib_ref` | not recorded (26 JPEGs read by `eval/archive/calib_e2e.py`) | clean reference photos for the Calibrated Scores end to end check |
| `embfp` | `eval/archive/emb_fp.py` | side by side views of Embedded Media false positives |
| `c2pa_work` | `eval/archive/c2pa_work/make_c2pa.py`, `make_formats.py` | files signed with C2PA manifests, tampered variants |
| `stegofiles` | `eval/archive/stego_gui.py`, `vis_exp.py` | small files with planted payloads for the Steganography widgets |
| `ml/*.pkl`, `ml/models` | `eval/archive/ml/*.py`, `python -m gui.sherloq_app.bench.train_stego cam/real` | feature tables and cross validated models of Trained Steganalysis |

## Reference implementations

Third party source code was read (never run) to write files in each
tool's exact format and to check Sherloq's readers and writers against
them; it is not part of the evaluation data: AUTOMATIC1111 stable diffusion
webui (infotext), NovelAI image metadata, sd_webui_stealth_pnginfo and its
ComfyUI fork, invisible-watermark (ShieldMnt), StegCloak, SNOW, lzutf8,
the noiseprint and TruFor repositories of GRIP UNINA.

`eval/archive/realfiles.txt` lists the PNG files of the development
machine that served as extra negatives for Generator Metadata; they are
system and library images and cannot be redistributed or rebuilt exactly.
