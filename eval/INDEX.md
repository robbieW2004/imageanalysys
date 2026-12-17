# Where the measured numbers come from

Every tool entry in `docs/tools.md` that states measured results (summarized,
with the same source, in `gui/sherloq_app/ui/reliability.py` and the generated
`docs/capabilities.md`), with the archived
scripts (`eval/archive/`) that produced them and the files their output was
saved in. Datasets: `eval/datasets.md`.

Status:

* **archived**: script and saved output are both here.
* **script only**: the script is here, its output was printed to the
  terminal and not saved; rerunning it regenerates the numbers.
* **maintained**: a portable script in `eval/` writes its results to `eval/results/`.
* **not preserved**: the measurement was run inline (a one off command) or
  its script was not kept; it must be rewritten as a maintained evaluation.

## Measured tool entries

| Tool | Status | Scripts | Saved output |
|---|---|---|---|
| Donor Search | archived | `pv_eval.py` | `pv_eval_15.txt`, `pv_eval_15b.txt` |
| XMP Edit History | maintained | `eval/eval_xmp_history.py` | `eval/results/xmp_history.json` |
| Generator Metadata | maintained for the ComfyUI files and camera photos; the 400 extra PNG negatives (`realfiles.txt`) cannot be rebuilt | `eval/eval_gen_metadata.py` | `eval/results/gen_metadata.json` |
| Embedded Media | archived | `emb_eval.py`, `emb_fp.py`, `emb_t.py` | `emb_eval.txt`, `emb_eval.json` |
| Device Identifiers | maintained | `eval/eval_identifiers.py` | `eval/results/identifiers.json` |
| Noise Level Function | archived | `nlf_eval.py`, `nlf_clean.py`, `nlf_forge.py`, `nlf_lib.py` | `nlf_clean*.log` |
| JPEG Compatibility | archived | `jc_eval.py`, `jc_eval80.py` | `jc_eval.log`, `jc_rows*.txt` |
| Dense Copy-Move | archived | `cm_eval2.py`, `cm_fp.py`, `cm_fp2.py`, `cm_lib*.py` | `cm_eval*.log`, `cm_eval3_all.txt`, `cm_eval4_all.txt`, `cm_eval4_rows.txt` |
| Glyph Clones | script only | `gl_eval.py`, `gl_fp.py`, `gl_base.py`, `gl_pct.py` | |
| Text Lines | script only | `tl_eval.py`, `tl_eval2.py`, `tl_nat.py`, `tl_cam.py` | |
| Halftone Screen | archived | `ht_eval.py`, `ht_fp.py`, `ht_sim.py` | `ht_final.log`, `ht_run.log` |
| Illuminant Map | archived | `illum_validate.py`, `illum_sweep.py`, benchmark CLI | `bench_relight_out/summary.md` |
| Shadows & Perspective | script only | `in_eval.py` (focal length, principal point), `sun_e2e.py`, `geo_e2e.py` | |
| Light Direction | script only | `lt_eval.py` | |
| Object Heights | covered by tests | `tests/test_heights.py` (3 cm accuracy, a person pasted 35% too large is flagged) | |
| Plane Rectification | script only | `pl_eval.py` | |
| Lens Distortion | script only | `ld_eval.py`, `ld_z.py` | |
| Blur & Sharpness | archived | benchmark CLI, `blur_diag*.py` | `bench_blur_out/summary.md`, `bench_blur_out2/summary.md` |
| Claims vs Evidence | script only | `claims_e2e.py`, `day_eval.py` (scene light) | |
| JPEG Steganalysis | archived | `hj_eval.py`, `hj_eval2.py`, `jclean.py`, `jclean_px.py`, `og_eval*.py`, `jst_exp.py`, `f5var.py` | `hj_eval*.txt`, `hj_eval*.json*`, `hj_rest.txt`, `jclean.txt`, `f5var.txt`, `f5var.json` |
| Palette Steganalysis | archived | `pal_eval*.py`, `pal_gen.py`, `pal_ez.py` | `pal_final.log` |
| Printer Tracking Dots | archived | `td_eval.py`, `td_gen.py` | `td_final.log` |
| Invisible Watermark | script only | `wm_eval.py`, `wm_fp.py`, `wm_null*.py` | |
| PVD Steganalysis | archived | `pvd_eval.py`, `pvd_rnd.py`, `pvd_miss.py` | `pvd_null.log`, `pvd_rnd.log`, `pvd_stego.log` |
| BPCS Steganalysis | archived | `bpcs_eval.py`, `bpcs_empty.py` | `bpcs_null.log`, `bpcs_stego.log` |
| Hidden Codes | archived | `codes_eval.py`, `codes_neg2.py`, `codes_lsb1.py` | `codes_neg*.log`, `codes_neg3.txt` |
| Trained Steganalysis | archived | `ml/rich_exp.py`, `ml/rich_eval.py`, `ml/mix_eval.py`, `ml/final_train.py`, `ml/real_eval.py`, `ml/real_sum.py`, `ml/sp_exp*.py`, `ml/col_exp.py` | `ml/real_eval_summary.txt`; cross validated rates in the `meta` of `gui/models/stego_*.npz` |
| Hide QR Code, Hide LSB Message, Faint Overlay | script only | `hide_eval.py`, `ean_eval.py`, `faint*.py`, `qr_lowc.py` | |
| Hide in JPEG Coefficients | archived | `hj_eval.py`, `hj_eval2.py` | `hj_eval*.txt`, `hj_rest.txt` |
| Hide in Palette | archived | `pal_eval3.py`, `pal_order.py` | `pal_final.log` |
| Adaptive Hiding (STC) | archived | `pa_eval.py`, `stc_t.py`, `ml/real_eval.py` | `pa_eval.txt`, `ml/real_eval_summary.txt` |
| Print Tracking Dots | archived | `dots_eval.py` | `dots_eval.txt` |

## Forgery benchmark

| Run | Status | Script | Saved output |
|---|---|---|---|
| Every detector, 36 camera photos shrunk to 1024 px, 1152 images (6668 s on 4 cores) | maintained | `eval/eval_benchmark.py DATA` | `eval/results/benchmark.json`, `benchmark.md`, `benchmark_rows.csv.gz` |
| Detectors of camera traces and JPEG history, 2048 px native resolution centre crops of the same photos, 1152 images | maintained | `eval/eval_benchmark.py DATA --crop 2048 --detectors cfa,chromatic,dimples,jpeg_compat,double_quant,jpeg_grid,jpeg_ghost` | `eval/results/benchmark_crop.json`, `benchmark_crop.md`, `benchmark_crop_rows.csv.gz` |

Both feed `gui/sherloq_app/data/benchmark.json` (the numbers in the tool
tree); `--app-data` rebuilds it from the saved results and `--rows FILE`
rebuilds the results from a saved rows file. The archived benchmark of the
original detectors (below) is superseded by these runs.

## Other evaluations in the archive

| Subject | Scripts | Saved output |
|---|---|---|
| Benchmark of the original detectors (ELA, Wavelet Blocking, Noiseprint, JPEG Ghost, Min/Max, Median Filtering, Copy-Move) | benchmark CLI | `bench_results/summary.md`, `bench_results/results.csv` |
| Multiple Compression | `dq_proto.py`, `dq_joint.py`, `dq_grid.py`, `mc_e2e.py` | `bench_dq/summary.md` |
| Composite Splicing (Noiseprint port) | benchmark CLI | `bench_np_fixed/summary.md`, `bench_np_fixed.log` |
| CFA Traces | `cfa_exp.py`, `cfa_blocks.py` | |
| Chromatic Aberration | `ca_exp.py`, `cs_eval.py`, `cs_fp.py` | |
| JPEG Dimples | `dimple_exp*.py` | |
| Spectral Fingerprint | `spec_exp.py` | |
| Dead/Hot Pixels | `hot_validate.py` | |
| Calibrated Scores, Blind Spots, Region Test | `calib_validate*.py`, `calib_e2e.py`, `blind_validate.py`, `blind_e2e.py`, `region_e2e.py` | |
| Processing History, Encoder Signature | `hist_e2e.py`, `hist_cases.py`, `enc_e2e.py` | `enc_lib.json` |
| Content Credentials | `c2pa_work/*.py` | |
| Text Steganography | `txt_eval.py` | |
| LSB Steganalysis | `lsb_exp.py`, `rs_exp.py`, `spa_exp.py`, `lsbm_proto.py` | |
| Generated region localization (not shipped; the "yosemite" rows used the GIMP edited inpainting input, not a generator output, and are invalid) | `ml/gen_exp.py`, `ml/gen_loc.py`, `ml/gen_loc_eval.py`, `ml/gen_blind.py` | `ml/gen_loc_eval.txt`, `ml/gen_blind.txt` |
| Install on Python 3.11 to 3.14 | | `lock*.txt`, `venv311_install.txt`, `suite313.txt` |
| Timing and memory | `time_tools.py`, `leak_check.py` | `timing_*.txt` |

## Gaps

All four measurements that had no script are now maintained evaluations or
tests. Still to port from the archive into maintained scripts (portable
paths, results saved under `eval/results/`): first the entries marked
script only, whose numbers exist nowhere but in `docs/tools.md`, then the
archived ones, newest first.

Run a maintained evaluation with the dataset root built by
`eval/fetch_datasets.py`:

    python eval/eval_xmp_history.py DATA
    python eval/eval_benchmark.py DATA --jobs 4
