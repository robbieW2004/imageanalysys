# Evaluation archive

The scripts and result files behind the measured numbers in the README,
copied verbatim from the working directory they were developed and run in
(December 2026). They are kept for provenance, not as a maintained suite:

* paths are absolute paths of that working directory (the dataset folders
  `cam/real`, `gen`, `bench_*` and so on lived next to the scripts);
* many files are prototypes and debugging steps of a module, kept because
  the final evaluation often imports from them (`*_lib.py`, `sp_exp.py`);
* result files (`.txt`, `.log`, `.json`, `.jsonl`, `.csv`, `.md`) are the
  outputs the README figures were read from.

Which file backs which README entry is listed in `eval/INDEX.md`; where the
datasets come from and how to rebuild them is in `eval/datasets.md`.
Maintained, portable evaluations live directly in `eval/`.
