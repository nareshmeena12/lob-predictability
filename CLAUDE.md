# CLAUDE.md — working rules for this repo

Read `docs/SPEC.md` (what to build) and `docs/PLAN.md` (order and budget) before writing code. The paper is the reference: https://arxiv.org/abs/2211.13777. Where SPEC.md says **VERIFY**, read the named paper section and follow the paper; if you deviate, record it in `docs/DEVIATIONS.md` with one line of justification.

## Scope

- Work only on **Phase 1** (core replication + stock-characteristics analysis) until every Phase 1 milestone in PLAN.md is done. Do not add pooled models, foundation models, transformers or extra data until told.
- No linear attention, no seq2seq decoder, no L3 (order-level queue) inputs.

## Who runs what, and where

- Claude Code works in the local repo (Windows, `E:\Competitions\lob-predictability`): writes code, runs unit tests and tiny smoke runs on CPU. Do **not** start multi-hour jobs.
- Naresh runs the heavy jobs himself:
  - **Data build:** the 48-core Linux box if available, otherwise a Colab CPU runtime (see `docs/COLAB.md`).
  - **All training and evaluation:** Google Colab (A100 preferred; L4/T4 for debugging).
- For every heavy job, print the exact command (or notebook cell) he should run.
- Every script must work on a tiny slice first: `--limit-messages`, `--stocks AAPL`, `--max-epochs 1` style flags.

## Colab rules (training and evaluation run there)

- Code must run unchanged on Windows (local tests), Linux (data box) and Colab. Use `pathlib`, no shell-specific tricks inside Python.
- Sessions disconnect. Every training run **checkpoints every epoch** (model, optimizer, epoch, best val loss, RNG state) to Google Drive and **resumes automatically** from the last checkpoint. The launcher skips finished runs and resumes unfinished ones.
- Fast data, durable results: processed books are downloaded from Hugging Face to local disk (`/content/data`), never read from Drive. Checkpoints, logs, predictions and tables go to Drive (`/content/drive/MyDrive/lob-predictability/results`).
- Notebooks may contain experiment code (setup, run configuration, loops over runs, quick plots). Reusable logic lives in the `lobpred` package and is **imported** (`from lobpred.train.loop import train_run`), so the same functions run from notebooks, scripts and tests. Anything used by two notebooks, or behind a number in the report, goes into `src/`.
- Package functions take explicit arguments (config dict / dataclass, paths) and return results; no hidden global state, so they can be called repeatedly in one notebook session.
- Do not reinstall PyTorch on Colab; use the preinstalled build. Install the rest with `pip install -e .`.
- Mixed precision: bf16 on A100/L4; on T4 (no bf16) fall back to fp16 with a GradScaler. Choose automatically (`amp_dtype: auto`).
- The GitHub repo is **public**: never commit data, ITCH files, checkpoints or tokens. `HF_TOKEN` (for the private dataset) comes from Colab secrets or an environment variable, never from a file in the repo.

## Engineering rules

- **Speed is a requirement.** No Python loops over messages or events. ITCH parsing and book rebuild use `numba` (`@njit`, typed containers or preallocated arrays). Feature/label code is vectorised NumPy or PyTorch.
- **Stream** the `.gz` files (`gzip`/`pigz -dc` pipe or chunked `zlib`); never write the decompressed day to disk.
- Parallelise over **files** (one process per day) and over **stock-days** (process pool), never inside one ITCH stream.
- **GPU training is DataLoader-free:** load each stock's arrays to the GPU once, build 100-event windows by index arithmetic (`unfold` / gather), shuffle index tensors. Mixed precision per the Colab rules.
- Config-driven: `configs/full.yaml` (default) or `configs/mini.yaml` (fallback), both extending `configs/default.yaml`; `--config` selects one, CLI flags override. No hard-coded paths.
- Scripts are idempotent and resumable: skip outputs that already exist unless `--force`.
- Seed everything; log config, git hash, wall time and samples/s for every run to `results/runs/<run_id>/`.
- Integer prices internally (ITCH price × 10 000, int64). Convert to float only when building model inputs.

## Correctness rules

- The book rebuild must pass the checks in SPEC.md §2.5 on every stock-day; the build script fails loudly otherwise.
- Unit tests in `tests/` use small hand-written ITCH message sequences with known resulting books (add, partial execute, cancel, delete, replace, execution at a new price level, level emptying).
- No leakage: normalisation statistics, class thresholds γ and class weights come from **training days only**. Windows never cross day boundaries. Labels never look past the end of the day.

## Environment

- Python 3.11+ (match Colab's version), numba, numpy, polars, pyarrow, scipy, arch, huggingface_hub, pyyaml, matplotlib, pytest. PyTorch: Colab's preinstalled build; locally any recent CPU build is enough for tests.
- Runtime-specific paths come from the `runtime` profiles in `configs/default.yaml` (`--runtime local|colab|box|perlmutter`).
- Hugging Face dataset repo is **private**: `nareshmeena12/lob-predictability-data`. Nasdaq sells historical ITCH; never make the processed data public.

## Style

- Short modules, type hints, docstrings that say what and why. No notebooks in `src/`.
- When reporting results, state numbers with the test they came from; do not round away differences that matter for the MCS.
