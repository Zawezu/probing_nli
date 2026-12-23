# Snellius Runbook: Generating Activations on `gpu_h100`

Steps to set up the environment, verify CUDA and model downloads, smoke-test one job, and generate merged activations and responses across all models and languages using [run_activations.sbatch](run_activations.sbatch).

Run steps 1–3 on the **login node** (has internet access). Run steps 4–5 on the **`gpu_h100` partition**.

---

## 1. Place the repo on suitable storage

Keep the repo (or symlink `models/` and `data/`) on a filesystem with enough quota for:
- Two model checkpoints (~30 GB total: `olmo_model` and `aya_expanse`)
- Merged activations and responses (~20 GB total across all models, languages, and splits)

```bash
cd /path/to/probing_nli
mkdir -p logs
```

Make sure `data/sick/SICK_merged.json` is present. If not, copy it over or build it from the raw SICK files:

```bash
.venv/bin/python sick.py
```

---

## 2. Set up the Python environment

Rebuild `.venv` directly on Snellius instead of copying a local `.venv`. `pyproject.toml` pins Python `3.12.x` and `torch == 2.10.0+cu130`:

```bash
uv sync
.venv/bin/python --version
```

- If step 4 reports a CUDA driver / `cu130` mismatch, install a matching PyTorch CUDA wheel inside `.venv`.
- If your Snellius setup requires environment modules, uncomment/add the relevant `module load` lines in `run_activations.sbatch`.

---

## 3. Download the models (login node)

Redirect HuggingFace's cache off `$HOME` onto Snellius scratch storage before downloading (see [SURF Snellius Storage](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/85295828/Storage)): `/scratch-shared/$USER` is shared across login and compute nodes (no backups; files untouched for 14 days are auto-deleted, vs. 6 days on node-local `/scratch-local` / `$TMPDIR`).

`aya_expanse` (`CohereLabs/aya-expanse-8b`) is a gated HuggingFace repository. `models.py` checks `huggingface_key.txt` (gitignored) first and falls back to `HF_TOKEN`:

```bash
# Keep the HuggingFace download cache on shared scratch instead of ~/.cache/huggingface
mkdir -p "/scratch-shared/$USER/hf_cache"
export HF_HOME="/scratch-shared/$USER/hf_cache"

# Either save your token to huggingface_key.txt, or export it:
# export HF_TOKEN="hf_..."

.venv/bin/python models.py
ls -lh models/olmo_model models/aya_expanse
```

> **Note:** `models.py` saves full checkpoints to `models/` (~30 GB), and `activations.py` loads them from `models/` with `local_files_only=True`. After verifying `models/` above, you can optionally delete `/scratch-shared/$USER/hf_cache` to free scratch quota (or leave it to auto-expire after 14 days); `HF_HOME` does not need to be set in `run_activations.sbatch`.

---

## 4. Smoke-test on one H100 slice

### 4a. Interactive CUDA + debug check

Request one 1/4-node `gpu_h100` slice (16 CPUs, 1 H100, 180 GiB host RAM):

```bash
srun --partition=gpu_h100 --nodes=1 --ntasks=1 --cpus-per-task=16 --gpus=1 --time=00:10:00 --pty bash
```

Inside the allocated GPU node:

```bash
nvidia-smi
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
.venv/bin/python activations.py olmo_model en 128 debug
exit
```

> **Note:** `debug` runs 2 small batches of `train` only and writes directly to `./data/`. Remove those debug files before running the real job if you want a clean directory.

### 4b. Full end-to-end test with task 0 (`olmo_model`, `en`)

Always run `sbatch` from the repo root so `SLURM_SUBMIT_DIR` points to this directory:

```bash
sbatch --array=0 run_activations.sbatch
```

This tests the full `$TMPDIR` staging flow: generation into node-local scratch, merging (restoring original dataset order via `sample_indices`/`sample_index`), atomic `n_layers.txt` copy, and copy-back of `layer*_merged.pt` and `responses_merged.json` only.

---

## 5. Monitor, verify task 0, and launch the remaining 7 tasks

### Monitor

```bash
squeue -u $USER
tail -f logs/gen_acts_<jobid>_0.out
```

After completion, inspect status, elapsed time, and peak memory:

```bash
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,ExitCode
cat logs/gen_acts_<jobid>_0.err
```

### Verify outputs

```bash
ls -lh data/activations/olmo_model/n_layers.txt
ls -lh data/activations/olmo_model/en/train/layer*_merged.pt | head
ls -lh data/responses/olmo_model/en/train/responses_merged.json
```

Quick sanity check on shapes, counts, and decoded responses:

```bash
.venv/bin/python -c "
import json, torch as t
x = t.load('data/activations/olmo_model/en/train/layer0_merged.pt', weights_only=True)['activations']
print('activations shape:', x.shape, x.dtype)
recs = json.load(open('data/responses/olmo_model/en/train/responses_merged.json'))
print('num responses:', len(recs))
for r in recs[:5]:
    print(r['original_id'], repr(r['response']))
"
```

### Run the remaining array tasks

Optionally increase `BATCH_SIZE` in `run_activations.sbatch` (e.g. `256` or `512`) if task 0 had comfortable headroom. Then submit tasks `1-7`:

```bash
sbatch --array=1-7 run_activations.sbatch
```

*(If task 0 was only a throwaway test, submit all 8 with `sbatch run_activations.sbatch`.)*

When finished, verify every task succeeded:

```bash
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,ExitCode
```

Check `logs/gen_acts_<jobid>_*.err` for any unexpected warnings or errors.

---

## Notes & reminders

- **Expected runtime:** `SICK_merged.json` has 9,840 samples per language (`train`: 4,439, `test`: 4,906, `val`: 495). Each `(model, language)` task is expected to take roughly **2–10 minutes** on an H100; `run_activations.sbatch` requests `--time=00:30:00` as a safe margin (max allowed on `gpu_h100` is `120:00:00`).
- **Billing:** `gpu_h100` bills at **192 SBU per GPU-hour**, charged only for actual elapsed time.
- **No separate merge job needed:** `run_activations.sbatch` merges activations and responses inside `$TMPDIR` automatically before copying back.
- **`$TMPDIR` trade-off:** if a task crashes or hits walltime mid-run, intermediate batch files in `$TMPDIR` are lost — just re-run that task index with `sbatch --array=<task_id> run_activations.sbatch`.
