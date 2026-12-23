# Experiments Overview

Current status of data collection, completed runs, and remaining supported experiments.

## 1. Data Collection (Complete)

| Variant | Layers | Merged Activations (`.pt`) | Merged Responses (`.json`) |
| --- | ---: | --- | --- |
| `olmo_model` | 32 | 384 / 384 (`train`, `test`, `val`) | 12 / 12 |
| `aya_expanse` | 32 | 384 / 384 (`train`, `test`, `val`) | 12 / 12 |
| `eurollm_9b` | 42 | 504 / 504 (`train`, `test`, `val`) | 12 / 12 |
| `llm_jp_3` | 32 | 384 / 384 (`train`, `test`, `val`) | 12 / 12 |
| `olmo_model_hypothesis_only` | 32 | 256 / 256 (`train`, `test` only) | 12 / 12 |
| `aya_expanse_hypothesis_only` | 32 | 256 / 256 (`train`, `test` only) | 12 / 12 |

All variants cover the 4 languages: `en`, `es`, `nl`, `jp`.

## 2. Completed Experiments

| Experiment | Scope | Outputs |
| --- | --- | --- |
| **Experiment 1 — full prompt (`lr`)** | `olmo_model`, `aya_expanse`, `eurollm_9b`, `llm_jp_3` · `en`, `es`, `nl`, `jp` · `standard` + `control` · all layers (`42` for `eurollm_9b`, `32` for others) | `data/experiment_results/experiment_1/` (48 `.pkl` total including hyp-only), `data/probes/*/logistic_regression/` (1,616 probes total), `data/csvs/probe_performance/test_{f1,marginal_f1}_lr.csv` (48 columns) |
| **Experiment 1 — hypothesis-only (`lr`)** | `olmo_model_hypothesis_only`, `aya_expanse_hypothesis_only` · `en`, `es`, `nl`, `jp` · `standard` + `control` · 32 layers | Included in the 48 `.pkl` files and `data/csvs/probe_performance/` CSVs above |
| **Regularization sweep (`C`) on `val`** | `olmo_model`, `aya_expanse` · `en`, `es`, `nl`, `jp` · 32 layers · `C ∈ {1e-5..10}` · `standard` + `control` (`test` untouched) | `data/csvs/c_sweep_val/`, `plots/c_sweep_val.png`, `michiel/c_sweep_val_findings.md` |

## 3. Supported Experiments Not Yet Run

### Experiment 1 (`experiment_1.py`)

- **Mass-mean (`mm`) for all 6 variants:**
  ```bash
  uv run experiment_1.py -m olmo_model aya_expanse eurollm_9b llm_jp_3 olmo_model_hypothesis_only aya_expanse_hypothesis_only -pt mm
  ```
- **Japanese original-labels ablation (`-fol`):**
  ```bash
  uv run experiment_1.py -pt lr -fol -l jp
  uv run experiment_1.py -pt mm -fol -l jp
  ```
- **Re-export CSVs after any new Experiment 1 runs:**
  ```bash
  uv run michiel/export_exp1_csvs.py
  uv run michiel/export_exp1_csvs.py --probe-type mm
  ```

### Validation Regularization Sweep (`michiel/sweep_lr_c_val.py`)

- **New model pair (`eurollm_9b`, `llm_jp_3`):**
  ```bash
  uv run michiel/sweep_lr_c_val.py -m eurollm_9b llm_jp_3 \
    --output-dir data/csvs/c_sweep_val_pair2 \
    --plot-path plots/c_sweep_val_pair2.png
  ```
  *(Pass a separate `--output-dir` / `--plot-path` so you don't overwrite the existing `olmo_model`/`aya_expanse` sweep outputs, or omit `-m` to run all 4 models together.)*

### Experiment 2 — Cross-Lingual Transfer & Refitting (`experiment_2.py`)

- Not yet run for any current model (defaults to `MODEL_NAMES`, so pass `-m` if running one pair at a time):
  ```bash
  uv run experiment_2.py -pt mm -nr 1
  uv run experiment_2.py -pt lr -nr 2 -ir 2
  uv run experiment_2.py -pt lr -nr 2 -ir 1000
  ```

### Experiment 3 — Zero-Shot Model Predictions (`experiment_3.py`)

- All 6 variants now have 12/12 `responses_merged.json` files, so Experiment 3 is unblocked.
- Run via `experiments_manager.ipynb` (`run_experiment_3(languages, model_names)`).

### Probe Similarity (`probe_similarity_experiment.py`)

- Cosine similarity across languages, layers, and refit iterations — not yet run for current models:
  ```bash
  uv run probe_similarity_experiment.py -m olmo_model aya_expanse eurollm_9b llm_jp_3 -t standard control -pt lr -e per_layer_two_metrics -sv
  uv run probe_similarity_experiment.py -m olmo_model aya_expanse eurollm_9b llm_jp_3 -t standard -pt lr -e per_extra_iter -nr 1 -ir 2 -sv
  uv run probe_similarity_experiment.py -m olmo_model aya_expanse eurollm_9b llm_jp_3 -t standard -pt lr -e per_extra_iter -nr 1 -ir 1000 -sv
  ```

## 4. Notes

- **Legacy CSVs:** Older CSVs sitting directly in `data/csvs/` (`test_f1_lr.csv`, `test_f1_mm.csv`, `test_a_*`, `test_b_*`, `test_marginal_*`) come from an earlier `olmo_model` + `tiny_aya_global` run and are separate from `data/csvs/probe_performance/`.
- **Layer counts:** `eurollm_9b` has **42 layers** vs. **32** for the other models; use normalized depth (`layer / n_layers`) when overlaying it on the same plot axis.
