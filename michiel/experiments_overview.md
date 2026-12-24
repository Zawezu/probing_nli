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

### 2a. List of Experiments
| Experiment | Scope | Outputs |
| --- | --- | --- |
| **Experiment 1 — full prompt (`lr` & `mm`)** | `olmo_model`, `aya_expanse`, `eurollm_9b`, `llm_jp_3` · `en`, `es`, `nl`, `jp` · `standard` + `control` · all layers (`42` for `eurollm_9b`, `32` for others) | `data/experiment_results/experiment_1/` (96 `.pkl` total across `lr`+`mm` incl. hyp-only), `data/probes/*/{logistic_regression,mass_mean}/` (1,616 probes each), `data/csvs/probe_performance/test_{f1,marginal_f1}_lr.csv` (`mm` CSV export pending) |
| **Experiment 1 — hypothesis-only (`lr` & `mm`)** | `olmo_model_hypothesis_only`, `aya_expanse_hypothesis_only` · `en`, `es`, `nl`, `jp` · `standard` + `control` · 32 layers | Included in the 96 `.pkl` files, `data/probes/`, and `lr` CSVs above (`mm` CSV export pending) |
| **Regularization sweep (`C`) on `val`** | All 4 models (`olmo_model`, `aya_expanse`, `eurollm_9b`, `llm_jp_3`) · `en`, `es`, `nl`, `jp` · all layers (`32`/`42`) · `C ∈ {1e-5..10}` · `standard` + `control` (`test` untouched) | `data/csvs/c_sweep_val/` (all 4 models), `plots/c_sweep_val.png`, `plots/c_sweep_val_pair2.png`, `michiel/c_sweep_val_findings.md` (currently summarizes `olmo_model` & `aya_expanse`) |

### 2b. Figures and Tables

#### Currently in the paper
- Table 1: direct reponse vs probing performance
- Figure 1: all4_by_model.pdf -> Probe F1 and selectivity per model
- Figure 2: dumbell plot -> Ratio of within-language F1 performance recovered after 0, 2, and 1000 iterations
- Figure 3: Retention of source-language performance after refitting a probe on another language.
- Figure 4: Layerwise cosine similarity between logistic-regression probes trained independently on each language (Olmo, top; Aya, bottom).
- Figure 5: Layerwise Euclidean similarity between logistic-regression probes trained independently on each language (Olmo, top; Aya, bottom).
- Figure 6: Figure 1 with JSICK vs SICK labels
- Figure 7: Comparison between the direct cross-lingual transfer (Experiment 4.3) with original SICK labels and JSICK labels.
- Figure 8: Cross-lingual probe transfer for Olmo against layer index (0–31).
- Figure 9: Cross-lingual probe transfer for Aya against layer index (0–31).
- Figure 10: Where in the network forgetting happens (for Olmo), same as Figure 3.
- Figure 11: Where in the network forgetting happens (for Aya), same as Figure 3.
- Figure 12: Mass-mean probes trained and tested within the same language at each layer, for Olmo (left) and Aya (right).

#### Updated / new
- Figure: C Sweep experiment

## 3. Supported Experiments Not Yet Run

### Experiment 1 (`experiment_1.py`)

- **Export `mm` CSVs** (results `.pkl` already exist for all 6 variants):
  ```bash
  uv run michiel/export_exp1_csvs.py --probe-type mm
  ```
- **Japanese original-labels ablation (`-fol`):**
  ```bash
  uv run experiment_1.py -pt lr -fol -l jp
  uv run experiment_1.py -pt mm -fol -l jp
  ```
  Then re-export CSVs (`uv run michiel/export_exp1_csvs.py` and `--probe-type mm`).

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

- **Legacy CSVs:** Older CSVs in `data/csvs/legacy/` (`test_f1_lr.csv`, `test_f1_mm.csv`, `test_a_*`, `test_b_*`, `test_marginal_*`) come from an earlier `olmo_model` + `tiny_aya_global` run and are separate from `data/csvs/probe_performance/`.
- **Layer counts:** `eurollm_9b` has **42 layers** vs. **32** for the other models; use normalized depth (`layer / n_layers`) when overlaying it on the same plot axis.
