# Validation-Set Regularization Sweep (`C`) Findings

Summary of the full validation sweep run via `michiel/sweep_lr_c_val.py` across all four models (`aya_expanse`, `olmo_model`, `llm_jp_3`: 32 layers `0..31`; `eurollm_9b`: 42 layers `0..41`), languages `en`, `es`, `nl`, `jp`, `train` fit / `val` eval, with `test` untouched.

- Data: `data/csvs/c_sweep_val/c_sweep_val_results.csv`, `data/csvs/c_sweep_val/c_sweep_val_summary_by_model.csv`, `data/csvs/c_sweep_val/c_sweep_val_summary_by_language.csv`
- Plots: `plots/c_sweep_val.png` (`aya_expanse` and `olmo_model`), `plots/c_sweep_val_pair2.png` (all 4 models; **note:** currently predates the `llm_jp_3` chat-template regeneration and should be regenerated to match the updated CSVs)

## Model-Level Summary (Mean / Peak Across All Layers and 4 Languages)

`peak` is the mean across the 4 languages of each language's best-layer standard validation F1. Selectivity is `val_f1_standard - val_f1_control`.

### `aya_expanse` and `olmo_model` (32 layers each)

| `C` | Aya Std F1 (mean / peak) | Aya Ctrl F1 (val / train) | Aya Selectivity | Olmo Std F1 (mean / peak) | Olmo Ctrl F1 (val / train) | Olmo Selectivity | `‖W‖₂` std (Aya / Olmo) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `1e-5` | `0.8066 / 0.8846` | `0.5244 / 0.5454` | `+0.2822` | `0.7591 / 0.8415` | `0.5581 / 0.5767` | `+0.2010` | `0.09 / 0.09` |
| `1e-4` | `0.8322 / 0.8891` | `0.6257 / 0.6796` | `+0.2065` | `0.7940 / 0.8519` | `0.6459 / 0.7045` | `+0.1481` | `0.22 / 0.24` |
| `1e-3` | `0.8445 / 0.8946` | `0.6994 / 0.8151` | `+0.1452` | `0.8119 /` **`0.8641`** | `0.7114 / 0.8359` | `+0.1005` | `0.64 / 0.72` |
| **`1e-2`** | **`0.8463 / 0.9001`** | **`0.7278`** `/ 0.9346` | `+0.1185` | **`0.8128`** `/ 0.8634` | **`0.7324`** `/ 0.9506` | `+0.0804` | `2.02 / 2.27` |
| `1e-1` | `0.8380 / 0.8983` | `0.7226 / 0.9938` | `+0.1154` | `0.8026 / 0.8566` | `0.7267 / 0.9967` | `+0.0759` | `5.10 / 5.69` |
| `1.0` | `0.8311 / 0.8941` | `0.7149 / 0.9995` | `+0.1163` | `0.7946 / 0.8528` | `0.7199 / 0.9996` | `+0.0746` | `9.63 / 10.88` |
| `10.0` | `0.8268 / 0.8915` | `0.7125 / 0.9996` | `+0.1143` | `0.7904 / 0.8528` | `0.7175 / 0.9996` | `+0.0729` | `14.14 / 16.02` |

### `eurollm_9b` (42 layers) and `llm_jp_3` (32 layers)

| `C` | EuroLLM Std F1 (mean / peak) | EuroLLM Ctrl F1 (val / train) | EuroLLM Selectivity | LLM-jp-3 Std F1 (mean / peak) | LLM-jp-3 Ctrl F1 (val / train) | LLM-jp-3 Selectivity | `‖W‖₂` std (EuroLLM / LLM-jp-3) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `1e-5` | `0.7750 / 0.8793` | `0.5804 / 0.6003` | `+0.1946` | `0.7493 / 0.8314` | `0.5703 / 0.5920` | `+0.1789` | `0.09 / 0.09` |
| `1e-4` | `0.8112 / 0.8888` | `0.6687 / 0.7073` | `+0.1425` | `0.7878 / 0.8513` | `0.6591 / 0.7098` | `+0.1287` | `0.23 / 0.24` |
| `1e-3` | **`0.8267 / 0.8956`** | `0.7371 / 0.8181` | `+0.0896` | **`0.8020 / 0.8690`** | `0.7258 / 0.8342` | `+0.0762` | `0.67 / 0.72` |
| **`1e-2`** | `0.8231 / 0.8937` | `0.7720 / 0.9241` | `+0.0511` | `0.8008 / 0.8638` | `0.7587 / 0.9448` | `+0.0421` | `2.13 / 2.29` |
| `1e-1` | `0.8125 / 0.8883` | **`0.7756`** `/ 0.9909` | `+0.0369` | `0.7891 / 0.8571` | **`0.7590`** `/ 0.9962` | `+0.0301` | `5.98 / 6.07` |
| `1.0` | `0.8037 / 0.8843` | `0.7695 / 0.9995` | `+0.0341` | `0.7805 / 0.8500` | `0.7518 / 0.9996` | `+0.0287` | `12.49 / 11.99` |
| `10.0` | `0.7983 / 0.8815` | `0.7679 / 0.9996` | `+0.0304` | `0.7744 / 0.8453` | `0.7493 / 0.9996` | `+0.0251` | `20.46 / 18.95` |

## Key Takeaways

1. **`C = 0.001` and `C = 0.01` form a narrow plateau across all four models:**
   - `C = 0.01` maximizes mean standard validation F1 on `aya_expanse` (`0.8463`, peak `0.9001`) and `olmo_model` (`0.8128`, peak `0.8634` vs. `0.8641` at `C = 0.001`).
   - `C = 0.001` edges out `C = 0.01` slightly on `eurollm_9b` (`0.8267` vs. `0.8231`, delta `-0.0036`; peak `0.8956` vs. `0.8937`) and `llm_jp_3` (`0.8020` vs. `0.8008`, delta `-0.0011`; peak `0.8690` vs. `0.8638`).
   - Across the 16 `(model, language)` combinations, `C = 0.01` wins standard val F1 on 6 (`en`, `es`, `jp` on Aya; `en`, `es` on OLMo; `jp` on LLM-jp-3) and `C = 0.001` wins on 10 (`nl` on Aya; `jp`, `nl` on OLMo; all four languages on EuroLLM-9B; `en`, `es`, `nl` on LLM-jp-3).
2. **Clear underfitting and overfitting boundaries:**
   - `C <= 1e-4` underfits standard NLI validation F1 on every model.
   - `C >= 0.1` overfits across the board: standard validation F1 declines monotonically from `C = 0.01` onward on all 4 models and all 16 `(model, language)` pairs, control training F1 saturates at `99.1–100%`, and standard weight norms grow sharply (mean `‖W‖₂` across all 4 models rises from `2.17` at `C = 0.01` to `5.73` at `C = 0.1`, `11.34` at `C = 1.0`, and `17.62` at `C = 10.0`).
   - Every fit at `C <= 0.1` converges well below `max_iter = 1000` (maximum `667` iterations across all models). Only a handful of standard fits hit the iteration cap at `C >= 1.0` (`eurollm_9b`: 3 at `C = 1.0`, 1 at `C = 10.0`; `olmo_model`: 1 at `C = 1.0`).
3. **Conservative selectivity benchmark (with lower selectivity on EuroLLM-9B and LLM-jp-3):**
   - Validation F1 on the noun-based control task peaks at `C = 0.01` on `aya_expanse` (`0.7278`) and `olmo_model` (`0.7324`), and sits within `0.004` of its `C = 0.1` peak on `eurollm_9b` (`0.7720` vs. `0.7756`) and `llm_jp_3` (`0.7587` vs. `0.7590`). Evaluating selectivity (`standard - control`) at `C = 0.01` therefore tests NLI against the strongest (or nearly strongest) linear control baseline rather than inflating selectivity by heavily shrinking the control probe (as happens at `C <= 1e-4`).
   - `eurollm_9b` and `llm_jp_3` achieve noticeably higher control validation F1 (`0.7720` and `0.7587` at `C = 0.01`) than `aya_expanse` and `olmo_model` (`0.7278` and `0.7324`), resulting in substantially lower mean selectivity (`+0.0511` and `+0.0421` vs. `+0.1185` and `+0.0804`). On `llm_jp_3` Dutch (`nl`), mean selectivity turns slightly negative at `C >= 0.01` (`-0.0123` at `C = 0.01`, falling to `-0.0342` at `C = 10.0`).
4. **Robust qualitative rankings across every `C`:**
   - All three model rankings are completely invariant from `C = 1e-5` to `10.0`:
     - **Standard val F1:** `aya_expanse > eurollm_9b > olmo_model > llm_jp_3`
     - **Selectivity:** `aya_expanse > olmo_model > eurollm_9b > llm_jp_3`
     - **Control val F1:** `eurollm_9b > llm_jp_3 > olmo_model > aya_expanse`
   - Fixing a single `C = 0.01` (matching `probes.py`) across layers, languages, and tasks keeps probe capacity and weight geometry comparable (`‖W‖₂ ≈ 2.02–2.29`) for selectivity, cross-lingual transfer (Experiment 2), and probe similarity analysis. As a natural sensitivity neighbor, `C = 0.001` changes mean standard F1 by at most `0.0036` while increasing mean selectivity by `+0.020–0.039`.

## Relation to Related Work

- **Control tasks & probe capacity (Hewitt & Liang, 2019):** Hewitt & Liang introduce word-type control tasks and show that overly expressive or under-regularized probes memorize arbitrary input-label mappings, collapsing selectivity; they therefore recommend constraining probe complexity (e.g., via L2 regularization). Our noun-based control task (`noun_based_control_label` in `sick.py`) follows this framework, and the sweep directly reproduces the expected complexity–selectivity trade-off across all four models in our high-dimensional setting ($3 \times 4096$ weights vs. $4439$ training samples): `C >= 0.1` memorizes the control training set (`99.1–100%`) and hurts generalization, whereas `C <= 1e-4` inflates selectivity by shrinking the high-rank control task much harder than the NLI signal.
- **Recoverability vs. selectivity trade-off (Pimentel et al., 2020):** Balancing Hewitt & Liang's complexity constraint against the goal of faithfully recovering linearly encoded task information, `C = 0.01` sits right on the peak plateau of standard validation F1 (exact max on `aya_expanse` and `olmo_model`, within `0.0036` of `C = 0.001` on `eurollm_9b` and `llm_jp_3`) just before the overfitting cliff, while holding selectivity to a conservative benchmark (since `val_f1_control` peaks or nearly peaks there across all four models).
- **Fixed capacity & hyperparameter-free triangulation:** Keeping `C` fixed across layers, languages, and standard/control tasks ensures apples-to-apples selectivity scores and comparable weight geometries for cosine-similarity comparisons (`probe_similarity_experiment.py`) and cross-lingual refitting (`experiment_2.py`). Comparing `LRProbe (C = 0.01)` against the hyperparameter-free mass-mean probe (`MMProbe`) further verifies that qualitative findings are not artifacts of `C`.
