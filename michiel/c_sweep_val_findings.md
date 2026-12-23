# Validation-Set Regularization Sweep (`C`) Findings

Summary of the full 32-layer validation sweep run via `michiel/sweep_lr_c_val.py` (`aya_expanse` and `olmo_model`, languages `en`, `es`, `nl`, `jp`, layers `0..31`, `train` fit / `val` eval, `test` untouched).

- Data: `data/csvs/c_sweep_val/c_sweep_val_summary_by_model.csv`, `data/csvs/c_sweep_val/c_sweep_val_summary_by_language.csv`
- Plot: `plots/c_sweep_val.png`

## Model-Level Summary (Mean / Peak Across 32 Layers and 4 Languages)

| `C` | Aya Std F1 (mean / peak) | Aya Ctrl F1 (val / train) | Aya Selectivity | Olmo Std F1 (mean / peak) | Olmo Ctrl F1 (val / train) | Olmo Selectivity | Mean `‖W‖₂` (std) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `1e-5` | `0.8066 / 0.8846` | `0.5244 / 0.5454` | `+0.2822` | `0.7591 / 0.8415` | `0.5581 / 0.5767` | `+0.2010` | `0.09` |
| `1e-4` | `0.8322 / 0.8891` | `0.6257 / 0.6796` | `+0.2065` | `0.7940 / 0.8519` | `0.6459 / 0.7045` | `+0.1481` | `0.23` |
| `1e-3` | `0.8445 / 0.8946` | `0.6994 / 0.8151` | `+0.1452` | `0.8119 /` **`0.8641`** | `0.7114 / 0.8359` | `+0.1005` | `0.68` |
| **`1e-2`** | **`0.8463 / 0.9001`** | **`0.7278`** `/ 0.9346` | `+0.1185` | **`0.8128`** `/ 0.8634` | **`0.7324`** `/ 0.9506` | `+0.0804` | `2.14` |
| `1e-1` | `0.8380 / 0.8983` | `0.7226 / 0.9938` | `+0.1154` | `0.8026 / 0.8566` | `0.7267 / 0.9967` | `+0.0759` | `5.39` |
| `1.0` | `0.8311 / 0.8941` | `0.7149 / 0.9995` | `+0.1163` | `0.7946 / 0.8528` | `0.7199 / 0.9996` | `+0.0746` | `10.26` |
| `10.0` | `0.8268 / 0.8915` | `0.7125 / 0.9996` | `+0.1143` | `0.7904 / 0.8528` | `0.7175 / 0.9996` | `+0.0729` | `15.08` |

## Key Takeaways

1. **`C = 0.01` maximizes mean standard validation F1 for both models:** `0.8463` on Aya Expanse (peak `0.9001`) and `0.8128` on OLMo (peak `0.8634`, virtually tied with `0.8641` at `C = 0.001`). Across languages, `C = 0.01` wins or ties standard val F1 on `en`, `es`, and `jp` (Aya) and `en` and `es` (OLMo), with only `nl` slightly favoring `0.001` (`+0.007`).
2. **Clear underfitting and overfitting boundaries:**
   - `C <= 1e-4` underfits standard NLI F1 on both models.
   - `C >= 0.1` overfits: validation F1 declines monotonically on both models and every language, control training F1 saturates at `99.4–100%`, and weight norms grow sharply (`‖W‖₂` from `~2.1` to `~15.1`).
3. **Conservative selectivity benchmark:** Validation F1 on the noun-based control task also peaks at `C = 0.01` (`0.7278` Aya, `0.7324` OLMo). Evaluating selectivity (`standard - control`) at `C = 0.01` therefore tests NLI against the strongest linear control baseline rather than inflating selectivity by heavily shrinking the control probe (as happens at `C <= 1e-4`, where extreme L2 suppresses the high-rank noun control task faster than the NLI signal).
4. **Robust qualitative rankings:** `aya_expanse` outperforms `olmo_model` in both standard F1 and selectivity at every `C` from `1e-5` to `10.0`. Fixing a single `C = 0.01` across layers, languages, and tasks keeps probe capacity and weight geometry comparable for selectivity, cross-lingual transfer (Experiment 2), and probe similarity analysis.

## Relation to Related Work

- **Control tasks & probe capacity (Hewitt & Liang, 2019):** Hewitt & Liang introduce word-type control tasks and show that overly expressive or under-regularized probes memorize arbitrary input-label mappings, collapsing selectivity; they therefore recommend constraining probe complexity (e.g., via L2 regularization). Our noun-based control task (`noun_based_control_label` in `sick.py`) follows this framework, and the sweep directly reproduces the expected complexity–selectivity trade-off in our high-dimensional setting ($3 \times 4096$ weights vs. $4439$ training samples): `C >= 0.1` memorizes the control training set (`99.4–100%`) and hurts generalization, whereas `C <= 1e-4` inflates selectivity by shrinking the high-rank control task much harder than the NLI signal.
- **Recoverability vs. selectivity trade-off (Pimentel et al., 2020):** Balancing Hewitt & Liang's complexity constraint against the goal of faithfully recovering linearly encoded task information, `C = 0.01` achieves peak mean standard validation F1 on both models right before the overfitting cliff while holding selectivity to a conservative benchmark (since `val_f1_control` also peaks there).
- **Fixed capacity & hyperparameter-free triangulation:** Keeping `C` fixed across layers, languages, and standard/control tasks ensures apples-to-apples selectivity scores and comparable weight geometries for cosine-similarity comparisons (`probe_similarity_experiment.py`) and cross-lingual refitting (`experiment_2.py`). Comparing `LRProbe (C = 0.01)` against the hyperparameter-free mass-mean probe (`MMProbe`) further verifies that qualitative findings are not artifacts of `C`.

