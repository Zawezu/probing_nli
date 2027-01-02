# Recent Changes (2026-12-23 to 2027-01-02)

Brief high-level summary of work across the probing experiments and plotting repositories over the last couple of weeks.

## 1. Models & Data Integrity

- **Expanded to four models:** Added EuroLLM-9B-Instruct (42 layers) and LLM-jp-3-7.2B-Instruct (32 layers) alongside OLMo-3-7B-Instruct and Aya-Expanse-8B (32 layers each).
- **Fixed LLM-jp-3 prompt formatting:** The bundled chat template dropped system instructions and prepended Japanese boilerplate to non-Japanese prompts. It was replaced with a template that places the system prompt at the start of the user instruction block, and all LLM-jp-3 activations and responses were regenerated.
- **Addressed truncated generations:** Added support for regenerating responses with a higher token budget when verbose outputs (notably LLM-jp-3 in Japanese) were cut off before emitting a label.

## 2. Pipeline & Infrastructure

- **Faster activation recording and merging:** Streamlined activation capture, made layer-count caching safe for parallel runs, separated model downloading from loading, and added tooling for merging batched outputs.
- **Cluster workflow support:** Added runbooks, batch scripts, and GPU monitoring helpers for running experiments on cluster infrastructure.
- **Cleanup and dependency refresh:** Removed obsolete/scratch files and updated project metadata, README, and locked dependencies.

## 3. Experiments & Methodology

- **Experiment 1 (in-language probing):** Completed full-prompt, hypothesis-only (OLMo and Aya), and Japanese original-label ablations across both logistic-regression and mass-mean probes, including post-fix reruns for LLM-jp-3.
- **Regularization sweep on validation:** Swept logistic-regression regularization strengths across all four models without touching the test set. Results confirmed that the chosen setting sits on a narrow validation plateau just before overfitting, and that model rankings remain invariant across regularization strengths (though EuroLLM-9B and LLM-jp-3 show higher control F1 and lower selectivity than Aya and OLMo).
- **Experiment 2 (cross-lingual transfer & refitting):** Completed transfer and refitting runs across all four models, all twelve directed language pairs, both standard and control tasks, and multiple refitting iteration budgets for logistic regression (plus direct transfer for mass-mean probes).
- **Experiment 2 Japanese original-label ablation:** Completed direct-transfer comparisons for the six cross-lingual pairs involving Japanese across all four models and both probe types.
- **Probe similarity fix:** Updated similarity and distance calculations to exclude unregularized intercept terms by default so comparisons reflect weight-direction alignment rather than class-prior skew, and refreshed the exported similarity results.
- **Experiment 3 (direct prompting):** Added flexible evaluation, reporting, confusion-matrix, precision/recall, and CSV export options, and exported the latest metrics.

## 4. Plotting

- **New plotting repository and figures:** Set up a dedicated plotting workflow, synced recent experiment outputs, and added compact ACL-style plots for the regularization sweep, cross-lingual recovery dumbbells, retention slopegraphs, grouped probe similarity, and the Japanese label ablation.
- **Ongoing local updates:** Added mass-mean overlay and single-column options for main probing figures, as well as a diverging bar plot comparing direct transfer with original SICK versus JSICK labels across all four models.

## 5. Caveats & Open Items

- **Status documentation lags slightly:** Earlier overview notes predate the intercept-exclusion similarity fix, the latest direct-prompting export, and the Japanese original-label transfer ablation; one validation-sweep plot note also flags an outdated pre-fix figure.
- **Incomplete sync and uncommitted work:** Mass-mean transfer exports are not yet copied into the plotting folder, and the newest plotting changes and figures remain uncommitted.
- **Scope limits:** The Japanese original-label transfer ablation covers only direct transfer (no refitting iterations) on the six cross-lingual Japanese pairs. Multi-iteration probe similarity was not run for the control task and its tables are printed rather than saved. Direct-prompting results are stored only as exported summary metrics without cached intermediate result objects.
