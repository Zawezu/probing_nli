"""Empirical regularization sweep for LogisticRegression C on the validation split.

Trains fresh standard and control LR probes on the train split for a grid of C values
and evaluates macro-F1, accuracy, and selectivity (standard - control) on the val split.
Supports both GPU-accelerated exact L-BFGS-B (PyTorch CUDA + SciPy) and CPU
scikit-learn, with warm-starting along the ascending C regularization path.
The test split is never touched, and cached probes / experiment results on disk are not
modified.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# Ensure the repository root is on sys.path even when this script lives in a subdirectory.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Cap BLAS/OpenMP threads per process before importing numpy/scipy/torch.
# On wide thin-target matmuls (4439 x 4096 x 3), multi-threaded OpenBLAS spin-wait
# overhead makes L-BFGS dramatically slower than 1 thread per process, and capping
# threads avoids oversubscription across worker processes.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch as t
from scipy.optimize import minimize
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from parallel_utils import resolve_num_workers
from sick import SICKMergedDataset
from utils import (
    ACTIVATIONS_FOLDER,
    CSVS_FOLDER,
    LABEL_MAP,
    LANGUAGES,
    LANGUAGE_FULL_NAME_MAP,
    MODEL_NAMES,
    MODEL_THESIS_NAMES,
    PLOTS_FOLDER,
    get_number_of_layers_from_file,
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)

DEFAULT_C_VALUES: list[float] = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10]
SELECTED_C: float = 0.01
DEFAULT_OUTPUT_DIR = str((REPO_ROOT / CSVS_FOLDER / "c_sweep_val").resolve())
DEFAULT_PLOT_PATH = str((REPO_ROOT / PLOTS_FOLDER / "c_sweep_val.png").resolve())


def _merged_activation_path(
    model_name: str, language: str, split: str, layer_num: int
) -> Path:
    return (
        Path(ACTIVATIONS_FOLDER)
        / model_name
        / language
        / split
        / f"layer{layer_num}_merged.pt"
    )


def _macro_f1_and_acc(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Compute macro F1 (over supported classes) and accuracy, matching ExperimentResult."""
    labels = list(LABEL_MAP.values())
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    total = int(np.sum(cm))
    accuracy = float(np.trace(cm) / total) if total > 0 else 0.0

    per_class_f1: list[float] = []
    for idx in range(cm.shape[0]):
        row_sum = int(np.sum(cm[idx, :]))
        col_sum = int(np.sum(cm[:, idx]))
        if row_sum == 0 and col_sum == 0:
            continue
        recall = float(cm[idx, idx] / row_sum) if row_sum > 0 else 0.0
        precision = float(cm[idx, idx] / col_sum) if col_sum > 0 else 0.0
        f1 = (
            float(2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )
        per_class_f1.append(f1)

    macro_f1 = float(np.mean(per_class_f1)) if per_class_f1 else 0.0
    return macro_f1, accuracy


def _load_raw_layer_data(
    model_name: str, language: str, layer_num: int, force_original_labels: bool
) -> tuple[t.Tensor, t.Tensor, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load raw train/val activation tensors and standard/control label arrays."""
    train_path = _merged_activation_path(model_name, language, "train", layer_num)
    val_path = _merged_activation_path(model_name, language, "val", layer_num)

    if not train_path.exists():
        raise FileNotFoundError(f"Merged activation file not found at {train_path}")
    if not val_path.exists():
        raise FileNotFoundError(f"Merged activation file not found at {val_path}")

    X_train_t = t.load(train_path, weights_only=True)["activations"].cpu().float()
    X_val_t = t.load(val_path, weights_only=True)["activations"].cpu().float()

    sick_train = SICKMergedDataset(
        language, "train", force_original_labels=force_original_labels
    )
    sick_val = SICKMergedDataset(
        language, "val", force_original_labels=force_original_labels
    )

    y_train_std = np.asarray(
        sick_train.get_labels(0, len(X_train_t), "standard"), dtype=np.int64
    )
    y_val_std = np.asarray(
        sick_val.get_labels(0, len(X_val_t), "standard"), dtype=np.int64
    )
    y_train_ctrl = np.asarray(
        sick_train.get_labels(0, len(X_train_t), "control"), dtype=np.int64
    )
    y_val_ctrl = np.asarray(
        sick_val.get_labels(0, len(X_val_t), "control"), dtype=np.int64
    )

    return X_train_t, X_val_t, y_train_std, y_val_std, y_train_ctrl, y_val_ctrl


def _build_row(
    model_name: str,
    language: str,
    layer_num: int,
    c_val: float,
    std_metrics: dict[str, float | int],
    ctrl_metrics: dict[str, float | int],
) -> dict[str, Any]:
    return {
        "model_name": model_name,
        "language": language,
        "layer": layer_num,
        "C": c_val,
        "train_f1_standard": std_metrics["train_f1"],
        "val_f1_standard": std_metrics["val_f1"],
        "train_f1_control": ctrl_metrics["train_f1"],
        "val_f1_control": ctrl_metrics["val_f1"],
        "train_selectivity_f1": (
            float(std_metrics["train_f1"]) - float(ctrl_metrics["train_f1"])
        ),
        "val_selectivity_f1": (
            float(std_metrics["val_f1"]) - float(ctrl_metrics["val_f1"])
        ),
        "val_acc_standard": std_metrics["val_acc"],
        "val_acc_control": ctrl_metrics["val_acc"],
        "val_selectivity_acc": (
            float(std_metrics["val_acc"]) - float(ctrl_metrics["val_acc"])
        ),
        "n_iter_standard": std_metrics["n_iter"],
        "n_iter_control": ctrl_metrics["n_iter"],
        "weight_l2_standard": std_metrics["weight_l2"],
        "weight_l2_control": ctrl_metrics["weight_l2"],
    }


def _fit_path_sklearn(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_val_scaled: np.ndarray,
    y_val: np.ndarray,
    c_values: list[float],
    warm_start: bool,
) -> list[dict[str, float | int]]:
    """Fit LR probes along ascending C using scikit-learn on CPU."""
    results: list[dict[str, float | int]] = []
    clf = LogisticRegression(
        C=c_values[0],
        random_state=42,
        fit_intercept=True,
        max_iter=1000,
        class_weight="balanced",
        solver="lbfgs",
        warm_start=warm_start,
    )

    for c_val in c_values:
        if warm_start:
            clf.C = c_val
        else:
            clf = LogisticRegression(
                C=c_val,
                random_state=42,
                fit_intercept=True,
                max_iter=1000,
                class_weight="balanced",
                solver="lbfgs",
                warm_start=False,
            )
        clf.fit(X_train_scaled, y_train)

        train_preds = clf.predict(X_train_scaled)
        val_preds = clf.predict(X_val_scaled)

        train_f1, train_acc = _macro_f1_and_acc(y_train, train_preds)
        val_f1, val_acc = _macro_f1_and_acc(y_val, val_preds)

        results.append(
            {
                "train_f1": train_f1,
                "train_acc": train_acc,
                "val_f1": val_f1,
                "val_acc": val_acc,
                "n_iter": int(np.max(clf.n_iter_)),
                "weight_l2": float(np.linalg.norm(clf.coef_)),
            }
        )

    return results


def _evaluate_layer_sklearn(params: dict[str, Any]) -> list[dict[str, Any]]:
    """Run the ascending C path on CPU (sklearn) for one (model, language, layer)."""
    model_name: str = params["model_name"]
    language: str = params["language"]
    layer_num: int = params["layer_num"]
    c_values: list[float] = params["c_values"]
    force_original_labels: bool = params["force_original_labels"]
    warm_start: bool = params["warm_start"]

    (
        X_train_t,
        X_val_t,
        y_train_std,
        y_val_std,
        y_train_ctrl,
        y_val_ctrl,
    ) = _load_raw_layer_data(model_name, language, layer_num, force_original_labels)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_t.numpy())
    X_val_scaled = (X_val_t.numpy() - scaler.mean_) / scaler.scale_

    std_list = _fit_path_sklearn(
        X_train_scaled,
        y_train_std.astype(np.float32),
        X_val_scaled,
        y_val_std.astype(np.float32),
        c_values,
        warm_start=warm_start,
    )
    ctrl_list = _fit_path_sklearn(
        X_train_scaled,
        y_train_ctrl.astype(np.float32),
        X_val_scaled,
        y_val_ctrl.astype(np.float32),
        c_values,
        warm_start=warm_start,
    )

    return [
        _build_row(model_name, language, layer_num, c_val, std_m, ctrl_m)
        for c_val, std_m, ctrl_m in zip(c_values, std_list, ctrl_list)
    ]


def _fit_path_gpu(
    X_train: t.Tensor,
    y_train_np: np.ndarray,
    X_val: t.Tensor,
    y_val_np: np.ndarray,
    c_values: list[float],
    dtype: t.dtype,
    warm_start: bool,
) -> list[dict[str, float | int]]:
    """Fit exact balanced multinomial L2 logistic regression on GPU via L-BFGS-B.

    Matches scikit-learn's objective:
        (1 / sum(sw)) * sum_i sw_i * CE(X_i W^T + b, y_i) + (1 / (2 * C * sum(sw))) * ||W||_2^2
    where sw are 'balanced' class weights.
    """
    device = X_train.device
    n_samples, n_features = X_train.shape
    n_classes = len(LABEL_MAP)

    y_train = t.from_numpy(y_train_np).to(device=device, dtype=t.long)
    sw_np = compute_sample_weight("balanced", y_train_np)
    sw = t.from_numpy(sw_np).to(device=device, dtype=dtype)
    sw_sum = float(sw.sum().item())
    sw_norm = sw / sw_sum
    Y_oh = t.nn.functional.one_hot(y_train, n_classes).to(dtype=dtype)
    idx_arange = t.arange(n_samples, device=device)

    np_dtype = np.float32 if dtype == t.float32 else np.float64
    ftol = 1e-7 if dtype == t.float32 else 64.0 * np.finfo(np.float64).eps

    results: list[dict[str, float | int]] = []
    warm_params: np.ndarray | None = None

    for c_val in c_values:
        alpha = 1.0 / (c_val * sw_sum)

        def loss_and_grad(params_np: np.ndarray) -> tuple[float, np.ndarray]:
            P = (
                t.from_numpy(params_np.astype(np_dtype, copy=False))
                .to(device=device)
                .view(n_classes, n_features + 1)
            )
            W = P[:, :n_features]
            b = P[:, n_features]

            logits = X_train @ W.T + b
            log_probs = t.log_softmax(logits, dim=1)
            probs = t.exp(log_probs)

            nll = -(sw_norm * log_probs[idx_arange, y_train]).sum()
            reg = 0.5 * alpha * (W * W).sum()
            loss = float((nll + reg).item())

            diff = (probs - Y_oh) * sw_norm.unsqueeze(1)
            grad_W = diff.T @ X_train + alpha * W
            grad_b = diff.sum(dim=0)
            grad = (
                t.cat([grad_W, grad_b.unsqueeze(1)], dim=1)
                .reshape(-1)
                .cpu()
                .numpy()
                .astype(np.float64, copy=False)
            )
            return loss, grad

        if warm_start and warm_params is not None:
            x0 = warm_params.copy()
        else:
            x0 = np.zeros(n_classes * (n_features + 1), dtype=np.float64)

        res = minimize(
            loss_and_grad,
            x0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 1000, "ftol": ftol, "gtol": 1e-4},
        )
        warm_params = res.x

        P_opt = (
            t.from_numpy(res.x.astype(np_dtype, copy=False))
            .to(device=device)
            .view(n_classes, n_features + 1)
        )
        W_opt = P_opt[:, :n_features]
        b_opt = P_opt[:, n_features]

        train_preds = (X_train @ W_opt.T + b_opt).argmax(dim=1).cpu().numpy()
        val_preds = (X_val @ W_opt.T + b_opt).argmax(dim=1).cpu().numpy()

        train_f1, train_acc = _macro_f1_and_acc(y_train_np, train_preds)
        val_f1, val_acc = _macro_f1_and_acc(y_val_np, val_preds)

        results.append(
            {
                "train_f1": train_f1,
                "train_acc": train_acc,
                "val_f1": val_f1,
                "val_acc": val_acc,
                "n_iter": int(res.nit),
                "weight_l2": float(t.linalg.norm(W_opt).item()),
            }
        )

    return results


def _evaluate_layer_gpu(
    model_name: str,
    language: str,
    layer_num: int,
    c_values: list[float],
    force_original_labels: bool,
    dtype: t.dtype,
    warm_start: bool,
) -> list[dict[str, Any]]:
    """Run the ascending C path on CUDA GPU for one (model, language, layer)."""
    device = t.device("cuda")
    (
        X_train_t,
        X_val_t,
        y_train_std,
        y_val_std,
        y_train_ctrl,
        y_val_ctrl,
    ) = _load_raw_layer_data(model_name, language, layer_num, force_original_labels)

    # Standardize in float64 on GPU to match sklearn.preprocessing.StandardScaler closely.
    X_train_64 = X_train_t.to(device=device, dtype=t.float64)
    X_val_64 = X_val_t.to(device=device, dtype=t.float64)
    mean = X_train_64.mean(dim=0)
    scale = X_train_64.std(dim=0, unbiased=False)
    scale = t.where(scale == 0, t.ones_like(scale), scale)

    X_train_scaled = ((X_train_64 - mean) / scale).to(dtype=dtype)
    X_val_scaled = ((X_val_64 - mean) / scale).to(dtype=dtype)

    std_list = _fit_path_gpu(
        X_train_scaled,
        y_train_std,
        X_val_scaled,
        y_val_std,
        c_values,
        dtype=dtype,
        warm_start=warm_start,
    )
    ctrl_list = _fit_path_gpu(
        X_train_scaled,
        y_train_ctrl,
        X_val_scaled,
        y_val_ctrl,
        c_values,
        dtype=dtype,
        warm_start=warm_start,
    )

    return [
        _build_row(model_name, language, layer_num, c_val, std_m, ctrl_m)
        for c_val, std_m, ctrl_m in zip(c_values, std_list, ctrl_list)
    ]


def resolve_layers_for_model(
    model_name: str,
    explicit_layers: list[int] | None,
    num_layers: int | None,
    layer_stride: int,
) -> list[int]:
    """Determine which layer indices to evaluate for a model."""
    total_layers = get_number_of_layers_from_file(model_name)
    if explicit_layers is not None:
        invalid = [l for l in explicit_layers if l < 0 or l >= total_layers]
        if invalid:
            raise ValueError(
                f"Invalid layer indices {invalid} for {model_name} (0..{total_layers - 1})"
            )
        return sorted(set(explicit_layers))

    layers = list(range(0, total_layers, max(1, layer_stride)))
    if num_layers is not None:
        layers = layers[:num_layers]
    return layers


def plot_sweep_results(df: pd.DataFrame, plot_path: Path) -> None:
    """Plot val Standard F1, Control F1, and Selectivity vs. C (overall & per language)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(dict.fromkeys(df["model_name"].tolist()))
    languages = list(dict.fromkeys(df["language"].tolist()))
    n_models = len(models)

    fig, axes = plt.subplots(
        2,
        n_models,
        figsize=(6.2 * n_models, 8.2),
        sharex=True,
        squeeze=False,
    )

    for col_idx, model_name in enumerate(models):
        mdf = df[df["model_name"] == model_name]
        display_name = MODEL_THESIS_NAMES.get(model_name, model_name).title()

        # Top row: Mean across layers & languages for Standard F1, Control F1, and Selectivity.
        ax_top = axes[0, col_idx]
        agg = (
            mdf.groupby("C")[
                ["val_f1_standard", "val_f1_control", "val_selectivity_f1"]
            ]
            .agg(["mean", "std"])
            .sort_index()
        )
        c_vals = agg.index.to_numpy(dtype=float)

        series_specs = [
            ("val_f1_standard", "Standard F1 (val)", "#1f77b4", "o"),
            ("val_f1_control", "Control F1 (val)", "#d62728", "s"),
            ("val_selectivity_f1", "Selectivity (Std - Ctrl)", "#2ca02c", "^"),
        ]
        for col_name, label, color, marker in series_specs:
            mean_vals = agg[(col_name, "mean")].to_numpy(dtype=float)
            std_vals = agg[(col_name, "std")].to_numpy(dtype=float)
            ax_top.plot(
                c_vals,
                mean_vals,
                marker=marker,
                linewidth=2.0,
                color=color,
                label=label,
            )
            ax_top.fill_between(
                c_vals,
                mean_vals - std_vals,
                mean_vals + std_vals,
                color=color,
                alpha=0.14,
            )

        ax_top.axvline(
            SELECTED_C,
            color="black",
            linestyle="--",
            linewidth=1.2,
            label=f"Chosen C = {SELECTED_C:g}",
        )
        ax_top.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
        ax_top.set_xscale("log")
        ax_top.set_title(f"{display_name} — Mean across layers & languages")
        ax_top.set_ylabel("Macro F1 / Selectivity (val)")
        ax_top.grid(True, which="both", linestyle=":", alpha=0.5)
        ax_top.legend(loc="best", fontsize=8.5)

        # Bottom row: Per-language validation selectivity vs. C (averaged over layers).
        ax_bot = axes[1, col_idx]
        for lang in languages:
            ldf = mdf[mdf["language"] == lang]
            l_agg = (
                ldf.groupby("C")["val_selectivity_f1"]
                .agg(["mean", "std"])
                .sort_index()
            )
            lc_vals = l_agg.index.to_numpy(dtype=float)
            l_mean = l_agg["mean"].to_numpy(dtype=float)
            ax_bot.plot(
                lc_vals,
                l_mean,
                marker="o",
                linewidth=1.8,
                label=LANGUAGE_FULL_NAME_MAP.get(lang, lang),
            )

        ax_bot.axvline(
            SELECTED_C,
            color="black",
            linestyle="--",
            linewidth=1.2,
            label=f"Chosen C = {SELECTED_C:g}",
        )
        ax_bot.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
        ax_bot.set_xscale("log")
        ax_bot.set_xlabel("Logistic Regression C (inverse L2 strength, log scale)")
        ax_bot.set_ylabel("Validation Selectivity (Std - Ctrl F1)")
        ax_bot.set_title(f"{display_name} — Per-language selectivity")
        ax_bot.grid(True, which="both", linestyle=":", alpha=0.5)
        ax_bot.legend(loc="best", fontsize=8.5)

    fig.suptitle(
        "Validation-Set Regularization Sweep for Linear Probe (LRProbe)",
        fontsize=13,
        y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)


def run_c_sweep(
    model_names: list[str],
    languages: list[str],
    c_values: list[float],
    explicit_layers: list[int] | None = None,
    num_layers: int | None = None,
    layer_stride: int = 1,
    force_original_labels: bool = False,
    num_workers: int = 0,
    backend: str = "auto",
    dtype_name: str = "float32",
    warm_start: bool = True,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    plot_path: str | None = DEFAULT_PLOT_PATH,
) -> pd.DataFrame:
    """Execute the validation-set C sweep, save CSV summaries, and optionally plot."""
    if backend == "auto":
        resolved_backend = "gpu" if t.cuda.is_available() else "sklearn"
    else:
        resolved_backend = backend

    if resolved_backend == "gpu" and not t.cuda.is_available():
        raise RuntimeError(
            "Requested --backend gpu, but CUDA is not available. Use --backend sklearn."
        )

    c_values_sorted = sorted(set(c_values))

    layer_jobs: list[dict[str, Any]] = []
    for model_name in model_names:
        layers = resolve_layers_for_model(
            model_name, explicit_layers, num_layers, layer_stride
        )
        for language in languages:
            for layer_num in layers:
                layer_jobs.append(
                    {
                        "model_name": model_name,
                        "language": language,
                        "layer_num": layer_num,
                        "c_values": c_values_sorted,
                        "force_original_labels": force_original_labels,
                        "warm_start": warm_start,
                    }
                )

    total_jobs = len(layer_jobs)
    total_fits = total_jobs * len(c_values_sorted) * 2
    t_start = time.time()

    all_rows: list[dict[str, Any]] = []

    if resolved_backend == "gpu":
        gpu_dtype = t.float32 if dtype_name == "float32" else t.float64
        gpu_name = t.cuda.get_device_name(0)
        print(
            f"Sweeping {len(c_values_sorted)} C values across {total_jobs} "
            f"(model, language, layer) combinations ({total_fits} LR fits total) "
            f"on GPU ({gpu_name}, {dtype_name}, warm_start={warm_start})...",
            flush=True,
        )
        report_every = max(1, total_jobs // 20)
        for idx, job in enumerate(layer_jobs, start=1):
            rows = _evaluate_layer_gpu(
                job["model_name"],
                job["language"],
                job["layer_num"],
                c_values_sorted,
                force_original_labels=force_original_labels,
                dtype=gpu_dtype,
                warm_start=warm_start,
            )
            all_rows.extend(rows)
            if idx == total_jobs or idx % report_every == 0:
                print(
                    f"  [{idx}/{total_jobs}] {job['model_name']} {job['language']} "
                    f"layer {job['layer_num']} done ({time.time() - t_start:.1f}s elapsed)",
                    flush=True,
                )
    else:
        effective_workers = resolve_num_workers(num_workers, total_jobs)
        print(
            f"Sweeping {len(c_values_sorted)} C values across {total_jobs} "
            f"(model, language, layer) combinations ({total_fits} LR fits total) "
            f"on CPU sklearn ({effective_workers} worker(s), warm_start={warm_start})...",
            flush=True,
        )
        if effective_workers <= 1 or total_jobs <= 1:
            for idx, job in enumerate(layer_jobs, start=1):
                all_rows.extend(_evaluate_layer_sklearn(job))
                print(
                    f"  [{idx}/{total_jobs}] {job['model_name']} {job['language']} "
                    f"layer {job['layer_num']} done ({time.time() - t_start:.1f}s elapsed)",
                    flush=True,
                )
        else:
            with ProcessPoolExecutor(max_workers=effective_workers) as executor:
                future_to_job = {
                    executor.submit(_evaluate_layer_sklearn, job): job
                    for job in layer_jobs
                }
                done_count = 0
                report_every = max(1, total_jobs // 20)
                for future in as_completed(future_to_job):
                    job = future_to_job[future]
                    all_rows.extend(future.result())
                    done_count += 1
                    if done_count == total_jobs or done_count % report_every == 0:
                        print(
                            f"  [{done_count}/{total_jobs}] {job['model_name']} "
                            f"{job['language']} layer {job['layer_num']} done "
                            f"({time.time() - t_start:.1f}s elapsed)",
                            flush=True,
                        )

    df = (
        pd.DataFrame(all_rows)
        .sort_values(["model_name", "language", "layer", "C"])
        .reset_index(drop=True)
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    full_csv = out_path / "c_sweep_val_results.csv"
    df.to_csv(full_csv, index=False)
    print(f"Saved per-layer results to {full_csv}")

    summary_by_model = (
        df.groupby(["model_name", "C"], as_index=False)
        .agg(
            val_f1_standard_mean=("val_f1_standard", "mean"),
            val_f1_standard_std=("val_f1_standard", "std"),
            val_f1_control_mean=("val_f1_control", "mean"),
            val_f1_control_std=("val_f1_control", "std"),
            val_selectivity_f1_mean=("val_selectivity_f1", "mean"),
            val_selectivity_f1_std=("val_selectivity_f1", "std"),
            train_f1_standard_mean=("train_f1_standard", "mean"),
            train_f1_control_mean=("train_f1_control", "mean"),
            val_acc_standard_mean=("val_acc_standard", "mean"),
            val_acc_control_mean=("val_acc_control", "mean"),
            n_iter_standard_max=("n_iter_standard", "max"),
            n_iter_control_max=("n_iter_control", "max"),
            weight_l2_standard_mean=("weight_l2_standard", "mean"),
        )
        .sort_values(["model_name", "C"])
    )
    summary_model_csv = out_path / "c_sweep_val_summary_by_model.csv"
    summary_by_model.to_csv(summary_model_csv, index=False)
    print(f"Saved model-level summary to {summary_model_csv}")

    summary_by_model_lang = (
        df.groupby(["model_name", "language", "C"], as_index=False)
        .agg(
            val_f1_standard_mean=("val_f1_standard", "mean"),
            val_f1_control_mean=("val_f1_control", "mean"),
            val_selectivity_f1_mean=("val_selectivity_f1", "mean"),
            train_f1_control_mean=("train_f1_control", "mean"),
        )
        .sort_values(["model_name", "language", "C"])
    )
    summary_lang_csv = out_path / "c_sweep_val_summary_by_language.csv"
    summary_by_model_lang.to_csv(summary_lang_csv, index=False)
    print(f"Saved language-level summary to {summary_lang_csv}")

    print("\n=== Validation Sweep Summary (mean across selected layers & languages) ===")
    display_cols = [
        "model_name",
        "C",
        "val_f1_standard_mean",
        "val_f1_control_mean",
        "val_selectivity_f1_mean",
        "train_f1_control_mean",
        "n_iter_control_max",
    ]
    print(summary_by_model[display_cols].to_string(index=False, float_format="%.4f"))

    print("\n=== Best C per model (val split) ===")
    for model_name, grp in summary_by_model.groupby("model_name"):
        best_sel = grp.loc[grp["val_selectivity_f1_mean"].idxmax()]
        best_std = grp.loc[grp["val_f1_standard_mean"].idxmax()]
        print(
            f"{model_name}: "
            f"best selectivity at C={best_sel['C']:g} "
            f"(sel={best_sel['val_selectivity_f1_mean']:.4f}, "
            f"std={best_sel['val_f1_standard_mean']:.4f}, "
            f"ctrl={best_sel['val_f1_control_mean']:.4f}) | "
            f"best std F1 at C={best_std['C']:g} "
            f"(std={best_std['val_f1_standard_mean']:.4f}, "
            f"sel={best_std['val_selectivity_f1_mean']:.4f})"
        )

    if plot_path is not None:
        plot_file = Path(plot_path)
        plot_sweep_results(df, plot_file)
        print(f"\nSaved plot to {plot_file}")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Sweep LogisticRegression C on the validation split."
    )
    parser.add_argument(
        "-m",
        "--models",
        nargs="+",
        default=MODEL_NAMES,
        help=f"Model names (default: {MODEL_NAMES})",
    )
    parser.add_argument(
        "-l",
        "--languages",
        nargs="+",
        default=LANGUAGES,
        help=f"Language codes (default: {LANGUAGES})",
    )
    parser.add_argument(
        "-c",
        "--c-values",
        nargs="+",
        type=float,
        default=DEFAULT_C_VALUES,
        help=f"Grid of C values to evaluate (default: {DEFAULT_C_VALUES})",
    )
    parser.add_argument(
        "--layers",
        nargs="+",
        type=int,
        default=None,
        help="Explicit layer indices to evaluate (overrides -nl and --layer-stride)",
    )
    parser.add_argument(
        "-nl",
        "--num-layers",
        type=int,
        default=None,
        help="Limit to the first N layers after applying --layer-stride",
    )
    parser.add_argument(
        "--layer-stride",
        type=int,
        default=1,
        help="Evaluate every k-th layer (default: 1 = all layers; e.g. 4 for fast sweep)",
    )
    parser.add_argument(
        "-fol",
        "--force-original-labels",
        action="store_true",
        help="Use original (non-Japanese) labels for Japanese data",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "gpu", "sklearn"],
        default="auto",
        help="Solver backend: auto uses CUDA GPU when available, else CPU sklearn (default: auto)",
    )
    parser.add_argument(
        "--dtype",
        choices=["float32", "float64"],
        default="float32",
        help="GPU precision when --backend gpu/auto uses CUDA (default: float32)",
    )
    parser.add_argument(
        "--no-warm-start",
        action="store_true",
        help="Disable warm-starting along the ascending C regularization path",
    )
    parser.add_argument(
        "-j",
        "--num-workers",
        type=int,
        default=0,
        help="Worker processes for --backend sklearn (0 = auto up to CPU count, 1 = sequential)",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save CSV files (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--plot-path",
        default=DEFAULT_PLOT_PATH,
        help=f"Path to save summary figure (default: {DEFAULT_PLOT_PATH})",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip generating the plot PNG",
    )

    args = parser.parse_args()
    output_dir = str(Path(args.output_dir).resolve())
    plot_path = None if args.no_plot else str(Path(args.plot_path).resolve())

    # utils.py and sick.py use paths relative to the repo root (e.g. ./data/...).
    os.chdir(REPO_ROOT)

    run_c_sweep(
        model_names=args.models,
        languages=args.languages,
        c_values=sorted(set(args.c_values)),
        explicit_layers=args.layers,
        num_layers=args.num_layers,
        layer_stride=args.layer_stride,
        force_original_labels=args.force_original_labels,
        num_workers=args.num_workers,
        backend=args.backend,
        dtype_name=args.dtype,
        warm_start=not args.no_warm_start,
        output_dir=output_dir,
        plot_path=plot_path,
    )
