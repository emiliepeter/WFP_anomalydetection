# pylint: disable=C0103
"""
Plotting SHAP utilities.

Utility functions for generating SHAP plots and explainability visualizations for autoencoder
models.
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import shap
import torch

sys.path.append(os.path.dirname(os.path.dirname(__file__)))  # pylint: disable=C0413

# from ml_model.autoencoder import Autoencoder
from ml_model.autoencoder_v2 import DynamicAutoencoder
from utils.utils import load_config

config = load_config()
figsize = config["figures"]["figsize"]
figsize_max = config["figures"]["figsize_max"]
figsize_vertical = config["figures"]["figsize_vertical"]


def generate_predict_fn(model):
    """
    Wrap the model into a prediction function for SHAP KernelExplainer.

    SHAP expects predict_fn to be a callable function that only takes X.
    """

    def predict_fn(x):
        """
        Compute mean squared error (MSE) per sample.

        Define prediction function (same as compute_reconstruction_error in autoencoder): MSE per
        sample.
        """
        x_tensor = torch.tensor(x, dtype=torch.float32)
        with torch.no_grad():
            x_hat = model(x_tensor).numpy()
        return np.mean((x - x_hat) ** 2, axis=1)

    return predict_fn


def recreate_ml_model_architecture(train_tensor, model_torch):
    """Recreate autoencoder machine learning model architecture."""
    X = train_tensor.numpy()
    # model = Autoencoder(input_dim=X.shape[1])
    model = DynamicAutoencoder(
        input_dim=X.shape[1], latent_dim=16, hidden_dims=[96, 64, 32], dropout=0.1
    )
    model.load_state_dict(model_torch)
    model.eval()

    return X, model


def shap_compute_explainability(
    X,
    model,
    feature_names=None,
    background_size: int = 100,
    anomalies_only: bool = False,
    max_samples: int = 50,
    anomalies_sorted=None,
):
    """Explain autoencoder with SHAP."""
    # Subset to explain
    if anomalies_only:
        indices = anomalies_sorted[:max_samples]
        X_explain = X[indices]
    else:
        X_explain = X[:max_samples]

    # Build explainer
    predict_fn = generate_predict_fn(model)

    background = np.array(
        X[np.random.choice(X.shape[0], background_size, replace=False)], dtype=float
    )
    background = np.nan_to_num(background, nan=0.0)

    explainer = shap.KernelExplainer(predict_fn, background)

    # Fill NaNs with 0 for computation
    na_mask = np.isnan(X_explain)
    X_filled = np.nan_to_num(X_explain, nan=0.0)

    # Compute SHAP values and explanation
    shap_values = explainer.shap_values(X_filled)

    # Restore NaNs in SHAP values
    shap_values = np.array(shap_values)
    shap_values[na_mask] = np.nan

    if np.isscalar(explainer.expected_value):
        base_values = np.full(shap_values.shape[0], explainer.expected_value)
    else:
        base_values = explainer.expected_value

    shap_explanation = shap.Explanation(
        values=shap_values,
        base_values=base_values,
        data=X_filled,
        feature_names=feature_names,
    )

    # Top features
    top_indices = np.argsort(np.nanmean(np.abs(shap_values), axis=0))[-6:][::-1]
    top_features = [feature_names[i] for i in top_indices]

    return shap_values, explainer, shap_explanation, X_filled, top_features


def plot_shap_feature_importance_bar(shap_explanation, max_display: int = 10, save_path=None):
    """Plot a SHAP bar plot."""
    plt.figure(figsize=figsize)
    shap.plots.bar(shap_explanation, max_display=max_display, show=False)
    plt.gcf().set_size_inches(figsize)
    plt.xticks(fontsize=8)
    plt.yticks(fontsize=8)
    plt.gca().xaxis.label.set_fontsize(8)
    plt.title("SHAP Feature Importance", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_shap_partial_dependence(
    shap_values,
    X_explain,
    feature_names,
    top_features,
    nrows=3,
    ncols=2,
    save_path=None,
):
    """Plot a SHAP partial dependence plot."""
    _fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize)
    axes = np.array(axes).reshape(-1)
    n_features = len(top_features)

    for i, feature in enumerate(top_features):
        feature_idx = feature_names.index(feature)
        shap.dependence_plot(
            feature_idx,
            shap_values,
            X_explain,
            feature_names=feature_names,
            ax=axes[i],
            show=False,
        )
        axes[i].set_title(f"{feature_names[feature_idx]}", fontsize=12)
        axes[i].tick_params(axis="x", labelsize=8, rotation=45)
        axes[i].tick_params(axis="y", labelsize=8)

    # Hide any unused subplots
    for j in range(n_features, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_shap_heatmap(shap_explanation, max_display: int = 10, save_path=None):
    """Plot a SHAP heatmap."""
    plt.figure(figsize=figsize)
    shap.plots.heatmap(shap_explanation, max_display=max_display, show=False)
    plt.gcf().set_size_inches(figsize)
    plt.xticks(fontsize=8)
    plt.yticks(fontsize=8)
    plt.gca().xaxis.label.set_fontsize(8)
    plt.title("SHAP Heatmap", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_shap_decision(
    shap_values,
    X_explain,
    explainer,
    feature_names,
    top_n=5,
    n_samples=9,
    n_rows=3,
    n_cols=3,
    save_path=None,
):
    """Plot SHAP decision plot for the top anomalies."""
    # Select top-n features
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    top_idx = np.argsort(mean_abs_shap)[-top_n:][::-1]
    feature_names_top = [feature_names[i] for i in top_idx]

    # Select top-n_samples anomalies
    sample_idx = list(range(min(n_samples, X_explain.shape[0])))

    _fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten()

    for i, idx in enumerate(sample_idx):
        plt.sca(axes[i])
        shap.decision_plot(
            explainer.expected_value,
            shap_values[idx, top_idx],
            X_explain[idx, top_idx],
            feature_names=feature_names_top,
            show=False,
            highlight=0,
        )
        plt.gcf().set_size_inches(figsize_vertical)
        axes[i].set_title(f"Anomaly {idx}", fontsize=9)
        axes[i].tick_params(axis="x", labelsize=9)
        axes[i].tick_params(axis="y", labelsize=9)
        axes[i].xaxis.label.set_fontsize(9)
        axes[i].yaxis.label.set_fontsize(9)

    # Hide unused axes
    for j in range(len(sample_idx), len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_shap_violin(shap_explanation, save_path=None):
    """Plot a SHAP violin plot."""
    plt.figure(figsize=figsize)
    shap.plots.violin(shap_explanation, show=False)  # plot_type="layered_violin"
    plt.gcf().set_size_inches(figsize)
    plt.xticks(fontsize=8)
    plt.yticks(fontsize=8)
    plt.gca().xaxis.label.set_fontsize(8)
    plt.title("SHAP Feature Importance (Violin)", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_shap_waterfall(shap_explanation, sample_idx=0, max_display: int = 10, save_path=None):
    """Plot a SHAP waterfall plot."""
    plt.figure(figsize=figsize)
    shap.plots.waterfall(shap_explanation[sample_idx], max_display=max_display, show=False)
    plt.gcf().set_size_inches(figsize)
    plt.xticks(fontsize=8)
    plt.yticks(fontsize=8)
    plt.gca().xaxis.label.set_fontsize(8)
    plt.gca().yaxis.label.set_fontsize(8)
    plt.title(f"SHAP Waterfall for Sample {sample_idx}", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_shap_beeswarm(shap_explanation, max_display: int = 10, save_path=None):
    """Plot a SHAP beeswarm (summary) plot."""
    plt.figure(figsize=figsize)
    shap.plots.beeswarm(shap_explanation, max_display=max_display, show=False)
    plt.gcf().set_size_inches(figsize)
    plt.xticks(fontsize=8)
    plt.yticks(fontsize=8)
    plt.gca().xaxis.label.set_fontsize(8)
    plt.gca().yaxis.label.set_fontsize(8)
    plt.title("SHAP Beeswarm Plot", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_shap_force(shap_explanation, sample_idx=0, rotation=30, save_path=None, matplotlib=True):
    """Plot a SHAP force plot for a single sample."""
    single_shap_expl = shap_explanation[sample_idx]

    if matplotlib:
        # Static Matplotlib force plot
        shap.force_plot(
            base_value=single_shap_expl.base_values,
            shap_values=single_shap_expl.values,
            feature_names=single_shap_expl.feature_names,
            text_rotation=rotation,
            matplotlib=True,
            show=False,
        )
        plt.gcf().set_size_inches(figsize)
        plt.title(f"SHAP force plot for Sample {sample_idx}", fontsize=12)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        # Interactive HTML force plot
        force_html = shap.force_plot(
            base_value=single_shap_expl.base_values,
            shap_values=single_shap_expl.values,
            feature_names=single_shap_expl.feature_names,
            text_rotation=rotation,
            matplotlib=False,
        )
        shap.save_html(save_path, force_html)
