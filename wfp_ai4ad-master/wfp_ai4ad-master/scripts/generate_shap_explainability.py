# pylint: disable=C0103
"""
Generate SHAP explainability plots for trained ML models.

Loads model parameters, computes SHAP values, and generates various plots to interpret the model's
predictions.
"""

import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(__file__)))  # pylint: disable=C0413

from utils.ml_parameters_handler import load_ml_model_parameters
from utils.shap_plot import (
    plot_shap_beeswarm,
    plot_shap_decision,
    plot_shap_feature_importance_bar,
    plot_shap_force,
    plot_shap_heatmap,
    plot_shap_partial_dependence,
    plot_shap_violin,
    plot_shap_waterfall,
    recreate_ml_model_architecture,
    shap_compute_explainability,
)
from utils.utils import create_directory, load_configuration_from_toml_file


def main():
    """Main function: load data, and plot SHAP values to provide explainability."""
    # Load configuration parameters defined in TOML file and training directory
    (
        _dataset_path,
        _epochs,
        _dropout,
        _latent_dim,
        _hidden_dims,
        _logs_dir,
        _log_filename,
        training_dir,
        _plots_dir,
        shap_dir,
        _html_dir,
    ) = load_configuration_from_toml_file()
    create_directory([shap_dir])
    (
        _latent_vectors,
        _z_2d,
        _train_losses,
        errors,
        anomalies,
        _scaler,
        _ohe,
        numeric_cols,
        _categorical_cols,
        train_tensor,
        _reconstructed,
        model_torch,
    ) = load_ml_model_parameters(training_dir)

    # Sort anomalies by error (descending)
    anomalies_sorted = anomalies[np.argsort(errors[anomalies])[::-1]]
    print("\nTop anomalies (sorted by reconstruction error):")
    for idx in anomalies_sorted[:10]:  # top 10
        print(f"Sample {idx}, Error: {errors[idx]:.4f}")

    feature_names = numeric_cols
    X, model = recreate_ml_model_architecture(train_tensor, model_torch)
    (
        shap_values,
        explainer,
        shap_explanation,
        X_explain,
        top_features,
    ) = shap_compute_explainability(
        X,
        model,
        feature_names,
        anomalies_only=True,
        max_samples=100,
        anomalies_sorted=anomalies_sorted,
    )
    print(top_features)

    # Plots
    # @Carmen: consider the implementation of Cohort bar plot, it could be useful
    plot_shap_violin(shap_explanation, save_path=os.path.join(shap_dir, "shap_violin.png"))
    plot_shap_heatmap(shap_explanation, save_path=os.path.join(shap_dir, "shap_heatmap.png"))
    plot_shap_waterfall(shap_explanation, save_path=os.path.join(shap_dir, "shap_waterfall.png"))
    plot_shap_feature_importance_bar(
        shap_explanation,
        save_path=os.path.join(shap_dir, "shap_feature_importance.png"),
    )
    plot_shap_decision(
        shap_values,
        X_explain,
        explainer,
        feature_names,
        save_path=os.path.join(shap_dir, "shap_decision_2.png"),
    )
    plot_shap_partial_dependence(
        shap_values,
        X_explain,
        feature_names,
        top_features,
        save_path=os.path.join(shap_dir, "shap_partial_dependence.png"),
    )
    plot_shap_beeswarm(shap_explanation, save_path=os.path.join(shap_dir, "shap_beeswarm.png"))

    # Specific samples
    plot_shap_force(
        shap_explanation,
        sample_idx=0,
        save_path=os.path.join(shap_dir, "shap_force_plot_sample0.png"),
        matplotlib=True,
    )
    plot_shap_force(
        shap_explanation,
        sample_idx=1,
        save_path=os.path.join(shap_dir, "shap_force_plot_sample1.png"),
        matplotlib=True,
    )
    plot_shap_force(
        shap_explanation,
        sample_idx=2,
        save_path=os.path.join(shap_dir, "shap_force_plot_sample2.png"),
        matplotlib=True,
    )
    plot_shap_force(
        shap_explanation,
        sample_idx=3,
        save_path=os.path.join(shap_dir, "shap_force_plot_sample3.png"),
        matplotlib=True,
    )  # For HTML version set matplotlib=False

    print("\n[INFO] Plots saved in:", shap_dir)


if __name__ == "__main__":
    main()
