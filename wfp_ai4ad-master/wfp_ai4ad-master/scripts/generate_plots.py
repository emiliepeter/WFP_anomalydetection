# ruff: noqa: F401
# pylint: disable=W0611
"""
Generate multiple plots for trained ML models.

Generate plots for latent space, reconstruction errors, feature correlations, and anomaly analysis.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(__file__)))  # pylint: disable=C0413

from ml_model.feature_category_mapper import FeatureCategorizer
from utils.ml_parameters_handler import (
    data_cleaning_remove_outliers,
    load_ml_model_parameters,
)
from utils.plot import (
    plot_anomaly_score_heatmap,
    plot_categories_summary_pie,
    plot_cumulative_anomalies,
    plot_cumulative_errors,
    plot_error_correlation,
    plot_error_distribution,
    plot_error_heatmap,
    plot_error_histogram,
    plot_error_vs_feature_scatter,
    plot_feature_correlation_heatmap,
    plot_feature_errors,
    plot_feature_errors_by_index,
    plot_latent_density,
    plot_latent_distribution,
    plot_latent_kde,
    plot_latent_pairwise,
    plot_latent_pairwise_grid,
    plot_latent_space,
    plot_latent_space_with_anomalies,
    plot_members_vs_beneficiaries,
    plot_pca_comparison,
    plot_reconstruction_errors,
    plot_reconstruction_vs_original,
    plot_top_anomalies,
    plot_train_loss,
    plot_treemap_html_summary,
    plot_vulnerabilities_beneficiaries,
    plot_weight_anomaly_matplotlib,
)
from utils.utils import create_directory, load_configuration_from_toml_file


def main():
    """Main function: load data, categorize features, and create plots."""
    # Load configuration parameters defined in TOML file and training directory
    (
        dataset_path,
        _epochs,
        _dropout,
        _latent_dim,
        _hidden_dims,
        _logs_dir,
        _log_filename,
        training_dir,
        plots_dir,
        _shap_dir,
        html_dir,
    ) = load_configuration_from_toml_file()
    create_directory([plots_dir, html_dir])
    (
        latent_vectors,
        z_2d,
        train_losses,
        errors,
        anomalies,
        _scaler,
        _ohe,
        numeric_cols,
        _categorical_cols,
        train_tensor,
        reconstructed,
        _model_torch,
    ) = load_ml_model_parameters(training_dir)

    # Data cleaning to remove outliers
    (
        df,
        errors,
        train_tensor,
        latent_vectors,
        z_2d,
        reconstructed,
    ) = data_cleaning_remove_outliers(
        dataset_path,
        errors,
        anomalies,
        train_tensor,
        latent_vectors,
        z_2d,
        reconstructed,
    )

    # Convert PyTorch tensor to DataFrame
    df_train_tensor = pd.DataFrame(train_tensor.cpu().numpy(), columns=numeric_cols)
    df_reconstructed = pd.DataFrame(reconstructed.cpu().numpy(), columns=numeric_cols)

    df_anomalies = df.copy()
    df_anomalies["errors"] = errors
    df_anomalies = df_anomalies.loc[anomalies]

    # Categorize features into predefined groups
    feature_categorizer = FeatureCategorizer()
    df_top_features = feature_categorizer.extract_top_features(
        df_anomalies, df_reconstructed, anomalies
    )
    df_categories = feature_categorizer.categorize_top_features(df_top_features)
    summary_features = feature_categorizer.explode_and_create_summary_statistics(df_categories)

    # Basic plots
    plot_train_loss(train_losses, save_path=os.path.join(plots_dir, "training_loss.png"))
    plot_latent_space_with_anomalies(
        z_2d, anomalies, save_path=os.path.join(plots_dir, "latent_space_anomalies.png")
    )
    plot_reconstruction_errors(
        errors,
        threshold=np.percentile(errors, 99),
        save_path=os.path.join(plots_dir, "reconstruction_errors.png"),
    )
    plot_error_histogram(
        errors,
        threshold=np.percentile(errors, 99),
        save_path=os.path.join(plots_dir, "error_histogram.png"),
    )

    # Latent plots
    ### plot_latent_pairwise(latent_vectors, dims=[(0,1), (1,2)], save_path=os.path.join(plots_dir, "latent_pairwise.png"))
    ### plot_latent_pairwise_grid(latent_vectors, save_path=os.path.join(plots_dir, "latent_pairwise_grid.png"))

    # Reconstruction analysis
    plot_reconstruction_vs_original(
        train_tensor,
        reconstructed,
        sample_indices=range(5),
        save_path=os.path.join(plots_dir, "reconstruction_samples.png"),
    )
    plot_top_anomalies(
        errors,
        df,
        top_n=20,
        save_path=os.path.join(plots_dir, "top_anomalies.png"),
        csv_path=os.path.join(plots_dir, "top_anomalies.csv"),
    )
    plot_error_heatmap(
        train_tensor,
        reconstructed,
        save_path=os.path.join(plots_dir, "error_heatmap.png"),
    )

    # Correlation plots
    plot_error_correlation(
        features=train_tensor.numpy(),
        errors=errors,
        feature_names=numeric_cols,
        plot_type="scatter",
        save_path=os.path.join(plots_dir, "feature_error_scatter.png"),
    )
    plot_error_correlation(
        features=train_tensor.numpy(),
        errors=errors,
        feature_names=numeric_cols,
        plot_type="heatmap",
        save_path=os.path.join(plots_dir, "feature_error_heatmap.png"),
    )

    plot_feature_correlation_heatmap(
        train_tensor.numpy(),
        feature_names=numeric_cols,
        save_path=os.path.join(plots_dir, "feature_correlation_heatmap.png"),
    )
    plot_latent_distribution(
        latent_vectors, save_path=os.path.join(plots_dir, "latent_distribution")
    )

    plot_latent_density(z_2d, save_path=os.path.join(plots_dir, "latent_density.png"))
    plot_latent_kde(z_2d, save_path=os.path.join(plots_dir, "latent_kde.png"))
    plot_anomaly_score_heatmap(
        train_tensor,
        reconstructed,
        anomalies,
        feature_names=numeric_cols,
        save_path=os.path.join(plots_dir, "anomaly_score_heatmap.png"),
    )
    plot_pca_comparison(
        train_tensor.numpy(),
        latent_vectors,
        save_path=os.path.join(plots_dir, "pca_comparison.png"),
    )

    plot_feature_errors(
        df_train_tensor,
        df_reconstructed,
        errors,
        save_path=os.path.join(plots_dir, "feature_errors.png"),
    )
    plot_error_distribution(
        errors, anomalies, save_path=os.path.join(plots_dir, "error_distribution.png")
    )
    plot_cumulative_anomalies(
        errors, anomalies, save_path=os.path.join(plots_dir, "cumulative_anomalies.png")
    )

    # Categories summary plots
    plot_treemap_html_summary(
        summary_features,
        save_path=os.path.join(html_dir, "treemap_categorization.html"),
    )
    plot_categories_summary_pie(
        summary_features,
        save_path=os.path.join(plots_dir, "category_summary.png"),
    )
    plot_vulnerabilities_beneficiaries(
        df_anomalies,
        save_path=os.path.join(plots_dir, "vulnerabilities_beneficiaries.png"),
    )

    dict_member_beneficiary_discrepancies = (
        feature_categorizer.categorize_member_beneficiary_discrepancies(df_anomalies)
    )
    plot_members_vs_beneficiaries(
        df_anomalies,
        dict_member_beneficiary_discrepancies,
        save_path=os.path.join(plots_dir, "members_vs_beneficiaries.png"),
    )

    index = 44371
    df_top_features_index = feature_categorizer.extract_top_features_by_index(
        df_reconstructed, df_anomalies, index=index
    )
    plot_feature_errors_by_index(
        df_top_features_index,
        index,
        save_path=os.path.join(plots_dir, f"top_features_index_{index}.png"),
    )

    target_feature = "TOTAL_INTERVENTION_MODALITY_VV"  # "GENERATIONAL_AGE_MISMATCH_COUNT"
    target_records = feature_categorizer.get_target_feature_index(df_top_features, target_feature)[
        "record_id"
    ]
    plot_weight_anomaly_matplotlib(
        df_anomalies,
        target_feature,
        list(target_records),
        save_path=os.path.join(plots_dir, f"{target_feature}_feature_highlighted_anomalies.png"),
    )

    print(f"\n[INFO] Plots saved in: {plots_dir}\n")


if __name__ == "__main__":
    main()
