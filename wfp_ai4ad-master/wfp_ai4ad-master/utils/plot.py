"""
Plotting utilities for anomaly detection and latent space visualization.

Includes:
- Latent space scatter plots
- Training loss curves
- Reconstruction error visualizations
- Feature correlation and heatmaps
- PCA comparisons and treemaps
"""

import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns

sys.path.append(os.path.dirname(os.path.dirname(__file__)))  # pylint: disable=C0413

from sklearn.decomposition import PCA

from utils.utils import load_config

config = load_config()
figsize = config["figures"]["figsize"]
figsize_max = config["figures"]["figsize_max"]


def plot_latent_space_with_anomalies(
    z_2d: np.ndarray,
    anomalies: np.ndarray = None,
    save_path: str = "latent_space_anomalies.png",
):
    """Scatter plot of 2D latent space, optionally highlighting anomalies."""
    plt.figure(figsize=figsize)

    if anomalies is not None:
        mask = np.ones(z_2d.shape[0], bool)
        mask[anomalies] = False
        plt.scatter(z_2d[mask, 0], z_2d[mask, 1], alpha=0.6, label="Normal")
        plt.scatter(
            z_2d[anomalies, 0],
            z_2d[anomalies, 1],
            alpha=0.8,
            color="red",
            label="Anomaly",
        )
        plt.legend()
    else:
        plt.scatter(z_2d[:, 0], z_2d[:, 1], alpha=0.6)

    plt.xlabel("Latent dim 1")
    plt.ylabel("Latent dim 2")
    plt.title("Latent Space with Anomalies (t-SNE)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_latent_space(latent_vectors: np.ndarray, save_path: str = "latent_space.png"):
    """Scatter plot of latent vectors (2D or first two dimensions)."""
    plt.figure(figsize=figsize)

    if latent_vectors.shape[1] > 2:
        plt.scatter(latent_vectors[:, 0], latent_vectors[:, 1], alpha=0.6)
        plt.xlabel("Latent dim 1")
        plt.ylabel("Latent dim 2")
    else:
        plt.scatter(latent_vectors[:, 0], latent_vectors[:, 1], alpha=0.6)
        plt.xlabel("Dimension 1")
        plt.ylabel("Dimension 2")

    plt.title("Latent Space")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_train_loss(train_losses: np.ndarray, save_path: str = "training_loss.png"):
    """Plot training loss curve over epochs."""
    plt.figure(figsize=figsize)
    plt.plot(train_losses, marker="o", linestyle="-")
    plt.xlabel("Epoch")
    plt.ylabel("MAE Smooth L1 Loss")
    plt.title("Training Loss Curve")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_reconstruction_errors(
    errors: np.ndarray,
    threshold: float,
    save_path: str = "reconstruction_errors.png",
):
    """Plot reconstruction errors and optional threshold line."""
    x = np.arange(len(errors))
    is_anomaly = errors > threshold

    plt.figure(figsize=figsize)
    plt.scatter(
        x[~is_anomaly],
        errors[~is_anomaly],
        c="steelblue",
        marker="o",
        alpha=0.6,
        label="Normal",
    )
    plt.scatter(
        x[is_anomaly],
        errors[is_anomaly],
        c="tomato",
        marker="o",
        alpha=0.6,
        label="Anomalous",
    )
    plt.axhline(threshold, color="red", linestyle="--", label=f"Threshold ({threshold:.4f})")
    plt.xlabel("Sample index")
    plt.ylabel("Reconstruction Error (MAE Smooth L1)")
    plt.title("Reconstruction Error: Normal vs Anomalous")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_error_histogram(
    errors: np.ndarray,
    threshold: float,
    bins: int = 50,
    save_path: str = "error_histogram.png",
):
    """Histogram of reconstruction errors, optionally marking threshold."""
    plt.figure(figsize=figsize)
    plt.hist(errors, bins=bins, alpha=0.7, edgecolor="black")
    plt.axvline(threshold, color="red", linestyle="--", label=f"Threshold ({threshold:.4f})")
    plt.legend()
    plt.xlabel("Reconstruction Error")
    plt.ylabel("Count")
    plt.title("Reconstruction Error Distribution")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_cumulative_errors(errors: np.ndarray, save_path: str = "cumulative_errors"):
    """Plot cumulative sum of reconstruction errors to identify large-error samples."""
    sorted_errors = np.sort(errors)
    cum_errors = np.cumsum(sorted_errors)

    plt.figure(figsize=figsize)
    plt.plot(cum_errors)
    plt.xlabel("Sample index (sorted by error)")
    plt.ylabel("Cumulative Error")
    plt.title("Cumulative Reconstruction Error")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_latent_pairwise(
    latent_vectors: np.ndarray,
    dims=[(0, 1), (1, 2)],
    save_path: str = "latent_pairwise.png",
):
    """Scatter plot of two selected latent dimensions."""
    _fig, axes = plt.subplots(1, 2, figsize=figsize)

    for ax, dims in zip(axes, dims):
        ax.scatter(latent_vectors[:, dims[0]], latent_vectors[:, dims[1]], alpha=0.6)
        ax.set_xlabel(f"Latent dim {dims[0] + 1}")
        ax.set_ylabel(f"Latent dim {dims[1] + 1}")
        ax.set_title(f"Latent dims {dims[0] + 1} vs {dims[1] + 1}")
        ax.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_reconstruction_vs_original(
    train_tensor,
    reconstructed,
    sample_indices=None,
    save_path="reconstruction_samples.png",
):
    """Plot original vs reconstructed values for selected samples."""
    train_tensor = train_tensor.cpu().numpy() if hasattr(train_tensor, "cpu") else train_tensor
    reconstructed = reconstructed.cpu().numpy() if hasattr(reconstructed, "cpu") else reconstructed
    n_samples = len(sample_indices)

    # Grid layout
    n_cols = 2
    n_rows = int(np.ceil(n_samples / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten()

    for i, idx in enumerate(sample_indices):
        axes[i].plot(train_tensor[idx], label="Original", marker="o")
        axes[i].plot(reconstructed[idx], label="Reconstructed", marker="x")
        axes[i].set_xlabel("Feature index")
        axes[i].set_ylabel("Value")
        axes[i].set_title(f"Sample {idx} Reconstruction")
        axes[i].legend()
        axes[i].grid(True)

    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_top_anomalies(
    errors, df: pd.DataFrame, top_n=20, save_path="top_anomalies.png", csv_path=None
):
    """Plot top N highest reconstruction errors."""
    top_indices = np.argsort(errors)[-top_n:]
    top_errors = errors[top_indices]

    df_anomalies = df.iloc[top_indices].copy()
    df_anomalies.insert(0, "Sample_Index", top_indices)
    df_anomalies.insert(1, "Reconstruction_Error", top_errors)
    df_anomalies = df_anomalies.sort_values(by="Reconstruction_Error", ascending=False)
    df_anomalies.to_csv(csv_path, index=False)

    plt.figure(figsize=figsize)
    plt.bar(range(top_n), top_errors, color="red", alpha=0.7)
    plt.xticks(range(top_n), top_indices, rotation=45)
    plt.xlabel("Sample Index")
    plt.ylabel("Reconstruction Error")
    plt.title(f"Top {top_n} Anomalies")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_error_heatmap(train_tensor, reconstructed, save_path="error_heatmap.png"):
    """Heatmap of reconstruction error per sample and feature."""
    train_tensor = train_tensor.cpu().numpy() if hasattr(train_tensor, "cpu") else train_tensor
    reconstructed = reconstructed.cpu().numpy() if hasattr(reconstructed, "cpu") else reconstructed
    errors = np.abs(train_tensor - reconstructed)

    plt.figure(figsize=figsize)
    plt.imshow(errors, aspect="auto", cmap="viridis")
    plt.colorbar(label="Absolute Reconstruction Error")
    plt.xlabel("Feature Index")
    plt.ylabel("Sample Index")
    plt.title("Reconstruction Error Heatmap")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_error_correlation(
    features: np.ndarray,
    errors: np.ndarray,
    feature_names: list,
    plot_type: str = "scatter",
    save_path: str = "feature_error_scatter.png",
):
    """Visualize the correlation between reconstruction errors and original feature values."""
    if plot_type == "scatter":
        n_features = features.shape[1]

        # Grid layout
        n_cols = 4
        n_rows = int(np.ceil(n_features / n_cols))

        _fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = axes.flatten()

        for i in range(n_features):
            axes[i].scatter(features[:, i], errors, alpha=0.6, s=10)
            axes[i].set_ylabel("Reconst. Error")
            label = feature_names[i] if feature_names is not None else f"F{i}"
            axes[i].set_xlabel(label)
            axes[i].set_title(f"{label} vs Error")
            axes[i].grid(True)

        # Hide any unused subplots
        for j in range(i + 1, len(axes)):
            axes[j].axis("off")

    elif plot_type == "heatmap":
        # Compute Pearson correlation of each feature with errors
        corr = np.corrcoef(features.T, errors)[-1, :-1]  # last row = correlation with errors
        plt.figure(figsize=figsize)
        plt.imshow(corr[np.newaxis, :], aspect="auto", cmap="viridis", vmin=-1, vmax=1)
        plt.colorbar(label="Correlation with Reconstruction Error")
        plt.yticks([])
        xticks = (
            feature_names
            if feature_names is not None
            else [f"F{i}" for i in range(features.shape[1])]
        )
        plt.xticks(range(features.shape[1]), xticks, rotation=90)
        plt.title("Feature Correlation with Reconstruction Error")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_feature_errors(
    df_train_tensor: pd.DataFrame,
    df_reconstructed: pd.DataFrame,
    errors: np.ndarray,
    top_n=25,
    top_samples=1000,
    save_path="feature_errors.png",
):
    """Plot mean absolute reconstruction error per feature."""
    # Compute absolute error per feature
    feature_errors = (df_train_tensor - df_reconstructed).abs()
    feature_errors["errors"] = errors

    # Get top N anomalous samples
    top_samples_df = feature_errors.nlargest(top_samples, "errors").drop(columns="errors")

    # Compute mean error per feature
    mean_top_features = top_samples_df.mean().sort_values(ascending=False)
    top_features = mean_top_features.head(top_n)

    plt.figure(figsize=figsize)
    plt.bar(range(len(top_features)), top_features.values)
    plt.xticks(range(len(top_features)), top_features.index, rotation=90)
    plt.ylabel("Mean Absolute Reconstruction Error")
    plt.title(
        f"Top {top_n} Feature-wise Reconstruction Error (Top {top_samples} anomalous samples)"
    )
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_error_distribution(
    errors: np.ndarray, anomalies: np.ndarray, save_path="error_distribution.png"
):
    """Compare reconstruction errors for normal vs anomalous samples."""
    normal_errors = errors[~np.isin(np.arange(len(errors)), anomalies)]
    anomaly_errors = errors[anomalies]

    plt.figure(figsize=figsize)
    plt.hist(normal_errors, bins=50, alpha=0.7, label="Normal")
    plt.hist(anomaly_errors, bins=50, alpha=0.7, color="red", label="Anomalies")
    plt.xlabel("Reconstruction Error")
    plt.ylabel("Count")
    plt.title("Error Distribution: Normal vs Anomalies")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_cumulative_anomalies(
    errors: np.ndarray, anomalies: np.ndarray, save_path="cumulative_anomalies.png"
):
    """Plot cumulative reconstruction errors and highlight anomalies."""
    sorted_idx = np.argsort(errors)
    sorted_errors = errors[sorted_idx]
    cumulative_errors = np.cumsum(sorted_errors)

    plt.figure(figsize=figsize)
    plt.plot(cumulative_errors, label="Cumulative Error")
    plt.scatter(
        np.where(np.isin(sorted_idx, anomalies))[0],
        cumulative_errors[np.isin(sorted_idx, anomalies)],
        color="red",
        label="Anomalies",
        alpha=0.8,
    )
    plt.xlabel("Sorted Sample Index")
    plt.ylabel("Cumulative Reconstruction Error")
    plt.title("Cumulative Error with Anomalies Highlighted")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_error_vs_feature_scatter(
    features: np.ndarray,
    errors: np.ndarray,
    feature_names: list,
    save_path: str = "error_vs_feature_scatter.png",
):
    """Scatter plots of reconstruction error vs each feature."""
    n_features = features.shape[1]

    # Grid layout
    n_cols = 4
    n_rows = int(np.ceil(n_features / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten()

    for i in range(n_features):
        axes[i].scatter(features[:, i], errors, alpha=0.6, s=10)
        xlabel = feature_names[i] if feature_names is not None else f"Feature {i}"
        axes[i].set_xlabel(xlabel)
        axes[i].set_ylabel("Reconst. Error")
        axes[i].set_title(f"{xlabel} vs Error")
        axes[i].grid(True)

    # Hide any unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_feature_correlation_heatmap(
    features: np.ndarray,
    feature_names: list,
    save_path: str = "feature_correlation_heatmap.png",
):
    """Heatmap showing correlation matrix among features."""
    corr_matrix = np.corrcoef(features.T)

    plt.figure(figsize=figsize)
    plt.imshow(corr_matrix, cmap="viridis", vmin=-1, vmax=1)
    plt.colorbar(label="Correlation")
    plt.title("Feature Correlation Heatmap")
    plt.xticks(range(features.shape[1]), feature_names, rotation=90)
    plt.yticks(range(features.shape[1]), feature_names)

    for i in range(corr_matrix.shape[0]):
        for j in range(corr_matrix.shape[1]):
            plt.text(
                j,
                i,
                f"{corr_matrix[i, j]:.2f}",
                ha="center",
                va="center",
                color="white" if abs(corr_matrix[i, j]) > 0.5 else "black",
                fontsize=8,
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_latent_distribution(latent_vectors: np.ndarray, save_path: str = "latent_distribution"):
    """Histogram of each latent dimension."""
    latent_dim = latent_vectors.shape[1]

    # Grid layout
    n_cols = 4
    n_rows = int(np.ceil(latent_dim / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten()

    for i in range(latent_dim):
        axes[i].hist(latent_vectors[:, i], bins=50, alpha=0.7, color="orange", edgecolor="black")
        axes[i].set_xlabel(f"Latent {i}")
        axes[i].set_ylabel("Count")
        axes[i].set_title(f"Dim {i}")
        axes[i].grid(True)

    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_latent_density(latent_vectors: np.ndarray, save_path: str = "latent_density.png"):
    """2D density plot of latent vectors using hexbin."""
    plt.figure(figsize=figsize)
    plt.hexbin(latent_vectors[:, 0], latent_vectors[:, 1], gridsize=50, cmap="Blues", mincnt=1)
    plt.xlabel("Latent dim 1")
    plt.ylabel("Latent dim 2")
    plt.title("Latent Space Density")
    plt.colorbar(label="Counts")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_latent_kde(latent_vectors: np.ndarray, save_path: str = "latent_kde.png"):
    """2D kernel density estimate of latent vectors for smooth cluster visualization."""
    plt.figure(figsize=figsize)
    sns.kdeplot(
        x=latent_vectors[:, 0],
        y=latent_vectors[:, 1],
        fill=True,
        cmap="viridis",
        thresh=0.05,
    )
    plt.xlabel("Latent dim 1")
    plt.ylabel("Latent dim 2")
    plt.title("Latent Space KDE")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_anomaly_score_heatmap(
    train_tensor: np.ndarray,
    reconstructed: np.ndarray,
    anomalies: np.ndarray,
    feature_names: list,
    save_path: str = "anomaly_score_heatmap.png",
):
    """Heatmap of reconstruction errors for anomalous samples to identify contributing features."""
    train_tensor = train_tensor.cpu().numpy() if hasattr(train_tensor, "cpu") else train_tensor
    reconstructed = reconstructed.cpu().numpy() if hasattr(reconstructed, "cpu") else reconstructed
    anomaly_errors = np.abs(train_tensor[anomalies] - reconstructed[anomalies])

    plt.figure(figsize=figsize)
    plt.imshow(anomaly_errors, aspect="auto", cmap="viridis")
    plt.colorbar(label="Absolute Reconstruction Error")
    plt.xticks(ticks=np.arange(len(feature_names)), labels=feature_names, rotation=90)
    plt.xlabel("Features")
    plt.ylabel("Anomalous Sample Index")
    plt.title("Anomaly Score Heatmap")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_pca_comparison(
    features: np.ndarray,
    latent_vectors: np.ndarray,
    save_path: str = "pca_comparison.png",
):
    """
    Compare PCA of original features vs latent vectors.

    This function plots the first two principal components (PCA) of the original feature space and
    the latent representation, allowing you to visually assess the quality of the latent encoding.
    """
    if features.shape[0] != latent_vectors.shape[0]:
        raise ValueError(
            f"Feature rows ({features.shape[0]}) and latent rows ({latent_vectors.shape[0]}) must match"
        )

    valid_mask = (
        ~np.isnan(features).any(axis=1)
        & ~np.isinf(features).any(axis=1)
        & ~np.isnan(latent_vectors).any(axis=1)
        & ~np.isinf(latent_vectors).any(axis=1)
    )

    features_clean = features[valid_mask]
    latent_clean = latent_vectors[valid_mask]

    if features_clean.shape[0] < 2:
        print(" Not enough valid rows for PCA after cleaning. Skipping plot.")
        return

    pca_feat = PCA(n_components=2).fit_transform(features_clean)
    pca_latent = PCA(n_components=2).fit_transform(latent_clean)

    plt.figure(figsize=figsize)

    plt.subplot(1, 2, 1)
    plt.scatter(pca_feat[:, 0], pca_feat[:, 1], alpha=0.6)
    plt.title("PCA of Original Features")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.scatter(pca_latent[:, 0], pca_latent[:, 1], alpha=0.6, color="orange")
    plt.title("PCA of Latent Vectors")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_latent_pairwise_grid(
    latent_vectors: np.ndarray, save_path: str = "latent_pairwise_grid.png"
):
    """
    Plot a pairwise scatter matrix of latent dimensions.

    This visualization helps examine correlations or clustering across latent variables by plotting
    a scatter matrix (pairplot) of all latent dimensions.
    """
    plt.figure(figsize=figsize_max)

    df_latent = pd.DataFrame(
        latent_vectors, columns=[f"L{i}" for i in range(latent_vectors.shape[1])]
    )
    sns.pairplot(df_latent, diag_kind="kde", plot_kws={"alpha": 0.6})

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_treemap_html_summary(
    summary_features: pd.DataFrame,
    save_path: str = "treemap_categorization.html",
    value_col="count",
    color_col="mean_error",
):
    """Plot a HTML treemap of categories and features."""
    fig = px.treemap(
        summary_features,
        path=["category", "top_features"],  # two levels: category > feature
        values=value_col,  # box size = number of occurrences
        color=color_col,  # color = mean error
        color_continuous_scale="RdYlBu_r",
        title="Anomaly Categories and Top Features",
    )

    fig.update_traces(
        textinfo="label+value+percent entry",
        hovertemplate=(
            "<b>%{label}</b><br>" "Count: %{value}<br>" "Mean Error: %{color:.2f}<extra></extra>"
        ),
    )

    fig.update_layout(title_x=0.5, margin=dict(t=60, l=0, r=0, b=0), height=700)
    fig.write_html(save_path)


def plot_categories_summary_pie(summary_features, save_path: str = "category_summary.png"):
    """
    Plot a pie chart summarizing feature categories.

    The chart shows the distribution of feature categories based on total count and average
    reconstruction error.
    """
    # Aggregate by category: sum counts and average the reconstruction error
    category_summary = (
        summary_features.groupby("category")
        .agg(total_count=("count", "sum"), avg_error=("mean_error", "mean"))
        .reset_index()
        .sort_values("total_count", ascending=False)
    )

    # Normalize average error values for color mapping
    sizes = category_summary["total_count"]
    norm = plt.Normalize(
        vmin=category_summary["avg_error"].min(),
        vmax=category_summary["avg_error"].max(),
    )
    cmap = plt.get_cmap("Blues")
    colors = cmap(norm(category_summary["avg_error"].values))

    fig, ax = plt.subplots(figsize=figsize)
    _wedges, _texts, _autotexts = ax.pie(
        category_summary["total_count"],
        labels=category_summary["category"],
        autopct=lambda p: f"{p:.1f}%\n{int(p * sum(sizes) / 100)} feats",
        startangle=140,
        colors=colors,
        textprops={"fontsize": 12, "color": "black"},
        wedgeprops={"edgecolor": "white", "linewidth": 4},
        labeldistance=1.02,
    )
    ax.set_title(
        "Feature Category Distribution: Count & Average Reconstruction Error",
        fontsize=14,
    )

    # Add colorbar
    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    cbar = fig.colorbar(sm, ax=ax, orientation="vertical", fraction=0.02, pad=0.1, shrink=0.8)
    cbar.set_label("Average Reconstruction Error")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_feature_errors_by_index(
    df_data: pd.DataFrame,
    index: int,
    n_top: int = 5,
    save_path: str = "top_features_index.png",
):
    """Plot a bar chart of the top-N features for a specific sample."""
    plt.figure(figsize=figsize)
    plt.barh(df_data["feature"], df_data["error_value"])
    plt.xlabel("Absolute Reconstruction Error")
    plt.ylabel("Feature")
    plt.title(
        f"Top {n_top} Features - Record {index}\nTotal Error = {df_data['total_error'].iloc[0]:.4f}"
    )
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_weight_anomaly_matplotlib(
    df_anomalies: pd.DataFrame,
    target_feature: str,
    anomaly_index: int | list[int],
    save_path: str = "target_feature_highlighted_anomalies.png",
):
    """Plot a target feature highlighting the anomalies."""
    # Ensure anomaly_index is a list
    if not isinstance(anomaly_index, (list, set, tuple)):
        anomaly_index = [anomaly_index]

    # Keep only valid indices present in df
    valid_indices = [idx for idx in anomaly_index if idx in df_anomalies.index]

    plt.figure(figsize=figsize)
    plt.plot(
        df_anomalies.index,
        df_anomalies[target_feature],
        marker="o",
        color="gray",
        label="Normal records",
        alpha=0.5,
    )

    # Highlight anomalies
    if valid_indices:
        plt.scatter(
            df_anomalies.loc[valid_indices].index,
            df_anomalies.loc[valid_indices, target_feature],
            color="red",
            s=80,
            linewidth=1.2,
            alpha=0.8,
            edgecolor="black",
            zorder=5,
            label="Anomalies",
        )

    for idx in valid_indices:
        plt.text(
            idx,
            df_anomalies.loc[idx, target_feature] + 0.3,
            str(idx),
            fontsize=9,
            ha="center",
        )

    plt.title(f"{target_feature} Feature with Highlighted Anomalies", fontsize=14)
    plt.xlabel("Record Index")
    plt.ylabel(target_feature)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_members_vs_beneficiaries(
    df_anomalies: pd.DataFrame,
    dict_discrepancies: dict,
    save_path: str = "members_vs_beneficiaries.png",
):
    """
    Scatter plot to compare total household members vs.

    total beneficiaries with highlighted anomalies.
    """
    plt.figure(figsize=figsize)
    max_val = max(df_anomalies["TOTAL_MEMBERS"].max(), df_anomalies["TOTAL_BENEFICIARIES"].max())

    # Normal points
    plt.scatter(
        [p["x"] for p in dict_discrepancies["normal"]],
        [p["y"] for p in dict_discrepancies["normal"]],
        c="tab:blue",
        label="Normal",
        alpha=0.7,
        s=50,
    )

    # Major discrepancy
    plt.scatter(
        [p["x"] for p in dict_discrepancies["major_discrepancy"]],
        [p["y"] for p in dict_discrepancies["major_discrepancy"]],
        c="tab:orange",
        label="Major Discrepancy (e.g., Large HH, Few Beneficiaries)",
        alpha=0.7,
        s=80,
        edgecolor="black",
    )

    # Critical outliers
    plt.scatter(
        [p["x"] for p in dict_discrepancies["critical_outliers"]],
        [p["y"] for p in dict_discrepancies["critical_outliers"]],
        c="tab:red",
        label="Critical Anomaly (Beneficiaries > Members)",
        alpha=0.7,
        s=80,
        marker="X",
    )

    # Add a y=x reference line. Points on this line represent households where Members = Beneficiaries.
    plt.plot(
        [0, max_val],
        [0, max_val],
        "k--",
        alpha=0.7,
        label="Reference Line (Members = Beneficiaries)",
    )

    # Annotate the most extreme outlier for context
    if dict_discrepancies["critical_outliers"]:
        outlier_to_annotate = max(dict_discrepancies["critical_outliers"], key=lambda p: p["y"])
        plt.annotate(
            f"ID: {outlier_to_annotate['id']}\n({outlier_to_annotate['x']} Members, {outlier_to_annotate['y']} Beneficiaries)",
            xy=(outlier_to_annotate["x"], outlier_to_annotate["y"]),
            xytext=(
                outlier_to_annotate["x"] - max_val * 0.2,
                outlier_to_annotate["y"] + max_val * 0.1,
            ),
            arrowprops=dict(arrowstyle="->", color="black", lw=2, alpha=0.7),
            bbox=dict(boxstyle="round, pad=0.4", fc="white", ec="red", lw=1, alpha=0.9),
        )

    plt.title("Total Members vs. Total Beneficiaries", fontsize=14)
    plt.xlabel("Total Household Members")
    plt.ylabel("Total Beneficiaries")
    plt.legend()
    plt.grid(True)
    # plt.xlim(left=-50, right=1700)
    # plt.ylim(bottom=-50, top=max_val + 100)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_vulnerabilities_beneficiaries(
    df_anomalies: pd.DataFrame, save_path: str = "vulnerabilities_beneficiaries.png"
):
    """Plot top 15 households where vulnerabilities exceed beneficiaries."""
    # Define vulnerability-related columns
    vuln_cols = [
        "PERSON_PREGNANT_COUNT",
        "PERSON_MALNOURISHED_MODERATE_COUNT",
        "PERSON_MALNOURISHED_SEVERE_COUNT",
        "PERSON_PHYSICAL_SEVERE_COUNT",
        "PERSON_MENTAL_SEVERE_COUNT",
        "PERSON_MALNOURISHED_OEDEMA1_COUNT",
        "PERSON_MALNOURISHED_OEDEMA2_COUNT",
    ]

    # --- Aggregate at household level ---
    hh_vuln = df_anomalies.groupby("HOUSEHOLD_ID", as_index=False).agg(
        {**{col: "sum" for col in vuln_cols}, "TOTAL_BENEFICIARIES": "sum"}
    )

    # --- Compute total vulnerabilities and aid gap ---
    hh_vuln["TOTAL_VULNERABILITIES"] = hh_vuln[vuln_cols].sum(axis=1)
    hh_vuln["Aid_Gap"] = hh_vuln["TOTAL_VULNERABILITIES"] - hh_vuln["TOTAL_BENEFICIARIES"]

    # --- Keep only households with more vulnerabilities than beneficiaries ---
    gap_df = hh_vuln.query("Aid_Gap > 0").sort_values("Aid_Gap", ascending=False).head(15)

    # --- Plot ---
    plt.figure(figsize=figsize)
    plt.scatter(
        x=gap_df["HOUSEHOLD_ID"],
        y=gap_df["TOTAL_VULNERABILITIES"],
        s=gap_df["Aid_Gap"] * 50,
        color="tab:blue",
        alpha=0.7,
        edgecolor="k",
    )
    plt.scatter(
        x=gap_df["HOUSEHOLD_ID"],
        y=gap_df["TOTAL_BENEFICIARIES"],
        s=gap_df["Aid_Gap"] * 50,
        color="tab:orange",
        alpha=0.7,
        edgecolor="k",
    )
    plt.xticks(rotation=90)
    plt.xlabel("Household ID")
    plt.ylabel("Count")
    plt.title("Top 15 Households: Total Vulnerabilities vs Total Beneficiaries", fontsize=14)
    plt.legend(
        ["Total Vulnerabilities", "Total Beneficiaries"]
    )  # , bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
