"""
Evaluation utilities for autoencoders.

Includes functions to extract latent vectors, compute t-SNE projections, and calculate
reconstruction errors for anomaly detection.
"""

import numpy as np
import torch
from sklearn.manifold import TSNE
from torch.nn import Module


def extract_latent_vectors(model: Module, train_tensor: torch.Tensor, eval_mode: bool = True):
    """Extract latent representations from the autoencoder's encoder."""
    if eval_mode:
        model.eval()

    with torch.no_grad():
        return model.encode(train_tensor).cpu().numpy()


def compute_tsne(latent_vectors: np.ndarray, random_state: int = 42):
    """Reduce latent vectors to 2D using t-SNE."""
    tsne = TSNE(n_components=2, random_state=random_state, init="pca", learning_rate="auto")

    return tsne.fit_transform(latent_vectors)


def compute_reconstruction_error(
    model: Module,
    train_tensor: torch.Tensor,
    percentile: float = 99,
    eval_mode: bool = True,
):
    """Compute reconstruction errors and detect anomalies based on a percentile threshold."""
    if eval_mode:
        model.eval()

    with torch.no_grad():
        mask = ~torch.isnan(train_tensor)

        # Replace NaNs with 0 for forward pass
        x_filled = torch.nan_to_num(train_tensor, nan=0.0)

        # Forward pass
        reconstructed = model(x_filled)

        # Compute masked reconstruction error per sample
        squared_error = (x_filled - reconstructed) ** 2 * mask
        errors = torch.sum(squared_error, dim=1) / mask.sum(dim=1).clamp(
            min=1
        )  # Avoid division by zero
        errors = errors.cpu().numpy()

    threshold = np.percentile(errors[~np.isnan(errors)], percentile)
    anomalies = np.where(errors > threshold)[0]

    return errors, anomalies, threshold, reconstructed
