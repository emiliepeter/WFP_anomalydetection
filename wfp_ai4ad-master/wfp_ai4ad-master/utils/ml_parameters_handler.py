"""Utilities for saving, loading, and cleaning machine learning model parameters.

Includes:
- Saving/loading NumPy arrays, PyTorch tensors, and models
- Saving preprocessing objects (scaler, encoder, column lists)
- Data cleaning by removing outliers based on reconstruction errors
"""

import os

import joblib
import numpy as np
import pandas as pd
import torch


def save_numpy_array(array: np.ndarray, filename: str, output_dir: str):
    """Save a NumPy array in the given output directory."""
    np.save(os.path.join(output_dir, filename), array)


def save_pytorch_model(model, filename: str, output_dir: str):
    """Save a PyTorch model state dictionary."""
    torch.save(model.state_dict(), os.path.join(output_dir, filename))


def save_pytorch_tensor(tensor, filename: str, output_dir: str):
    """Save a PyTorch Tensor."""
    torch.save(tensor, os.path.join(output_dir, filename))


def save_joblib(obj, filename: str, output_dir: str):
    """Save an object with joblib (e.g. scaler, encoder, column names)."""
    joblib.dump(obj, os.path.join(output_dir, filename))


def save_ml_model_parameters(
    output_dir: str,
    model,
    train_losses,
    latent_vectors,
    z_2d,
    errors,
    anomalies,
    scaler,
    ohe,
    numeric_cols,
    categorical_cols,
    train_tensor,
    reconstructed,
):
    """Main pipeline: Save model, embeddings, errors, and preprocessing objects."""
    save_joblib(ohe, "ohe.pkl", output_dir)
    save_joblib(scaler, "scaler.pkl", output_dir)
    save_joblib(numeric_cols, "numeric_cols.pkl", output_dir)
    save_joblib(categorical_cols, "categorical_cols.pkl", output_dir)

    save_pytorch_model(model, "autoencoder.pt", output_dir)

    save_pytorch_tensor(train_tensor, "train_tensor.pt", output_dir)
    save_pytorch_tensor(reconstructed, "reconstructed.pt", output_dir)

    save_numpy_array(anomalies, "anomalies.npy", output_dir)
    save_numpy_array(errors, "reconstruction_errors.npy", output_dir)

    save_numpy_array(z_2d, "z_2d.npy", output_dir)
    save_numpy_array(train_losses, "train_losses.npy", output_dir)
    save_numpy_array(latent_vectors, "latent_vectors.npy", output_dir)


def load_ml_model_parameters(input_dir: str):
    """Load precomputed machine learning model parameters."""
    z_2d = np.load(os.path.join(input_dir, "z_2d.npy"))
    anomalies = np.load(os.path.join(input_dir, "anomalies.npy"))
    train_losses = np.load(os.path.join(input_dir, "train_losses.npy"))
    errors = np.load(os.path.join(input_dir, "reconstruction_errors.npy"))
    latent_vectors = np.load(os.path.join(input_dir, "latent_vectors.npy"))

    ohe = joblib.load(os.path.join(input_dir, "ohe.pkl"))
    scaler = joblib.load(os.path.join(input_dir, "scaler.pkl"))
    numeric_cols = joblib.load(os.path.join(input_dir, "numeric_cols.pkl"))
    categorical_cols = joblib.load(os.path.join(input_dir, "categorical_cols.pkl"))

    model_torch = torch.load(os.path.join(input_dir, "autoencoder.pt"))
    train_tensor = torch.load(os.path.join(input_dir, "train_tensor.pt"))
    reconstructed = torch.load(os.path.join(input_dir, "reconstructed.pt"))

    return (
        latent_vectors,
        z_2d,
        train_losses,
        errors,
        anomalies,
        scaler,
        ohe,
        numeric_cols,
        categorical_cols,
        train_tensor,
        reconstructed,
        model_torch,
    )


def data_cleaning_remove_outliers(
    dataset_path: str,
    errors: np.ndarray,
    anomalies: np.ndarray,
    train_tensor: torch.Tensor,
    latent_vectors: np.ndarray,
    z_2d: np.ndarray,
    reconstructed: torch.Tensor,
    error_threshold: float = 50.0,
):
    """Data cleaning to remove outliers based on reconstruction error."""
    # Sort anomalies by error (descending)
    anomalies_sorted = anomalies[np.argsort(errors[anomalies])[::-1]]
    print("Top anomalies (sorted by reconstruction error):")
    for idx in anomalies_sorted[:10]:  # top 10
        print(f"\tSample {idx} - Error: {errors[idx]:.4f}")

    # Determine anomalies to remove and get indexes
    anomalies_to_remove = anomalies_sorted[errors[anomalies_sorted] > error_threshold]
    clean_indexes = np.setdiff1d(np.arange(len(errors)), anomalies_to_remove)

    # Remove outliers
    z_2d = z_2d[clean_indexes]
    errors = errors[clean_indexes]
    train_tensor = train_tensor[clean_indexes]
    latent_vectors = latent_vectors[clean_indexes]
    reconstructed = reconstructed[clean_indexes]

    df = pd.read_parquet(dataset_path)
    df = df.iloc[clean_indexes].reset_index(drop=True)
    print(
        f"\nRemoved {len(anomalies_to_remove)} outliers (threshold = {error_threshold}). Indexes: {anomalies_to_remove}"
    )

    return df, errors, train_tensor, latent_vectors, z_2d, reconstructed
