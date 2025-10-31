"""
Main script for training and evaluating the autoencoder ML model.

This module performs the following:
- Loads configuration and dataset
- Preprocesses data
- Initializes and trains the autoencoder
- Extracts latent embeddings and computes t-SNE
- Computes reconstruction errors and identifies anomalies
- Saves model parameters, embeddings, and preprocessing objects
- Logs system resource usage
"""

import os
import time

import psutil
import torch.optim as optim
from torch import nn

# from ml_model.autoencoder import Autoencoder
from ml_model.autoencoder_v2 import DynamicAutoencoder
from ml_model.early_stopping import EarlyStopping
from ml_model.evaluate import (
    compute_reconstruction_error,
    compute_tsne,
    extract_latent_vectors,
)
from ml_model.preprocessing import load_and_preprocess_data
from ml_model.training import train_autoencoder
from utils.ml_parameters_handler import save_ml_model_parameters
from utils.utils import (
    create_directory,
    load_configuration_from_toml_file,
    log,
    setup_log_file,
)


def initialize_model(
    input_dim: int, latent_dim: int = 16, hidden_dims=(256, 128), dropout: float = 0.1
):
    """Initialize autoencoder machine learning model, optimizer and criterion."""
    # model = Autoencoder(input_dim=input_dim, latent_dim=latent_dim, hidden_dims=hidden_dims, dropout=dropout)

    ###
    print("\n---> Configuration 1: Deeper Network, more gradual network ---")
    # Encoder will be: 118 -> 96 -> 64 -> 32 -> 16 (latent)
    # Decoder will be: 16  -> 32 -> 64 -> 96 -> 118
    model = DynamicAutoencoder(
        input_dim=input_dim,
        latent_dim=latent_dim,
        hidden_dims=[96, 64, 32],
        dropout=0.1,
    )

    # print("---> Configuration 2: Wider Network, shallower network ---")
    # Encoder will be: 118 -> 100 -> 50  -> 25 (latent)
    # Decoder will be: 25  -> 50  -> 100 -> 118
    # model = DynamicAutoencoder(input_dim=input_dim, latent_dim=25, hidden_dims=[100, 50], dropout=0.2)
    ###

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    # criterion = nn.L1Loss() # MAE L1 Loss
    criterion = nn.SmoothL1Loss()  # Huber loss (smooth L1)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-6
    )

    return model, optimizer, criterion, scheduler


def main():
    """Main function: load data, train autoencoder, extract embeddings, compute reconstruction errors, and save results."""
    start_time = time.time()

    # Load configuration parameters defined in TOML file and setup logging
    (
        dataset_path,
        epochs,
        dropout,
        latent_dim,
        hidden_dims,
        logs_dir,
        log_filename,
        training_dir,
        plots_dir,
        shap_dir,
        html_dir,
    ) = load_configuration_from_toml_file()
    create_directory([logs_dir, training_dir])
    logger, log_file = setup_log_file(logs_dir, log_filename=log_filename)
    log(f"Log file created: {log_file}", logger)

    # Log initial CPU usage
    cpu_percent = psutil.cpu_percent(interval=1)
    mem = psutil.virtual_memory()
    log(
        f"Initial CPU usage: {cpu_percent:.1f}%, Memory usage: {mem.percent:.1f}%",
        logger,
    )

    # Load dataset and preprocessing
    log(f"Loading dataset from: {dataset_path}", logger)
    (
        numeric_cols,
        categorical_cols,
        train_loader,
        val_loader,
        train_tensor,
        val_tensor,
        scaler,
        ohe,
    ) = load_and_preprocess_data(dataset_path)
    log(
        f"Dataset loaded. Numeric columns: {len(numeric_cols)}, Categorical columns: {len(categorical_cols)}",
        logger,
        level="done",
    )
    log(
        f"Train samples: {len(train_tensor)}, Val samples: {len(val_tensor)}, Train Batches: {len(train_loader)}, Val Batches: {len(val_loader)}",
        logger,
        level="done",
    )

    # Initialize ML model
    log(
        f"Initializing autoencoder ML model with dropout={dropout}, input_dim={train_tensor.shape[1]}, hidden_dims={hidden_dims} and latent_dim={latent_dim}",
        logger,
    )
    model, optimizer, criterion, scheduler = initialize_model(
        input_dim=train_tensor.shape[1],
        latent_dim=latent_dim,
        hidden_dims=hidden_dims,
        dropout=dropout,
    )

    # Train ML model
    log(f"Training autoencoder for {epochs} epochs, {criterion} criterion...", logger)
    early_stopping = EarlyStopping(
        patience=5, save_path=os.path.join(training_dir, "autoencoder.pt")
    )
    train_losses = train_autoencoder(
        model,
        train_loader,
        val_loader,
        epochs=epochs,
        optimizer=optimizer,
        criterion=criterion,
        early_stopping=early_stopping,
        scheduler=scheduler,
    )
    log(f"Training completed. Final loss: {train_losses[-1]:.4f}", logger, level="done")

    # Compute latent embeddings and t-SNE
    log("Extracting latent vectors and computing t-SNE...", logger)
    model.eval()
    latent_vectors = extract_latent_vectors(model, train_tensor, eval_mode=False)
    z_2d = compute_tsne(latent_vectors)
    log("t-SNE computation done.", logger, level="done")

    # Reconstruction error
    log("Computing reconstruction errors and detecting anomalies...", logger)
    errors, anomalies, threshold, reconstructed = compute_reconstruction_error(
        model, train_tensor, eval_mode=False
    )
    log(
        f"Detected {len(anomalies)} anomalies (threshold={threshold:.4f})",
        logger,
        level="done",
    )

    # Save ML model parameters
    log(
        "Saving ML model parameters, embeddings, errors, and preprocessing objects...",
        logger,
    )
    save_ml_model_parameters(
        training_dir,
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
    )
    log("All results saved successfully !", logger, level="done")

    # Total computational time
    elapsed_time = (time.time() - start_time) / 60
    log(f"Total computation time: {elapsed_time:.2f} minutes", logger)

    # CPU and memory usage at the end
    cpu_percent_end = psutil.cpu_percent(interval=1)
    mem_end = psutil.virtual_memory()
    log(
        f"Final CPU usage: {cpu_percent_end:.1f}%, Memory usage: {mem_end.percent:.1f}%",
        logger,
    )
    log("End of the main program.", logger)


if __name__ == "__main__":
    main()
