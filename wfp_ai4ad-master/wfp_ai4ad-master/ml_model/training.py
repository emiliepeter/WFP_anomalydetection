"""Training utilities for the autoencoder model, including batch and epoch training functions."""

import numpy as np
import torch
from torch import nn


def train_one_batch(
    model: nn.Module,
    x: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    criterion=nn.MSELoss(),
):
    """Perform one forward/backward pass."""
    optimizer.zero_grad()

    # Replace NaNs with 0 for safe forward pass
    # mask = ~torch.isnan(x)
    x_filled = torch.nan_to_num(x, nan=0.0)

    # Forward pass
    x_hat = model(x_filled)  # x_hat: reconstruction from the latent representation

    # Masked MSE loss: only count where mask=True
    # loss = ((x_hat - x_filled) ** 2 * mask).sum() / mask.sum() # @Carmen: this is done by Usman, evaluate...
    loss = criterion(x_hat, x_filled)

    # Backward and optimize
    loss.backward()
    optimizer.step()

    return loss.item()


def train_one_epoch(
    model: nn.Module,
    dataloader,
    optimizer: torch.optim.Optimizer,
    criterion=nn.MSELoss(),
):
    """Train the model for one epoch."""
    epoch_loss = 0

    for batch in dataloader:
        x = batch[0]
        batch_loss = train_one_batch(model, x, optimizer, criterion)
        epoch_loss += batch_loss

    avg_loss = epoch_loss / len(dataloader)

    return avg_loss


def train_autoencoder(
    model: nn.Module,
    train_loader,
    val_loader,
    epochs: int,
    optimizer: torch.optim.Optimizer,
    criterion=nn.MSELoss(),
    early_stopping=None,
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau,
):
    """Main pipeline: Train the autoencoder machine learning model over multiple epochs."""
    train_losses = []

    for epoch in range(epochs):
        # Train one epoch
        avg_loss = train_one_epoch(model, train_loader, optimizer, criterion)
        train_losses.append(avg_loss)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for (x_batch,) in val_loader:
                x_batch = x_batch.to(next(model.parameters()).device)
                recon = model(x_batch)
                loss = criterion(recon, x_batch)
                val_loss += loss.item() * x_batch.size(0)
        val_loss /= len(val_loader.dataset)

        scheduler.step(val_loss)

        print(f"Epoch {epoch + 1}/{epochs}, Train Loss: {avg_loss:.4f}, Val Loss: {val_loss:.4f}")

        # Early stopping
        early_stopping(val_loss, model)
        if early_stopping.early_stop:
            print(f"Early stopping at epoch {epoch + 1}")
            break

    return np.array(train_losses)
