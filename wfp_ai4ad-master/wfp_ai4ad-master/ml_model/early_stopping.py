"""
Early stopping utility for PyTorch models.

Stops training if validation loss does not improve for a set number of epochs and saves the best
model.
"""

import numpy as np
import torch


class EarlyStopping:
    """Implement the early stopping method."""

    def __init__(self, patience=10, min_delta=1e-4, save_path: str = "autoencoder.pt"):
        """Initialize early stopping class."""
        self.patience = patience
        self.min_delta = min_delta
        self.save_path = save_path
        self.best_loss = np.inf
        self.counter = 0
        self.early_stop = False

    def __call__(self, val_loss, model):
        """Check validation loss and update early stopping state."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0

            # Save current best model weights
            torch.save(model.state_dict(), self.save_path)

        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
