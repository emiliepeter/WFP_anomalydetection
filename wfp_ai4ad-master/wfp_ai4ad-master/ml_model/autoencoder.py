"""
Autoencoder class.

Defines a generic autoencoder with configurable latent dimension, activation functions, and dropout.
Includes methods for encoding, decoding, and performing a forward pass.
"""

import os
import sys

from torch import nn

sys.path.append(os.path.dirname(os.path.dirname(__file__)))  # pylint: disable=C0413

from ml_model.autoencoder_core import AutoencoderCore


class Autoencoder(AutoencoderCore):
    """Generic autoencoder with configurable latent dimension, activation functions, and dropout."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 16,
        hidden_dims=(256, 128),
        activation=nn.ReLU,
        dropout: float = 0.0,
    ):
        """Initialize autoencoder class."""
        activation_function = activation() if activation else nn.ReLU()

        # Encoder
        encoder_layers = [
            nn.Linear(input_dim, hidden_dims[0]),
            activation_function,
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            activation_function,
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden_dims[1], latent_dim),
        ]

        # Decoder
        decoder_layers = [
            nn.Linear(latent_dim, hidden_dims[1]),
            activation_function,
            nn.Linear(hidden_dims[1], hidden_dims[0]),
            activation_function,
            nn.Linear(hidden_dims[0], input_dim),
        ]

        super().__init__(encoder_layers, decoder_layers)
