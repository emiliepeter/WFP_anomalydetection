"""
DynamicAutoencoder class.

Defines a dynamic autoencoder architecture where the encoder and decoder layers are built based on a
provided list of hidden dimensions. Includes methods for encoding, decoding, and performing a
forward pass.
"""

import os
import sys

from torch import nn

sys.path.append(os.path.dirname(os.path.dirname(__file__)))  # pylint: disable=C0413

from ml_model.autoencoder_core import AutoencoderCore


class DynamicAutoencoder(AutoencoderCore):
    """
    A dynamic autoencoder architecture built based on the provided list of hidden dimensions.

    Encoder: architecture built dynamically: input_dim  -> hidden_dims[0]  -> ... -> latent_dim
    Decoder: architecture built dynamically: latent_dim -> hidden_dims[-1] -> ... -> input_dim
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_dims=None,
        activation=nn.ReLU,
        dropout: float = 0.0,
    ):
        """Initialize autoencoder class."""
        # Encoder
        encoder_layers = []
        last_dim = input_dim  # First layer: maps the input dimension to the first hidden dimension

        for h_dim in hidden_dims:
            encoder_layers.append(nn.Linear(last_dim, h_dim))
            encoder_layers.append(nn.BatchNorm1d(h_dim))
            encoder_layers.append(activation())
            encoder_layers.append(nn.Dropout(dropout))
            last_dim = h_dim

        encoder_layers.append(
            nn.Linear(last_dim, latent_dim)
        )  # Final layer: maps the last hidden dimension to the latent space

        # Decoder
        decoder_layers = []
        reversed_hidden_dims = hidden_dims[::-1]
        last_dim = latent_dim  # First layer: maps the latent space to the last hidden dimension

        for _h, h_dim in enumerate(reversed_hidden_dims):
            decoder_layers.append(nn.Linear(last_dim, h_dim))
            decoder_layers.append(activation())
            # decoder_layers.append(nn.Dropout(dropout)) # This is usually omitted in decoder
            last_dim = h_dim

        decoder_layers.append(
            nn.Linear(last_dim, input_dim)
        )  # Final layer: maps the last hidden dimension back to the original input dimension

        super().__init__(encoder_layers, decoder_layers)
