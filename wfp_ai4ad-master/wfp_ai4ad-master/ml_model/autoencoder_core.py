"""Base class for all autoencoders providing shared methods like forward, encode, decode."""

from typing import List

import torch
from torch import nn


class AutoencoderCore(nn.Module):
    """Base class for autoencoders.

    Provides shared methods:
    - forward: full pass
    - encode: get latent representation
    - decode: reconstruct from latent
    """

    def __init__(self, encoder_layers: List[nn.Module], decoder_layers: List[nn.Module]):
        """Initialize autoencoder core class."""
        super().__init__()
        self.encoder = nn.Sequential(*encoder_layers)
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform a full forward pass through the autoencoder."""
        z = self.encode(x)
        return self.decode(z)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input into latent space."""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent representation back to input space."""
        return self.decoder(z)
