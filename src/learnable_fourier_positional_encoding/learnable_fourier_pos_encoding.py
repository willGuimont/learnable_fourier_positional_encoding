import math

import torch
import torch.nn as nn


class LearnableFourierPositionalEncoding(nn.Module):
    def __init__(
        self,
        G: int,
        M: int,
        F_dim: int,
        H_dim: int,
        D: int,
        gamma: float,
        use_layernorm: bool = True,
    ):
        """
        Learnable Fourier Features from https://arxiv.org/pdf/2106.02795.pdf (Algorithm 1)
        Implementation of Algorithm 1: Compute the Fourier feature positional encoding of a multi-dimensional position
        Computes the positional encoding of a tensor of shape [..., G, M]
        :param G: positional groups (positions in different groups are independent)
        :param M: each point has a M-dimensional positional values
        :param F_dim: depth of the Fourier feature dimension (must be a positive even integer)
        :param H_dim: hidden layer dimension
        :param D: positional encoding dimension (must be divisible by G)
        :param gamma: scale parameter to initialize Wr ~ N(0, gamma^-2)
        :param use_layernorm: apply LayerNorm before each MLP dense projection (W1 and W2), as used in the paper's experiments
        """
        super().__init__()
        if G <= 0:
            raise ValueError(f"G must be positive, got {G}")
        if M <= 0:
            raise ValueError(f"M must be positive, got {M}")
        if F_dim <= 0 or F_dim % 2 != 0:
            raise ValueError(f"F_dim must be a positive even integer, got {F_dim}")
        if H_dim <= 0:
            raise ValueError(f"H_dim must be positive, got {H_dim}")
        if D <= 0 or D % G != 0:
            raise ValueError(f"D must be a positive multiple of G ({G}), got {D}")
        if gamma <= 0:
            raise ValueError(f"gamma must be positive, got {gamma}")

        self.G = G
        self.M = M
        self.F_dim = F_dim
        self.H_dim = H_dim
        self.D = D
        self.gamma = gamma
        self.use_layernorm = use_layernorm
        self.scale = 1.0 / math.sqrt(self.F_dim)

        # Projection matrix on learned lines (used in eq. 2)
        self.Wr = nn.Linear(self.M, self.F_dim // 2, bias=False)
        # MLP (GeLU(F @ W1 + B1) @ W2 + B2) (eq. 6), with optional LayerNorm before W1 and W2
        if self.use_layernorm:
            self.mlp = nn.Sequential(
                nn.LayerNorm(self.F_dim),
                nn.Linear(self.F_dim, self.H_dim, bias=True),
                nn.GELU(),
                nn.LayerNorm(self.H_dim),
                nn.Linear(self.H_dim, self.D // self.G, bias=True),
            )
        else:
            self.mlp = nn.Sequential(
                nn.Linear(self.F_dim, self.H_dim, bias=True),
                nn.GELU(),
                nn.Linear(self.H_dim, self.D // self.G, bias=True),
            )

        self.init_weights()

    def init_weights(self):
        nn.init.normal_(self.Wr.weight, mean=0.0, std=1.0 / self.gamma)
        # Zero-init MLP biases so a constant offset does not swamp the 1/sqrt(F_dim) Fourier features at init
        for module in self.mlp:
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Produce positional encodings from x
        :param x: tensor of shape [..., G, M] (e.g. [N, G, M] or [B, N, G, M]) where G is the number of
                  positional groups and each group has M-dimensional positional values.
                  Positions in different positional groups are independent.
        :return: positional encoding for x of shape [..., D]
        """
        if x.dim() < 2:
            raise ValueError(
                f"Expected input tensor with at least 2 dimensions [..., G, M], got {x.dim()}D tensor"
            )
        if x.shape[-2] != self.G or x.shape[-1] != self.M:
            raise ValueError(
                f"Expected last two dimensions to be ({self.G}, {self.M}), "
                f"got ({x.shape[-2]}, {x.shape[-1]})"
            )

        # Step 1. Compute Fourier features (eq. 2)
        projected = self.Wr(x)
        cosines = torch.cos(projected)
        sines = torch.sin(projected)
        F = self.scale * torch.cat([cosines, sines], dim=-1)
        # Step 2. Compute projected Fourier features (eq. 6)
        Y = self.mlp(F)
        # Step 3. Flatten group and per-group output dimensions from [..., G, D // G] to [..., D]
        PEx = Y.flatten(-2)
        return PEx


if __name__ == '__main__':
    G = 3
    M = 17
    x = torch.randn((97, G, M))
    enc = LearnableFourierPositionalEncoding(G, M, 768, 32, 768, 10)
    pex = enc(x)
    print(pex.shape)
