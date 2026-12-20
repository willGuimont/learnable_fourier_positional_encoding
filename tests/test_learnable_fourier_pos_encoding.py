import math

import pytest
import torch

from learnable_fourier_positional_encoding import LearnableFourierPositionalEncoding


def test_output_shapes():
    G, M, F_dim, H_dim, D, gamma = 3, 17, 64, 32, 768, 10.0
    enc = LearnableFourierPositionalEncoding(G, M, F_dim, H_dim, D, gamma)

    # Standard 3D input [N, G, M]
    x_3d = torch.randn(97, G, M)
    assert enc(x_3d).shape == (97, D)

    # Batched 4D input [B, N, G, M]
    x_4d = torch.randn(4, 15, G, M)
    assert enc(x_4d).shape == (4, 15, D)

    # Single position 2D input [G, M]
    x_2d = torch.randn(G, M)
    assert enc(x_2d).shape == (D,)

    # Empty batch [0, G, M]
    x_empty = torch.randn(0, G, M)
    assert enc(x_empty).shape == (0, D)


def test_wr_initialization_matches_normal_zero_gamma_inv_sq():
    torch.manual_seed(0)
    gamma = 10.0
    enc = LearnableFourierPositionalEncoding(
        G=2, M=16, F_dim=4096, H_dim=32, D=64, gamma=gamma
    )
    weights = enc.Wr.weight.detach()
    expected_std = 1.0 / gamma

    assert abs(weights.mean().item()) < 0.01
    # Verify std is ~1/gamma (0.1), NOT 1/gamma^2 (0.01)
    assert math.isclose(weights.std().item(), expected_std, rel_tol=0.05)


def test_fourier_features_norm_and_gaussian_kernel_approximation():
    torch.manual_seed(42)
    gamma = 5.0
    F_dim = 8192
    enc = LearnableFourierPositionalEncoding(
        G=1, M=4, F_dim=F_dim, H_dim=16, D=32, gamma=gamma
    )
    x = torch.tensor([[[1.0, 2.0, -1.0, 0.5]]])
    y = torch.tensor([[[2.5, 0.5, 0.0, -1.0]]])

    with torch.no_grad():
        px = enc.Wr(x)
        py = enc.Wr(y)
        Fx = enc.scale * torch.cat([torch.cos(px), torch.sin(px)], dim=-1)
        Fy = enc.scale * torch.cat([torch.cos(py), torch.sin(py)], dim=-1)

    # Each (cos, sin) pair has cos^2 + sin^2 = 1; with F_dim/2 pairs scaled by 1/sqrt(F_dim),
    # ||F||_2 = sqrt((F_dim / 2) / F_dim) = 1 / sqrt(2).
    assert torch.allclose(Fx.norm(dim=-1), torch.tensor([[1.0 / math.sqrt(2.0)]]), atol=1e-5)

    # Inner product approximates 0.5 * exp(-||x - y||^2 / (2 * gamma^2))
    dist_sq = (x - y).pow(2).sum().item()
    expected_inner = 0.5 * math.exp(-dist_sq / (2.0 * gamma ** 2))
    actual_inner = (Fx * Fy).sum().item()
    assert math.isclose(actual_inner, expected_inner, abs_tol=0.03)


def test_group_independence():
    torch.manual_seed(0)
    enc = LearnableFourierPositionalEncoding(G=3, M=4, F_dim=32, H_dim=16, D=24, gamma=2.0)
    x1 = torch.randn(5, 3, 4)
    x2 = x1.clone()
    x2[:, 1, :] = torch.randn(5, 4)  # Perturb only group 1

    out1 = enc(x1)
    out2 = enc(x2)
    per_group = enc.D // enc.G

    # Groups 0 and 2 must be unchanged; group 1 must differ
    assert torch.allclose(out1[:, :per_group], out2[:, :per_group])
    assert torch.allclose(out1[:, 2 * per_group :], out2[:, 2 * per_group :])
    assert not torch.allclose(out1[:, per_group : 2 * per_group], out2[:, per_group : 2 * per_group])


def test_gradients_flow():
    enc = LearnableFourierPositionalEncoding(G=2, M=5, F_dim=16, H_dim=8, D=12, gamma=4.0)
    x = torch.randn(7, 2, 5, requires_grad=True)
    out = enc(x)
    out.sum().backward()

    assert x.grad is not None and x.grad.shape == x.shape
    for name, param in enc.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_dtype_preservation(dtype):
    enc = LearnableFourierPositionalEncoding(G=2, M=4, F_dim=16, H_dim=8, D=12, gamma=2.0).to(dtype)
    x = torch.randn(3, 2, 4, dtype=dtype)
    out = enc(x)
    assert out.dtype == dtype


def test_torch_export_compatibility():
    enc = LearnableFourierPositionalEncoding(G=3, M=5, F_dim=32, H_dim=16, D=24, gamma=10.0)
    enc.eval()
    x = torch.randn(2, 6, 3, 5)
    exported = torch.export.export(enc, (x,))
    assert torch.allclose(enc(x), exported.module()(x))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(G=0, M=4, F_dim=16, H_dim=8, D=16, gamma=1.0),
        dict(G=-1, M=4, F_dim=16, H_dim=8, D=16, gamma=1.0),
        dict(G=2, M=0, F_dim=16, H_dim=8, D=16, gamma=1.0),
        dict(G=2, M=4, F_dim=0, H_dim=8, D=16, gamma=1.0),
        dict(G=2, M=4, F_dim=15, H_dim=8, D=16, gamma=1.0),
        dict(G=2, M=4, F_dim=-4, H_dim=8, D=16, gamma=1.0),
        dict(G=2, M=4, F_dim=16, H_dim=0, D=16, gamma=1.0),
        dict(G=3, M=4, F_dim=16, H_dim=8, D=16, gamma=1.0),
        dict(G=2, M=4, F_dim=16, H_dim=8, D=0, gamma=1.0),
        dict(G=2, M=4, F_dim=16, H_dim=8, D=16, gamma=0.0),
        dict(G=2, M=4, F_dim=16, H_dim=8, D=16, gamma=-2.0),
    ],
)
def test_invalid_init_args_raise_value_error(kwargs):
    with pytest.raises(ValueError):
        LearnableFourierPositionalEncoding(**kwargs)


def test_invalid_forward_shapes_raise_value_error():
    enc = LearnableFourierPositionalEncoding(G=3, M=4, F_dim=16, H_dim=8, D=12, gamma=2.0)

    with pytest.raises(ValueError, match="at least 2 dimensions"):
        enc(torch.randn(4))

    with pytest.raises(ValueError, match="last two dimensions"):
        enc(torch.randn(5, 2, 4))  # Wrong G

    with pytest.raises(ValueError, match="last two dimensions"):
        enc(torch.randn(5, 3, 5))  # Wrong M

    with pytest.raises(ValueError, match="last two dimensions"):
        enc(torch.randn(0, 2, 4))  # Empty batch with wrong G
