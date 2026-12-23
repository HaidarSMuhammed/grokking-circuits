import torch

from analyse import harmonic
from grok import fourier_basis, freq_power


def test_basis_is_orthonormal():
    b = fourier_basis(31)
    assert torch.allclose(b @ b.T, torch.eye(31), atol=1e-4)


def test_single_frequency_is_detected():
    t = torch.arange(31).float()
    w = torch.cos(2 * torch.pi * 5 * t / 31)[:, None]
    assert freq_power(w, fourier_basis(31)).argmax().item() == 4


def test_bias_plus_all_harmonics_is_the_mean_over_equal_sums():
    p = 13
    a = torch.arange(p).repeat_interleave(p)
    s = (a + torch.arange(p).repeat(p)) % p
    lg = torch.randn(p * p, p)
    group = torch.stack([lg[s == c].mean(0) for c in range(p)])[s]
    rebuilt = lg.mean(0) + sum(harmonic(lg, p, k) for k in range(1, p // 2 + 1))
    assert torch.allclose(rebuilt, group, atol=1e-5)
