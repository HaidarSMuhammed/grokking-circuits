"""Take the trained model apart: which components of the logits carry the answer?

Logits on all p^2 pairs split orthogonally into
  bias       a constant per output class (frequency 0),
  harmonics  functions of a + b (mod p), one 2-D subspace per frequency k,
  remainder  everything that depends on a and b in some other way."""
import json

import torch

from grok import OneLayer, fourier_basis, freq_power


def harmonic(logits, p, k):
    """Projection of logits (p^2 x p, pairs in row-major order) on frequency k of a + b."""
    a = torch.arange(p).repeat_interleave(p)
    s = ((a + torch.arange(p).repeat(p)) % p).float()
    out = torch.zeros_like(logits)
    for f in (torch.cos, torch.sin):
        d = f(2 * torch.pi * k * s / p)
        d = d / d.norm()
        out += d[:, None] * (d @ logits)
    return out


@torch.no_grad()
def main(p=97, frac=0.35, seed=0):
    torch.manual_seed(seed)
    X = torch.cartesian_prod(torch.arange(p), torch.arange(p))
    Y = X.sum(1) % p
    te = torch.randperm(p * p)[int(frac * p * p):]      # same split as grok.py
    model = OneLayer(p)
    model.load_state_dict(torch.load("results/model.pt"))
    lg = model(X)
    lg = lg - lg.mean(1, keepdim=True)                  # softmax ignores this shift
    acc = lambda l: (l[te].argmax(1) == Y[te]).float().mean().item()

    bias = lg.mean(0, keepdim=True).expand_as(lg)
    harm = {k: harmonic(lg, p, k) for k in range(1, p // 2 + 1)}
    rest = lg - bias - sum(harm.values())
    total = lg.pow(2).sum()
    share = {k: (v.pow(2).sum() / total).item() for k, v in harm.items()}
    order = sorted(share, key=share.get, reverse=True)
    acc_by_n, run = [acc(bias)], bias.clone()
    for k in order:
        run = run + harm[k]
        acc_by_n.append(acc(run))

    power = freq_power(model.emb[:p], fourier_basis(p))
    key = ((power > 0.02).nonzero().flatten() + 1).tolist()     # chosen from the embedding, not the logits
    key_part = sum(harm[k] for k in key)
    # Trig-identity algorithm: harmonics should have the form sum_k c_k cos(2 pi k (a + b - c) / p).
    s = X.sum(1).float()[:, None] - torch.arange(p).float()
    A = torch.stack([torch.cos(2 * torch.pi * k * s / p).flatten() for k in key], 1)
    y = (lg - bias).reshape(-1, 1)
    coef = torch.linalg.lstsq(A, y).solution
    r2 = 1 - ((y - A @ coef) ** 2).sum() / (y ** 2).sum()

    gen = torch.Generator().manual_seed(1)
    others = [k for k in harm if k not in key]
    rnd = [others[i] for i in torch.randperm(len(others), generator=gen)[:len(key)]]
    res = {"key_frequencies": key,
           "embedding_power_in_key_frequencies": sum(power[k - 1].item() for k in key),
           "logit_power": {"bias": (bias.pow(2).sum() / total).item(),
                           "key_harmonics": sum(share[k] for k in key),
                           "other_harmonics": sum(share[k] for k in others),
                           "remainder": (rest.pow(2).sum() / total).item()},
           "test_acc": {"full": acc(lg),
                        "bias + key": acc(bias + key_part),
                        "key only": acc(key_part),
                        "bias only": acc(bias),
                        "key removed": acc(lg - key_part),
                        "bias removed": acc(lg - bias),
                        "remainder removed": acc(lg - rest),
                        "bias + random other": acc(bias + sum(harm[k] for k in rnd))},
           "cosine_formula_r2_without_bias": r2.item(),
           "cosine_formula_plus_bias_test_acc": acc((A @ coef).view_as(lg) + bias),
           "frequencies_by_logit_power": order[:8],
           "test_acc_bias_plus_top_n": acc_by_n[:9]}
    print(json.dumps(res, indent=2))
    with open("results/circuit.json", "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
