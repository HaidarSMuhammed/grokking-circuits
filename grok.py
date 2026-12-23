"""Train a one-layer transformer on (a + b) mod p until it generalises,
with and without weight decay. analyse.py then takes the trained model apart."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class OneLayer(nn.Module):
    def __init__(self, p, dim=128, heads=4, mlp=512):
        super().__init__()
        self.p, self.h = p, heads
        self.emb = nn.Parameter(torch.randn(p + 1, dim) / dim ** 0.5)
        self.pos = nn.Parameter(torch.randn(3, dim) / dim ** 0.5)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)
        self.up, self.down = nn.Linear(dim, mlp), nn.Linear(mlp, dim)
        self.unemb = nn.Linear(dim, p, bias=False)

    def forward(self, ab):
        x = torch.cat([ab, torch.full_like(ab[:, :1], self.p)], 1)
        x = self.emb[x] + self.pos
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, -1).permute(2, 0, 3, 1, 4)
        # Only the final "=" token is read out, and nothing follows it, so no mask is needed for it.
        att = (q[:, :, -1:] @ k.transpose(-1, -2) / (D // self.h) ** 0.5).softmax(-1)
        r = x[:, -1] + self.o((att @ v).transpose(1, 2).reshape(B, D))
        return self.unemb(r + self.down(F.relu(self.up(r))))


def fourier_basis(p):
    """Orthonormal real Fourier basis over Z_p: constant, cos1, sin1, cos2, sin2, ..."""
    t = torch.arange(p).float()
    rows = [torch.ones(p)]
    for k in range(1, p // 2 + 1):
        rows += [torch.cos(2 * torch.pi * k * t / p), torch.sin(2 * torch.pi * k * t / p)]
    b = torch.stack(rows)
    return b / b.norm(dim=1, keepdim=True)


def freq_power(w, basis):
    """Share of the squared norm of w (p x d) at each frequency 1..p//2."""
    c = (basis @ w).pow(2).sum(1)[1:]
    c = c.view(-1, 2).sum(1)
    return c / c.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, default=97)
    ap.add_argument("--frac", type=float, default=0.35)
    ap.add_argument("--epochs", type=int, default=12000)
    ap.add_argument("--wd", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path("results")
    out.mkdir(exist_ok=True)
    torch.manual_seed(a.seed)
    p = a.p
    X = torch.cartesian_prod(torch.arange(p), torch.arange(p))
    Y = X.sum(1) % p
    perm = torch.randperm(p * p)
    n = int(a.frac * p * p)
    tr, te = perm[:n], perm[n:]
    basis = fourier_basis(p)

    def train(wd):
        torch.manual_seed(a.seed)
        m = OneLayer(p)
        opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=wd, betas=(0.9, 0.98))
        log = []
        for e in range(a.epochs + 1):
            loss = F.cross_entropy(m(X[tr]), Y[tr])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if e % 100 == 0:
                with torch.no_grad():
                    lg = m(X)
                    acc = (lg.argmax(1) == Y).float()
                    gini = freq_power(m.emb[:p], basis).topk(5).values.sum().item()
                    log.append([e, loss.item(), F.cross_entropy(lg[te], Y[te]).item(),
                                acc[tr].mean().item(), acc[te].mean().item(), gini])
                if e % 1000 == 0:
                    print(f"wd={wd}", e, *[f"{v:.3g}" for v in log[-1][1:]], flush=True)
        return m, log

    model, log = train(a.wd)
    _, log0 = train(0.0)
    res = {"p": p, "train_pairs": n, "test_pairs": len(te)}
    first = lambda L, col, thr: next((r[0] for r in L if r[col] > thr), None)
    for name, L in (("weight_decay", log), ("no_weight_decay", log0)):
        res[name] = {"epoch_train_acc_99": first(L, 3, .99), "epoch_test_acc_99": first(L, 4, .99),
                     "final_train_acc": L[-1][3], "final_test_acc": L[-1][4]}

    with torch.no_grad():
        power = freq_power(model.emb[:p], basis)
    print(json.dumps(res, indent=2))
    res["log_columns"] = ["epoch", "train_loss", "test_loss", "train_acc", "test_acc", "top5_freq_share"]
    res["log"], res["log_no_wd"] = log, log0
    (out / "metrics.json").write_text(json.dumps(res, indent=2))

    torch.save(model.state_dict(), out / "model.pt")


if __name__ == "__main__":
    main()
