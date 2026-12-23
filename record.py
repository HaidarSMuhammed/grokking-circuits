"""Repeat the weight-decay run of grok.py and keep the embedding over time, for the animation."""
import torch
import torch.nn.functional as F

from grok import OneLayer

P, FRAC, EPOCHS, EVERY = 97, 0.35, 8000, 50

torch.manual_seed(0)
X = torch.cartesian_prod(torch.arange(P), torch.arange(P))
Y = X.sum(1) % P
perm = torch.randperm(P * P)
n = int(FRAC * P * P)
tr, te = perm[:n], perm[n:]
torch.manual_seed(0)
model = OneLayer(P)
opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1.0, betas=(0.9, 0.98))
epochs, emb, train_acc, test_acc = [], [], [], []
for e in range(EPOCHS + 1):
    loss = F.cross_entropy(model(X[tr]), Y[tr])
    opt.zero_grad()
    loss.backward()
    opt.step()
    if e % EVERY == 0:
        with torch.no_grad():
            hit = (model(X).argmax(1) == Y).float()
        epochs.append(e)
        emb.append(model.emb[:P].detach().half().clone())
        train_acc.append(hit[tr].mean().item())
        test_acc.append(hit[te].mean().item())
        if e % 1000 == 0:
            print(e, f"train {train_acc[-1]:.3f} test {test_acc[-1]:.3f}", flush=True)
torch.save({"epoch": epochs, "emb": torch.stack(emb), "train_acc": train_acc, "test_acc": test_acc},
           "results/history.pt")
