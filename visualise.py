"""Rebuild every figure from results/. Needs history.pt from record.py for the animation."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

import style
from grok import fourier_basis, freq_power

OUT = Path("results")


def to_gif(frames, path, ms, hold_ms):
    """One palette for all frames, so colours do not flicker."""
    picks = frames[:: max(1, len(frames) // 8)] + [frames[-1]]
    w, h = frames[0].size
    sheet = Image.new("RGB", (w, h * len(picks)))
    for i, f in enumerate(picks):
        sheet.paste(f, (0, i * h))
    pal = sheet.quantize(128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=[ms] * (len(q) - 1) + [hold_ms],
              loop=0, optimize=True)


def grab(fig, scale=2):
    fig.canvas.draw()
    im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    return im.resize((im.width // scale, im.height // scale), Image.LANCZOS)


def hero():
    h = torch.load(OUT / "history.pt")
    emb, ep = h["emb"].float(), np.array(h["epoch"])
    p, basis = emb.shape[1], fourier_basis(emb.shape[1])
    train, test = np.array(h["train_acc"]), np.array(h["test_acc"])
    power = torch.stack([freq_power(e, basis) for e in emb])
    # The recorded run is a repeat, so its own strongest frequencies are used, not those of circuit.json.
    keys = sorted((power[-1].topk(3).indices + 1).tolist())
    planes, order = [], []
    for k in keys:
        # The plane spanned by the final cos(k) and sin(k) directions stays fixed over the whole animation.
        c, s = basis[2 * k - 1] @ emb[-1], basis[2 * k] @ emb[-1]
        e1 = c / c.norm()
        e2 = s - (s @ e1) * e1
        planes.append(torch.stack([e1, e2 / e2.norm()], 1))
        inv = pow(k, -1, p)                      # stepping by 1/k mod p visits neighbours on the circle
        order.append(torch.arange(p + 1) * inv % p)
    centred = emb - emb.mean(1, keepdim=True)
    xy = [(centred @ q).numpy() for q in planes]

    fig = plt.figure(figsize=(9.6, 5.6), dpi=200)
    fig.text(0.035, 0.94, "A transformer discovers clock arithmetic", fontsize=17, weight="bold")
    fig.text(0.035, 0.895, f"Embeddings of the numbers 0 to {p - 1} while learning (a + b) mod {p}; "
             "the three frequencies with the most power", fontsize=10, color=style.MUTED)
    rings = []
    for i, k in enumerate(keys):
        ax = fig.add_axes([0.075 + 0.285 * i, 0.38, 0.23, 0.44])
        lim = 1.25 * np.abs(xy[i][-1]).max()
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xticks=[], yticks=[], aspect="equal")
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        line, = ax.plot([], [], color=style.BLUE, lw=0.8, alpha=0.55)
        dots = ax.scatter([], [], s=13, color=style.BLUE, lw=0)
        ax.set_title(f"frequency {k}", fontsize=11, loc="center")
        share = ax.text(0, -lim * 1.02, "", ha="center", va="top", fontsize=9.5, color=style.MUTED)
        rings.append((line, dots, share))
    ax = fig.add_axes([0.075, 0.10, 0.80, 0.20])
    ax.set(xlim=(0, ep[-1]), ylim=(-3, 106), xlabel="epoch", yticks=[0, 50, 100], yticklabels=["0", "50", "100 %"])
    ax.set_title("accuracy", fontsize=11)
    a, = ax.plot([], [], color=style.TEXT, lw=1.6)
    b, = ax.plot([], [], color=style.BLUE, lw=2.4)
    now, = ax.plot([], [], "o", color=style.BLUE, ms=6)
    ta = fig.text(0.885, 0.0, "", fontsize=10.5, color=style.TEXT)
    tb = fig.text(0.885, 0.0, "", fontsize=10.5, color=style.TEXT, weight="bold")

    def draw(t):
        for (line, dots, share), pts, o, k in zip(rings, xy, order, keys):
            line.set_data(*pts[t][o].T)
            dots.set_offsets(pts[t])
            share.set_text(f"{100 * power[t, k - 1]:.0f} % of embedding power")
        a.set_data(ep[:t + 1], 100 * train[:t + 1])
        b.set_data(ep[:t + 1], 100 * test[:t + 1])
        now.set_data([ep[t]], [100 * test[t]])
        ta.set_text(f"train {100 * train[t]:.0f} %")
        tb.set_text(f"test {100 * test[t]:.0f} %")
        ya, yb = 0.255, min(0.225, 0.10 + 0.20 * (100 * test[t] + 3) / 109 - 0.012)
        ta.set_y(ya)
        tb.set_y(yb)

    grokked = int(np.argmax(test > 0.99)) if (test > 0.99).any() else len(ep) - 1
    last = min(len(ep) - 1, grokked + max(4, len(ep) // 8))
    frames = []
    for t in range(0, last + 1):
        draw(t)
        frames.append(grab(fig))
    to_gif(frames, OUT / "hero.gif", 70, 2200)
    fig.savefig(OUT / "hero.png", dpi=200)
    plt.close(fig)


def training(m):
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
    L, L0 = np.array(m["log"]), np.array(m["log_no_wd"])
    ax[0].plot(L[:, 0], 100 * L[:, 3], color=style.TEXT, lw=1.5, label="train")
    ax[0].plot(L[:, 0], 100 * L[:, 4], color=style.BLUE, label="test")
    ax[0].plot(L0[:, 0], 100 * L0[:, 4], color=style.ORANGE, label="test, no weight decay")
    ax[0].set(xlabel="epoch", title="Accuracy, %")
    ax[0].legend(loc="center right", bbox_to_anchor=(1, 0.42))
    ax[1].semilogy(L[:, 0], L[:, 2], color=style.BLUE)
    ax[1].set(xlabel="epoch", title="Test loss, weight decay 1.0")
    ax[2].plot(L[:, 0], 100 * L[:, 5], color=style.BLUE)
    ax[2].set(xlabel="epoch", title="Power in top 5 frequencies, %", ylim=(0, 100))
    fig.tight_layout(w_pad=2.5)
    fig.savefig(OUT / "grokking.png", dpi=150)
    plt.close(fig)


def circuit(c):
    acc = c["test_acc"]
    rows = [("full model", "full"), ("class bias + 4 key harmonics", "bias + key"),
            ("class bias + 4 random harmonics", "bias + random other"),
            ("4 key harmonics, no bias", "key only"), ("key harmonics removed", "key removed"),
            ("class bias only", "bias only")]
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.9), width_ratios=[1, 1.15])
    n = c["test_acc_bias_plus_top_n"]
    ax[0].plot(range(len(n)), [100 * v for v in n], "o-", color=style.BLUE, ms=6)
    ax[0].axhline(100 * acc["full"], color=style.GREY, lw=1)
    ax[0].text(0, 100 * acc["full"] - 3, "full model", color=style.MUTED, va="top", fontsize=10)
    ax[0].set(xlabel="harmonics kept, plus the class bias", title="Test accuracy, %", ylim=(0, 106))
    y = np.arange(len(rows))[::-1]
    v = [100 * acc[k] for _, k in rows]
    ax[1].barh(y, v, 0.5, color=[style.BLUE if k == "bias + key" else "#4b5563" for _, k in rows])
    for yi, vi in zip(y, v):
        ax[1].text(vi + 1.5, yi, f"{vi:.1f}", va="center", fontsize=10)
    ax[1].set(yticks=y, yticklabels=[r for r, _ in rows], xlim=(0, 112), title="Test accuracy by logits kept, %")
    ax[1].grid(axis="y", visible=False)
    ax[1].tick_params(axis="y", colors=style.TEXT, length=0)
    fig.tight_layout(w_pad=2)
    fig.savefig(OUT / "circuit.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    style.use()
    found = json.loads((OUT / "circuit.json").read_text())
    training(json.loads((OUT / "metrics.json").read_text()))
    circuit(found)
    if (OUT / "history.pt").exists():
        hero()
