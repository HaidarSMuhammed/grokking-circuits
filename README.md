# Grokking circuits

Train a one-layer transformer on modular addition, watch it memorise first and generalise much later, then take the trained network apart to find the algorithm it uses.

![Embeddings forming circles](results/hero.gif)

*Each dot is a number from 0 to 96, drawn in the plane of one Fourier frequency. The circles form as test accuracy climbs: the network turns addition into rotation. Recorded in a repeat of the weight-decay run.*

## Results

![Training](results/grokking.png)

Task: predict `(a + b) mod 97` from 3,293 training pairs (35 %), tested on the other 6,116.

| | 99 % train accuracy | 99 % test accuracy | Final test accuracy |
|---|---|---|---|
| weight decay 1.0 | epoch 200 | epoch 5,100 | 99.8 % |
| no weight decay | epoch 200 | never (12,000 epochs) | 5.0 % |

Both runs fit the training set equally fast. Only the regularised one generalises, about 25 times later.

**What it learned.** Four frequencies (19, 32, 34, 41) hold 90 % of the embedding power. The logits over all 97² pairs split orthogonally into a constant bias per class, harmonics of `a + b`, and a remainder:

| Logits kept | Test accuracy |
|---|---|
| full model | 99.8 % |
| class bias + 4 key harmonics | **100 %** |
| class bias + 4 random other harmonics | 1.0 % |
| key harmonics removed | 0.4 % |
| key harmonics without the bias | 49.3 % |
| bias only | 1.0 % |

![Circuit](results/circuit.png)

- The four key frequencies are necessary and, with the bias, sufficient. Dropping everything else (3 % of the logit power) even repairs the few remaining errors.
- The class bias matters. It carries no information about the input, yet accuracy halves without it: the harmonics are offset per class and the bias cancels that offset.
- The textbook closed form, `sum_k c_k cos(2 pi k (a + b - c) / p)`, is a good but incomplete description. It explains 82 % of the variance of the bias-free logits and, with the bias added, gets 83 % of the test pairs right. The learned harmonics are distorted versions of it.

## Method

- Model: 1 layer, width 128, 4 heads, 512 ReLU units, no normalisation, about the smallest network that shows the effect.
- Full-batch AdamW, learning rate 1e-3, betas (0.9, 0.98).
- `grok.py` trains with and without weight decay and logs the spectrum of the embedding, using an orthonormal Fourier basis over Z_p.
- `analyse.py` projects the logits onto each component. Key frequencies are picked from the **embedding** (over 2 % of its power), then tested on the **logits**, so the selection does not use the quantity being evaluated.
- Averaging logits over all pairs with the same sum must equal bias plus all harmonics. This identity is a unit test.

## Run

```
pip install -r requirements.txt
python grok.py       # about an hour on a laptop CPU
python analyse.py    # seconds, uses results/model.pt
python record.py     # repeats the weight-decay run and stores the embedding over time
python visualise.py  # redraws every figure from results/
python -m pytest
```

## Limitations

- One seed and one prime. Other seeds are expected to select other frequencies.
- The repeat for the animation used the same seed on another machine. It reached 99 % test accuracy at epoch 6,000 instead of 5,100, and 19, 32 and 41 dominated again (82 % of the power together), but 34 was much weaker (4 % against 12 %). The exact path is sensitive to rounding; the tables describe the original run.
- The analysis works on inputs and outputs of the network plus its embedding. It does not trace how individual neurons and heads compute the products.

## References

- Power et al., *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*, 2022.
- Nanda et al., *Progress Measures for Grokking via Mechanistic Interpretability*, ICLR 2023.
