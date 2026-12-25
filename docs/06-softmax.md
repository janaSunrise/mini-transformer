# From counts to logits and softmax

Our bigram model gets a distribution by dividing a row of counts by its
sum. The counts come from the corpus. How could we represent the same
distribution with numbers that a neural network can adjust freely?

Give each possible next character a score. These raw scores are called
**logits**. A higher score means a stronger preference. Scores can be
negative, and their sum has no special meaning. For example, dividing
`[2, 1, 0, -1]` by its sum gives `[1, 0.5, 0, -0.5]`. We can't sample from
that because a probability can't be negative.

## Softmax

Softmax takes two steps. First, exponentiate each score to get a positive
weight. Then divide each weight by the sum of all the weights.

$$
p_i = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}}
$$

Here $z_i$ is the score for token $i$, and $V$ is the vocabulary size.
For the four scores above, the weights sum to about 11.475.

| Token | Logit | Weight | Probability |
| --- | ---: | ---: | ---: |
| 0 | 2 | 7.389 | 64.39% |
| 1 | 1 | 2.718 | 23.69% |
| 2 | 0 | 1.000 | 8.71% |
| 3 | −1 | 0.368 | 3.21% |

The exponential preserves the ordering of the scores. It also gives
score differences a useful meaning. Token 0 scores one point higher than
token 1, so it is $e^1 \approx 2.718$ times as likely. If all the scores
are equal, each token gets probability $1/V$.

## Preventing overflow in softmax

Adding 1,000 to every score preserves every difference. But computing
`np.exp(1002)` directly overflows even in double precision. Subtracting
the maximum score $m$ cancels a common factor in the numerator and
denominator.

$$
\frac{e^{z_i-m}}{\sum_j e^{z_j-m}}
= \frac{e^{-m}e^{z_i}}{e^{-m}\sum_j e^{z_j}}
= \frac{e^{z_i}}{\sum_j e^{z_j}}.
$$

Now the largest shifted score is zero, so its weight is 1. All other
weights are at most 1. Try both inputs with the
[NumPy implementation](../src/mini_transformer/functional.py).

```py
import numpy as np
from mini_transformer.functional import softmax, cross_entropy

scores = np.array([2.0, 1.0, 0.0, -1.0])
print(softmax(scores))
print(softmax(scores + 1000))  # Same probabilities
```

## Recovering our bigram probabilities

Adding one to each count in `[0, 1, 1, 1]` gives `[1, 2, 2, 2]`.
Can we choose logits that give exactly `[1/7, 2/7, 2/7, 2/7]`?

Use the **natural logarithm of each adjusted count** as its score.
Exponentiating undoes the logarithm, so softmax recovers the adjusted
counts and divides by 7. Feeding the counts directly to softmax would
give tokens 1, 2 and 3 each $e$ times the probability of token 0 instead
of twice its probability.

```py
adjusted = np.array([1, 2, 2, 2])
logits = np.log(adjusted)
print(softmax(logits))  # [0.14285714 0.28571429 0.28571429 0.28571429]
```

## Cross-entropy directly from logits

For a target ID $y$, we need the loss of the actual next character.
Substituting softmax into the logarithm gives a convenient formula.

$$
-\ln p_y = -\ln\left(\frac{e^{z_y}}{\sum_j e^{z_j}}\right)
= \ln\left(\sum_j e^{z_j}\right) - z_y.
$$

We use the shifted scores on the right. This protects against a second
numerical problem. For logits `[0, -1000]`, the second probability rounds
to zero in floating point. Taking its logarithm would give infinite loss.
The formula above still gives the correct loss to machine precision.

```py
print(cross_entropy(np.array([[0.0, -1000.0]]), np.array([1])))  # 1000.0
```

This differs from an unseen bigram with zero count and no smoothing.
There the model really assigns zero probability. Here a finite score
represents a positive probability too small to store directly.

`cross_entropy` uses the natural logarithm and returns the **mean loss
in nats**. The bigram model's `bits_per_character` uses base 2. For character
predictions we convert between the units with

$$
\text{BPC} = \frac{\text{mean loss in nats}}{\ln 2}.
$$

## Applying softmax to a Shakespeare batch

Run this example from the project root to check the score representation
against a model whose probabilities we already know.

```py
from pathlib import Path

import numpy as np

from mini_transformer.bigram import BigramModel
from mini_transformer.data import get_batch, split_data
from mini_transformer.functional import cross_entropy, softmax
from mini_transformer.tokenizer import Tokenizer

text = Path("data/shakespeare.txt").read_text(encoding="utf-8")
tokenizer = Tokenizer(text)
train, val = split_data(tokenizer.encode(text))
model = BigramModel(train, len(tokenizer.vocab), alpha=1)

# Add 1 to match its Laplace smoothing.
# For each row, softmax(ln(C + 1)) = (C + 1) / Σ(C + 1).
scores = np.log(model.counts + 1)
print(np.allclose(softmax(scores), model.probs))  # True

rng = np.random.default_rng(42)
x, y = get_batch(train, batch_size=32, context_length=16, rng=rng)

# Each input ID selects a whole row of 65 scores.
# logits[b, t, j] = scores[x[b, t], j], giving shape (32, 16, 65).
logits = scores[x]

# Cross-entropy uses ln
print(cross_entropy(logits, y) / np.log(2))  # 3.5794 BPC on this batch

# Indexing with both x and y selects P(next = y | current = x).
# Average -log₂(p) over the same 32 × 16 = 512 observed transitions.
print(-np.log2(model.probs[x, y]).mean())    # Same batch, same loss
```

| Array | Shape | Meaning |
| --- | --- | --- |
| `scores` | `(65, 65)` | One row per possible current character |
| `x` and `y` | `(32, 16)` | Current and target IDs at 512 positions |
| `scores[x]` | `(32, 16, 65)` | One row of 65 scores for each position |
| `softmax(logits)` | `(32, 16, 65)` | 512 separate probability distributions |

`axis=-1` always selects the last axis. In the score table that's axis 1,
and in the batch it's axis 2. Both hold the 65 possible next characters.
`keepdims=True` leaves the batch totals shaped `(32, 16, 1)`, so each
position gets its own denominator.

Inside `cross_entropy`, `targets[..., None]` adds a length-one axis to the
target IDs. `np.take_along_axis` uses these IDs to select one score from
each group of 65. We average the resulting 512 losses.

The scores here still come from counts. Softmax converts scores into
probabilities, and cross-entropy measures their quality. To train a
neural bigram model, the next step is to start with adjustable scores
and work out how changing each one affects the loss.
