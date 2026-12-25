# Measuring predictions with cross-entropy

In `First Citizen`, the character after the first `t` is a space. Our
bigram model assigns 34.10% to `h` and 24.64% to a space. Its most
likely guess is wrong. Would a model that assigned just 0.1% to the
space deserve the same score?

**Accuracy** counts both guesses as wrong. **Loss** lets us measure
how much probability each model assigned to the character that actually
appeared. During evaluation we look up that probability directly. We
don't need to sample a character.

## What should a loss function do?

Let $p$ be the probability assigned to the character that actually appears.
For our next-character predictions, we want a loss with three properties.

- Giving the correct character more probability should lower the loss.
- Giving it probability 1 should produce zero loss.
- Giving it a probability close to zero should carry a large penalty.

The negative logarithm has all three properties. In particular, the
penalty grows without bound as $p$ approaches zero.

## Scoring one prediction

Using base 2, the loss in bits is $-\log_2(p)$. This is the negative
log-likelihood of the observed character.

| Probability of the actual character | Loss in bits |
| ---: | ---: |
| 100% | 0 |
| 50% | 1 |
| 25% | 2 |
| 12.5% | 3 |
| 0.1% | 9.97 |

Each time the probability halves, the loss increases by one bit. The
space after `First` costs about 2.02 bits because its probability is
just below 25%. The model that gave it 0.1% pays almost 10 bits.

## Why use a logarithm?

To score the continuation `he` after `t`, the bigram model multiplies
the probability of `h` after `t` by the probability of `e` after `h`.
For long passages, multiplying many small probabilities can produce a
number too small for the computer to represent. Logarithms turn the
product into a sum, so we can add the individual losses instead.

$$
-\log_2(p_1 p_2) = -\log_2(p_1) - \log_2(p_2)
$$

## Why not use `1 - p`?

Suppose we see the same context four times. The next character is `a`
three times and `b` once. Compare two models that both pick `a` as their
most likely answer.

| Probabilities for `a` and `b` | Accuracy | Mean `1 - p` | Mean loss in bits |
| --- | ---: | ---: | ---: |
| 75% and 25% | 75% | 0.375 | 0.811 |
| 90% and 10% | 75% | 0.300 | 0.944 |

For the second model, `1 - p` gives three penalties of 0.1 and one of
0.9. Their mean is 0.3. By that measure the model can do even better by
giving `a` 100% and `b` 0%, despite having seen `b` once.

Log loss rewards matching the observed frequencies. Reducing the
probability of `b` from 25% to 10% raises the cost of that one observation
from 2 to 3.32 bits. That increase outweighs the savings on the three
occurrences of `a`.

This connects counting to learning. Normalizing each observed row already
gives the probabilities that minimize its training log loss. Later, a
neural network will adjust shared weights in small steps to reduce loss.
The loss tells us how well the predictions fit the data, and its gradient
tells us how a small change in each weight would affect that loss.

## Scoring a sequence

Given the initial `F` in `First`, we have four predictions to score.

| Current | Target | Probability of target | Loss in bits |
| --- | --- | ---: | ---: |
| `F` | `i` | 17.21% | 2.54 |
| `i` | `r` | 5.83% | 4.10 |
| `r` | `s` | 5.52% | 4.18 |
| `s` | `t` | 13.55% | 2.88 |

## Cross-entropy loss

Each position has one observed target. Let $p_i$ be the probability
assigned to that target at position $i$. The **cross-entropy loss** is
the mean negative log-likelihood over all $N$ predictions.

$$
L = -\frac{1}{N}\sum_{i=1}^{N}\log_2(p_i)
$$

Using base 2 gives us **bits per character (BPC)**. Taking the mean lets
us compare passages of different lengths. For `First`, we average the
four losses above to get about 3.425 BPC.

To reproduce the calculation from the project root, use the same
training split as the generator.

```py
from pathlib import Path

import numpy as np

from mini_transformer.bigram import BigramModel
from mini_transformer.data import split_data
from mini_transformer.tokenizer import Tokenizer

text = Path("data/shakespeare.txt").read_text(encoding="utf-8")
tokenizer = Tokenizer(text)
train, val = split_data(tokenizer.encode(text))
model = BigramModel(train, len(tokenizer.vocab))

tokens = tokenizer.encode("First")
x, y = tokens[:-1], tokens[1:]
target_probs = model.probs[x, y]
losses = -np.log2(target_probs)
print(losses.mean())  # 3.4254 bits per character
```

`model.probs[x, y]` pairs up the indices. The first lookup uses the row
for `F` and column for `i`, the second uses the row for `i` and column for
`r`, and so on. We get four probabilities from the entire 65 × 65 table.

## How good is our model?

A uniform model gives each of the 65 characters the same probability,
so its loss is the same for every prediction.

$$
-\log_2(1/65) = \log_2(65) \approx 6.022 \text{ BPC}
$$

On `First`, the bigram model's top guess misses all four targets, yet it
assigns each one more probability than the uniform model does. Across
the full training and validation splits, the results differ sharply.

| Model | Training loss (BPC) | Validation loss (BPC) |
| --- | ---: | ---: |
| Uniform | 6.022 | 6.022 |
| Bigram | 3.537 | ∞ |

## What happens on unseen text?

The first character of each split supplies the initial context. We score
every subsequent character using the same model fitted on `train`.

```py
train_probs = model.probs[train[:-1], train[1:]]
val_probs = model.probs[val[:-1], val[1:]]
print(-np.log2(train_probs).mean())  # 3.5374 BPC
print(np.count_nonzero(val_probs == 0))  # 187
```

The validation text contains `buzz!`. During training, the model saw
`z` followed by other characters, but it never saw `z!`. The `z` row
therefore has observations, so the fallback for an empty row doesn't
apply. The specific cell for `z → !` has probability zero.

Across 111,539 validation predictions, 187 occurrences of 23 distinct
pairs receive zero probability. Even one such event makes the mean loss
infinite because $-\log_2(p)$ grows without bound as $p$ approaches zero.
Skipping these events would leave the model's worst predictions out of
the score. This motivates **smoothing**, which reserves some probability
for pairs missing from the training text.
