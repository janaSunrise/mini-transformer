# From counts to learnable parameters

Given `t`, how likely is the next character to be `h`? Our bigram model
answers by counting how often `h` followed `t` in the training text.
We can also learn the answer by making predictions, measuring the loss,
and adjusting the scores that produced those predictions.

Both methods predict a probability distribution. **What changes is how
we obtain the scores.**

## The point where we switch

Let $C_{ij}$ count how often character $j$ follows character $i$. With
Laplace smoothing, we add one to each count. Taking the natural logarithm
gives a table of scores that reproduces the smoothed probabilities.

$$
z_j = \ln(C_{ij}+1)
\quad\Longrightarrow\quad
p_j = \frac{e^{z_j}}{\sum_k e^{z_k}}
    = \frac{C_{ij}+1}{\sum_k(C_{ik}+1)}.
$$

```py
from pathlib import Path

import numpy as np

from mini_transformer.bigram import BigramModel
from mini_transformer.data import split_data
from mini_transformer.functional import cross_entropy, softmax
from mini_transformer.tokenizer import Tokenizer

text = Path("data/shakespeare.txt").read_text(encoding="utf-8")
tokenizer = Tokenizer(text)
train, _ = split_data(tokenizer.encode(text))
V = len(tokenizer.vocab)
t, h, e = tokenizer.encode("the")

model = BigramModel(train, V, alpha=1)
scores = np.log(model.counts + 1)
print(softmax(scores[t])[h])  # 0.340667...
```

There are 20,592 occurrences of `th` among 60,384 pairs starting with
`t`. After smoothing, the probability is $20{,}593 / 60{,}449$. Once
we fix the corpus and smoothing amount, the counts determine every score.

Now replace the table calculated from counts with a fresh matrix.

```py
W = np.zeros((V, V))
print(softmax(W[t])[h])  # 0.015384... = 1/65
```

This is the switch. We still select row `t` and apply softmax. This time,
we choose the initial values of `W` and let training change them directly.
We could even start from the log counts above and continue adjusting them.
What makes a number a learnable parameter is its role in training.

## Weights, logits and probabilities

A **parameter** is a value the model keeps and adjusts during training.
Our matrix `W` contains $65 \times 65 = 4{,}225$ such values, called
**weights**. Each represents a score for one possible transition.

| Quantity | In this example | Meaning |
| --- | --- | --- |
| Weight | `W[58, 46]` | Stored score for `h` after `t` |
| Logits | `W[58]` | All 65 scores selected for the current input |
| Probabilities | `softmax(W[58])` | How likely each successor is |
| Loss | `-np.log(softmax(W[58])[46])` | Cost in nats of the observed `h` |

In this simple model the selected weights are already the logits. In a
transformer, several layers use their weights to compute the logits.

The word *weight* also appears inside softmax. There, $e^{z_j}$ is a
temporary positive value used for normalization. We recompute it from
the logits on each prediction. The model stores and updates $W$.

## Why a lookup can be a linear layer

Represent the input `t` by a one-hot row vector $u$ with a single 1 at
index 58 and zeros elsewhere. Multiplying by $W$ gives

$$
z_j = \sum_i u_i W_{ij} = W_{58,j}.
$$

Every term except the one at index 58 vanishes. That's why `W[t]` gives
the same answer as a matrix multiplication for this input.

```py
u = np.zeros(V)
u[t] = 1
print(np.allclose(u @ W, W[t]))  # True for any values of W
```

A linear layer can also have a **bias** vector $b$, giving $z = uW + b$.
Increasing `b[h]` would raise the score of `h` after every input. Increasing
`W[t, h]` affects only predictions after `t`. We can leave out the bias here
because each row already has an independent score for every successor.

## The forward pass

A forward pass computes predictions using the current weights. For our
bigram model, `W[x]` retrieves every score needed for the inputs. The
target is used to evaluate the prediction.

```py
x = tokenizer.encode("t")  # [58]
y = tokenizer.encode("h")  # [46]

logits = W[x]                    # (1, 65)
probs = softmax(logits)          # (1, 65)
loss = cross_entropy(logits, y)  # One scalar, computed directly from logits
print(probs[0, h], loss)         # 0.015384... and 4.174387... nats
```

Softmax gives equal probability to every character when all scores are
zero. Each exponential is $e^0=1$, so the target receives $1/65$ and
the initial loss is $-\ln(1/65)=\ln(65)$.

Zero initialization works here because `W` holds the logits themselves.
The target tells us directly which score to raise and which to lower. We
could also start with small random scores, for example
`rng.normal(0, 0.01, size=(V, V))` using a NumPy random generator.

**Don't carry zero initialization over to a network with hidden layers.**
Suppose `hidden = np.tanh(u @ W1)` and `logits = hidden @ W2`. If both
matrices are zero, changing any one weight leaves the logits at zero, so
the loss gives no signal about which weight to move. Starting every weight
at the same nonzero value has a different problem. All hidden units compute
the same thing and receive the same updates, so they never become different.
Random starting weights avoid both problems.

## What does changing one weight do?

Try adding $\ln 2$ to `W[t, h]`. This doubles the corresponding softmax
weight from 1 to 2. The denominator also increases, from 65 to 66, so
the probability of `h` becomes $2/66$.

```py
for candidate in (h, e):
    changed = W.copy()  # Both experiments start from the same zero matrix.
    changed[t, candidate] += np.log(2)
    logits = changed[x]
    print(tokenizer.itos[candidate], softmax(logits)[0, h], cross_entropy(logits, y))
```

| Change | Probability of `h` after `t` | Loss for `t → h` in nats |
| --- | ---: | ---: |
| All scores zero | $1/65$ | 4.1744 |
| Raise the score for `h` | $2/66$ | 3.4965 |
| Raise the score for `e` | $1/66$ | 4.1897 |

Increasing the score for `e` hurts the prediction of `h` even though
`W[t, h]` stays fixed. Both scores share the same softmax denominator.

## From a manual change to training

The forward pass leaves the weights unchanged. In the experiment we
chose which weight to change and how far to move it. Training needs a
way to make those decisions across many examples.

The **gradient** tells us how sensitive the loss is to each weight.
Gradient descent takes a small step in the direction that reduces the
loss locally. The learning rate controls the step size. We then use the
updated weights for the next batch.

Both approaches still see just the last character. Learning the scores
by gradient descent lets us practice the training process we'll use for
larger models, while the count table gives us a reference for comparison.
