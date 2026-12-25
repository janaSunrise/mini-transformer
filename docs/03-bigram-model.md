# Bigram language model

A bigram is a pair of consecutive tokens. The word `First` contains four
overlapping bigrams. Read down each column to pair the current character
with its successor.

```text
Current    F    i    r    s
Next       i    r    s    t
Pair       Fi   ir   rs   st
```

## How much context does it use?

The pair contains two characters, but one of them is the target. The
model sees only **one character of context**. To predict what comes after
`First`, it asks what usually follows `t`. It uses the same probability
distribution after `act` and `night`, since they also end in `t`.

$$
P(x_t \mid x_1, \ldots, x_{t-1}) \approx P(x_t \mid x_{t-1})
$$

The left side uses the entire prefix. The bigram model approximates it
using only the most recent token on the right.

## How does it learn?

Start with zero counts. Every time we encounter a lowercase `t` in the
training text, look one character ahead and add one to that character's
count. Here are the first three times this happens in Tiny Shakespeare.

| Where we find `t` | What follows | Space count | `i` count | `h` count |
| --- | --- | ---: | ---: | ---: |
| End of `First` in `First Citizen` | Space | 1 | 0 | 0 |
| Inside `Citizen` | `i` | 1 | 1 | 0 |
| Inside `further` | `h` | 1 | 1 | 1 |

After one observation, a space is the only continuation we've seen.
After three observations, each continuation has appeared once. The next
lowercase `t` occurs in another `First Citizen`, so the space count rises
to two. The estimated probability of a space goes from one in three to
two in four. This is how the model learns from each new observation.

## Representing the counts in NumPy

We repeat the same process for every character. With 65 possible current
characters and 65 possible next characters, we need a `65 × 65` matrix.
Each row represents the current character and each column represents a
possible successor.

```py
from pathlib import Path

import numpy as np

from mini_transformer.data import split_data
from mini_transformer.tokenizer import Tokenizer

text = Path("data/shakespeare.txt").read_text(encoding="utf-8")
tokenizer = Tokenizer(text)
train, _ = split_data(tokenizer.encode(text))
V = len(tokenizer.vocab)
counts = np.zeros((V, V), dtype=np.int32)

x = train[:-1]
y = train[1:]

for current, following in zip(x, y):
    counts[current, following] += 1
```

The slices differ by one position. The first iteration increments the
cell for `F → i`, the next increments `i → r`, and so on. The 1,003,854
training tokens give us 1,003,853 adjacent pairs. One pass counts each
position exactly once, so we don't need random batches for this model.

For example, `t` has ID 58 and `h` has ID 46. Each occurrence of `th`
increments `counts[58, 46]`. Reversing the indices would count `ht`.
We use `int32` because a pair can occur far more than 255 times, even
though each individual token ID fits in `uint8`.

[BigramModel](../src/mini_transformer/bigram.py) performs the same counting
loop with one NumPy operation.

```py
counts.fill(0)  # Start fresh so we count each pair only once.
np.add.at(counts, (x, y), 1)
```

Each `x[i]` selects a row and `y[i]` selects a column. The important part
is how repeated indices behave. In `thth`, the pair `th` occurs twice.
`np.add.at` increments its cell twice. With a fresh zero matrix,
`counts[x, y] += 1` would update a temporary copy and write the same
incremented value back twice, leaving the count at one.

## From counts to conditional probability

After counting the training split, the most frequent entries in the
`t` row are as follows.

| Next character | Count | Probability given `t` |
| --- | ---: | ---: |
| `h` | 20,592 | 34.10% |
| Space | 14,879 | 24.64% |
| `o` | 5,328 | 8.82% |
| `e` | 3,918 | 6.49% |
| `i` | 2,698 | 4.47% |
| `,` | 1,742 | 2.88% |
| All other characters combined | 11,227 | 18.59% |

Read $P(h \mid t)$ as “the probability that the next character is `h`,
given that the current character is `t`.” The word *given* tells us which
pairs to count in the denominator. Only the 60,384 pairs starting with
`t` matter for this question.

$$
P(\text{h} \mid \text{t}) = \frac{20{,}592}{60{,}384} \approx 34.1\%
$$

We can do this for all 65 rows at once by dividing each count by the
total for its row. This is called **normalization**.

```py
row_totals = counts.sum(axis=1, keepdims=True)
probs = counts / row_totals

t = tokenizer.stoi["t"]
h = tokenizer.stoi["h"]
print(probs[t, h])  # 0.341017...
```

`axis=1` sums across the columns, so each row gets one total.
`keepdims=True` keeps those totals in a column of shape `(65, 1)`.
Broadcasting then divides every entry in the `t` row by 60,384, every
entry in the `h` row by its own total, and so on. Every row in this
training split has observations, so each resulting row sums to 1.
For smaller corpora, the implementation leaves a uniform distribution
in any row with zero observations to avoid dividing by zero.

To predict after `First`, we look up `probs[t]`. That entire row is the
prediction. It tells us that `h` is the most likely next character while
still assigning a space almost a one-in-four chance.

## Generating text

If we always choose the most likely character, the learned table sends
`t → h → e → space → t`. Returning to the same row makes the cycle repeat.
Instead, we draw a character according to the probabilities in that row.

```py
rng = np.random.default_rng(42)
current = tokenizer.stoi["t"]
next_token = rng.choice(V, p=probs[current])
```

After `t`, both `h` and a space are possible, with `h` more likely.
The sampled token becomes the current token for the next draw. The
counts stay fixed throughout generation.
