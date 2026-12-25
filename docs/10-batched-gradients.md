# Gradients for a batch of predictions

Suppose we train a bigram model on two examples, `t → h` and `t → e`.
Both predictions read the same row of the score matrix `W`, but they
have different targets. How should we update that one row?

## Start with a single prediction

Let $z$ be the logits for one position, $p$ the softmax probabilities,
and $q$ the one-hot vector for the correct character. We
[already found](09-analytical-gradients.md) the gradient of the
cross-entropy $\ell$ in nats.

$$
\nabla_z \ell = p - q
$$

In code, copy the probabilities and subtract one at the target index.

## Two targets for one input

Use a three-character vocabulary in the order `[e, h, t]`, with IDs
`[0, 1, 2]`. Start with zero scores. Both examples use `W[2]`, so both
predict `[1/3, 1/3, 1/3]`. Subtracting one at the target gives different
gradients for the two examples.

**Why can we average the gradients?** Our loss is the mean of the two
individual losses. Differentiation distributes over addition, and the
factor $1/2$ is constant with respect to the weights. So the derivative
of the mean is the mean of the derivatives.

$$
L(W) = \frac{\ell_1(W) + \ell_2(W)}{2}
\qquad\Longrightarrow\qquad
\nabla_W L = \frac{\nabla_W \ell_1 + \nabla_W \ell_2}{2}.
$$

We evaluate both gradients at the same $W$ before updating any weights.
If we duplicate the entire batch, the sum of the gradients and the number
of examples both double, so the mean gradient stays the same.

| Example | Slope for `e` | Slope for `h` | Slope for `t` |
| --- | ---: | ---: | ---: |
| `t → h` gradient | +1/3 | −2/3 | +1/3 |
| `t → e` gradient | −2/3 | +1/3 | +1/3 |
| Mean gradient for `W[2]` | −1/6 | −1/6 | +1/3 |

For the `h` score, the first example contributes $-2/3$ and the second
contributes $+1/3$. Their mean is $-1/6$. Subtracting that gradient raises
the score for `h`. The same happens for `e`. Neither example has `t` as
its target, so its score goes down. The other two input rows stay fixed.

## From position gradients to weight gradients

Our input and target arrays each have shape `(B, T)`. The lookup `W[x]`
produces `(B, T, V)` logits. Each position gets its own gradient, even
when several positions read the same row of `W`.

Let $N=B T$ be the number of predictions. Since the loss is the mean of
the individual losses, its derivative is the mean of their derivatives.
For a weight in row $i$ and column $j$,

$$
\frac{\partial L}{\partial W_{ij}}
= \frac{1}{N}\sum_{(b,t):\,x_{bt}=i}
  \left(p_{btj}-q_{btj}\right).
$$

Only positions that used row $i$ contribute to its sum. We divide by
**all** $N$ predictions because the other positions contribute zero to
that row. For 32 sequences of 16 tokens, the denominator is 512 even
if a particular character appears only twice.

## Computing the gradient in NumPy

Run the snippets in order from the project root. Each of the two
sequences below contains one prediction, so `B = 2` and `T = 1`.

```py
import numpy as np

from mini_transformer.functional import cross_entropy, softmax

W = np.zeros((3, 3))
x = np.array([[2], [2]])  # t, t
y = np.array([[1], [0]])  # h, e

def batch_gradient(W, x, y):
    logits = W[x]                    # (B, T, V)
    grad_logits = softmax(logits)

    # Select one target per position to compute p - q.
    b, t = np.indices(y.shape)
    grad_logits[b, t, y] -= 1
    grad_logits /= y.size            # Mean loss over B × T predictions.

    # Each input ID sends its gradient back to the row it read.
    grad_W = np.zeros_like(W)
    np.add.at(grad_W, x, grad_logits)
    return grad_W

grad_W = batch_gradient(W, x, y)
print(grad_W)
```

## How NumPy selects the target scores

`np.indices(y.shape)` gives two arrays of the same shape as `y`. The
first holds sequence indices and the second holds positions within
each sequence. Here `t` is a position index, separate from the character
named `t`.

```text
b = [[0],     t = [[0],     y = [[1],
     [1]]          [0]]          [0]]
```

NumPy reads the three arrays together. The first entries select
`grad_logits[0, 0, 1]` for the target `h`. The second entries select
`grad_logits[1, 0, 0]` for the target `e`. These are distinct positions,
so each target gets exactly one subtraction. We divide by `y.size`
because the loss is averaged across both positions.

## Why repeated inputs need `np.add.at`

The reverse lookup has a different constraint. Both positions map to
`grad_W[2]`. Using `grad_W[x] += grad_logits` can overwrite a contribution
because NumPy updates a temporary array. `np.add.at` adds both contributions
to the same row. For these two inputs, it performs the equivalent of

```text
grad_W[2] += grad_logits[0, 0]    →  [+1/6, -2/6, +1/6]
grad_W[2] += grad_logits[1, 0]    →  [-1/6, -1/6, +2/6]
```

The resulting weight gradient has one row per vocabulary item.

```text
[[ 0.        0.        0.      ]
 [ 0.        0.        0.      ]
 [-0.166667 -0.166667  0.333333]]
```

## Checking the batch gradient

Compare `batch_gradient` with numerical slopes before relying on it. Use
random weights so that every row gives a different prediction, and enough
positions that some inputs must repeat. Here 24 positions share 5 rows.

```py
rng = np.random.default_rng(0)
W_check = rng.normal(size=(5, 5))
x_check = rng.integers(0, 5, size=(4, 6))
y_check = rng.integers(0, 5, size=(4, 6))

step = 1e-5
numerical = np.zeros_like(W_check)
for i, j in np.ndindex(W_check.shape):
    up, down = W_check.copy(), W_check.copy()
    up[i, j] += step
    down[i, j] -= step
    change = cross_entropy(up[x_check], y_check) - cross_entropy(down[x_check], y_check)
    numerical[i, j] = change / (2 * step)

analytical = batch_gradient(W_check, x_check, y_check)
print(np.abs(analytical - numerical).max() < 1e-8)  # True
```

This **central difference** measures the loss on both sides of each weight.
Its error shrinks with the square of the step, while the one-sided version's
error shrinks only in proportion to the step. The same check works for any
layer whose gradient we derive by hand.

## Taking one step

```py
updated = W - 0.1 * grad_W
print(cross_entropy(W[x], y))        # 1.098612 nats
print(cross_entropy(updated[x], y))  # 1.082222 nats
```

We can use the same function with the full Tiny Shakespeare vocabulary.
Here the matrix starts at zero again. The two losses measure the same
batch before and after one update.

```py
from pathlib import Path
from mini_transformer.data import get_batch, split_data
from mini_transformer.tokenizer import Tokenizer

text = Path("data/shakespeare.txt").read_text(encoding="utf-8")
tokenizer = Tokenizer(text)
train, val = split_data(tokenizer.encode(text))
V = len(tokenizer.vocab)
W = np.zeros((V, V))
x, y = get_batch(train, 32, 16, np.random.default_rng(42))
grad_W = batch_gradient(W, x, y)
print(grad_W.shape)  # (65, 65)
print(cross_entropy(W[x], y))                   # 4.174387 nats
print(cross_entropy((W - 0.1 * grad_W)[x], y))  # 4.173696 nats
```

A lower loss on this batch tells us that the step helped on these
examples. We need held-out text to see whether the improvement carries
over to new sequences.

## Why gradient descent recovers bigram frequencies

When we counted pairs in Tiny Shakespeare, we found that `h` followed
`t` about 34.1% of the time. If we start with zero weights and learn
from prediction errors, why should we expect the same answer?

Imagine using every adjacent pair in the training split exactly once
in one large batch. We evaluate all predictions at the same $W$ and
minimize the mean cross-entropy in nats, without smoothing or regularization.

- $N$ is the total number of pairs, `len(train) - 1`.
- $C_{ij}$ counts how often $j$ follows $i$.
- $N_i = \sum_j C_{ij}$ counts all pairs starting with $i$.
- $p_{ij} = \operatorname{softmax}(W[i])_j$ is the model's current
  probability of predicting $j$ after $i$.

### Grouping the gradients by input

Every occurrence of $i$ selects the same row of $W$, so the model
predicts the same $p_{ij}$ on all $N_i$ occasions. Only the target
changes. For the weight $W_{ij}$, we can group the contributions to
the gradient by whether the target was $j$.

| Target after $i$ | Number of occurrences | Contribution per occurrence |
| --- | ---: | ---: |
| $j$ | $C_{ij}$ | $p_{ij} - 1$ |
| Any other character | $N_i - C_{ij}$ | $p_{ij}$ |

Adding these contributions and dividing by all $N$ predictions gives

$$
\begin{aligned}
\frac{\partial L}{\partial W_{ij}}
&= \frac{C_{ij}(p_{ij}-1) + (N_i-C_{ij})p_{ij}}{N} \\
&= \frac{N_i p_{ij} - C_{ij}}{N}.
\end{aligned}
$$

The numerator compares how many times the model **expects** $j$ to
follow $i$ with how many times it **actually did**.

For example, `t` starts 60,384 training pairs and `h` follows it 20,592
times. At initialization, $p_{th} = 1/65$, so the model expects only
$60{,}384/65 \approx 929$ occurrences of `th`. The gradient is negative.
Subtracting it raises `W[t, h]`. If the model predicted `h` too often,
the gradient would be positive and the update would lower that score.

### Where does the gradient vanish?

For an observed input ($N_i > 0$), setting the gradient to zero gives

$$
N_i p_{ij} - C_{ij} = 0
\quad\Longrightarrow\quad
\boxed{p_{ij} = \frac{C_{ij}}{N_i}}.
$$

This is exactly the probability we obtained by normalizing each row of
the count table. For `t → h`, the target is $20{,}592/60{,}384 \approx 34.1\%$.
An individual mini-batch can have different frequencies, so its gradient
can still move the weights even when the full training gradient is zero.

A zero gradient alone doesn't prove that we've reached the lowest loss.
Here it does, because the loss is **convex** in $W$. Each prediction's loss
is $\ln\sum_j e^{z_j}$, which is convex, minus a single score, which is
linear. An average of convex functions is also convex, so any point with
zero gradient is a global minimum. A transformer's loss isn't convex in its
weights, so we lose this guarantee there.

### What about unseen pairs?

If $i$ occurs but $j$ never follows it, then $C_{ij}=0$. The count
model assigns that pair zero probability. Softmax gives every character
positive probability for finite scores, so gradient descent can only
approach this solution as the score for $j$ falls relative to the others.

If $i$ never occurs as an input, then $N_i=0$ and every gradient in that
row is zero. Training leaves the row at its initial values. With zero
initialization, its predictions stay uniform.
