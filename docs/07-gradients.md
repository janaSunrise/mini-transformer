# Derivatives and gradients

## How much does the output change?

For a function of one variable, the derivative measures how quickly the
output changes near a particular input. For a small change $h$,

$$
f(x+h) - f(x) \approx f'(x)h.
$$

For $f(x)=x^2$, the slope between $x$ and $x+h$ is

$$
\frac{(x+h)^2-x^2}{h} = \frac{2xh+h^2}{h} = 2x+h.
$$

As $h$ approaches zero, the slope approaches $2x$. At $x=3$ the derivative
is 6, so increasing the input by 0.01 should increase the output by about
0.06. The actual increase is $3.01^2-3^2=0.0601$.

## Changing one variable at a time

When a function has several inputs, we need to specify which one we're
changing. A **partial derivative** measures the effect of changing one
input while holding the others fixed.

Consider $f(a,b)=a^2+ab$ at $a=2$ and $b=3$.

| Variable we change | Function with the other variable fixed | Slope at the chosen point |
| --- | --- | --- |
| $a$ | $f(a,3)=a^2+3a$ | $2a+3=7$ |
| $b$ | $f(2,b)=4+2b$ | $2$ |

We write these two slopes as

$$
\frac{\partial f}{\partial a}=2a+b,
\qquad
\frac{\partial f}{\partial b}=a.
$$

At this point, increasing $a$ by 0.01 raises the output by about 0.07.
Increasing $b$ alone by the same amount raises it by 0.02.

## Which scores affect a prediction?

Take one training example, `t → h`. Start with a fresh `65 × 65` score
matrix $W$ filled with zeros. All scores are equal, so the model gives
each possible next character probability $1/65$. For this example, the
cross-entropy in nats is $\ln(65) \approx 4.1744$.

The lookup `W[x]` selects the row for `t`. The target `h` selects one
entry from that row. Written in terms of the scores, the loss is

$$
L(W) = \ln\left(\sum_j e^{W_{t,j}}\right) - W_{t,h}.
$$

The score for `h` appears in both terms. The score for another successor
such as `e` appears only in the sum. A score in a different row, such
as `W[h, e]`, appears nowhere in this expression.

We can estimate each partial derivative by copying the matrix, increasing
one entry by a small amount, and measuring the change in loss.

```py
from pathlib import Path

import numpy as np

from mini_transformer.functional import cross_entropy
from mini_transformer.tokenizer import Tokenizer

tokenizer = Tokenizer(Path("data/shakespeare.txt").read_text(encoding="utf-8"))
V = len(tokenizer.vocab)
W = np.zeros((V, V))
x = tokenizer.encode("t")
y = tokenizer.encode("h")

loss = cross_entropy(W[x], y)
step = 1e-5

for pair in ("th", "te", "he"):
    i, j = tokenizer.encode(pair)
    changed = W.copy()  # Each measurement starts at the same W.
    changed[i, j] += step
    new_loss = cross_entropy(changed[x], y)
    print(pair, (new_loss - loss) / step)
```

| Score increased | Approximate slope | Effect on this example |
| --- | ---: | --- |
| `W[t, h]` | −0.9846 | The target gets more probability, so loss falls. |
| `W[t, e]` | +0.0154 | A competing character gets more probability, so loss rises. |
| `W[h, e]` | 0 | The lookup uses only the `t` row, so loss stays fixed. |

Holding all other **scores** fixed still lets their **probabilities**
change. The entries of a softmax row share a denominator. Increasing one
score changes that denominator for every character in the row.

## The gradient

One partial derivative tells us how the loss changes when we adjust one
weight. The **gradient** collects those derivatives for every weight.
For our score matrix $W$, we write the gradient as $\nabla_W L$.
Each entry lines up with the weight it describes.

$$
(\nabla_W L)_{ij} = \frac{\partial L}{\partial W_{ij}}.
$$

Both `W` and `grad_W` have shape `(65, 65)`. For the single example
`t → h`, only the `t` row affects the loss. Here's a small part of the
gradient when all scores start at zero.

| Current token ↓ / Next token → | `e` | `h` | `i` |
| --- | ---: | ---: | ---: |
| `h` | 0 | 0 | 0 |
| `t` | +0.0154 | −0.9846 | +0.0154 |

## Where do those numbers come from?

Look back at the two terms of the loss. Differentiating the first term
with respect to a score in the `t` row gives the softmax probability of
that successor.

$$
\frac{\partial}{\partial W_{t,j}}
\ln\left(\sum_k e^{W_{t,k}}\right)
= \frac{e^{W_{t,j}}}{\sum_k e^{W_{t,k}}}
= p_j.
$$

The second term, $-W_{t,h}$, contributes $-1$ when $j=h$ and zero
otherwise. So we can compute the whole row by copying the probabilities
and subtracting one at the target. With a uniform prediction, that gives
$1/65 - 1$ for `h` and $1/65$ for each of the other 64 characters.

## Using the gradient to reduce the loss

The gradient points in the direction of steepest local increase in loss.
To reduce the loss, take a small step in the opposite direction. The
learning rate $\eta$ controls the size of that step.

$$
W_{\text{new}} = W - \eta \nabla_W L
$$

Continuing the `t → h` example above, we can compute the exact gradient
and take one step using the same cross-entropy loss in nats.

```py
from mini_transformer.functional import softmax

t, h = tokenizer.encode("th")
grad_W = np.zeros_like(W)
grad_W[t] = softmax(W[t])
grad_W[t, h] -= 1

learning_rate = 0.1
updated = W - learning_rate * grad_W
print(cross_entropy(W[x], y))        # 4.1744 nats
print(cross_entropy(updated[x], y))  # 4.0760 nats
```

Subtracting the negative derivative raises the score for `h`. Subtracting
the positive derivatives lowers the competing scores. Every other row
stays unchanged.

A batch can contain both `t → h` and `t → e`, so the same score may help
one prediction and hurt another. For the mean loss, we add each example's
contribution to its row and divide by the total number of predictions.
