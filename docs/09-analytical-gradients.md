# Analytical gradient of softmax cross-entropy

For the training example `t → h`, increasing the score of `h` lowers the
loss. Increasing the score of `e` raises it. How can we find both slopes
without changing the weights and running the model again?

## Numerical and analytical gradients

A numerical derivative changes one weight by a small amount, measures the
change in loss, and divides by the size of the change. Doing this once for
each entry in a `65 × 65` matrix would require 4,225 extra forward passes.

An analytical derivative gives us a formula for the slope. We can use the
probabilities from one forward pass to calculate every derivative for this
example. The key is to follow how a change in one score reaches the loss.

## The chain rule

Suppose $u=x^2+1$ and $f=\ln(u)$. A change in $x$ changes $u$, which in
turn changes $f$. The chain rule multiplies the two rates of change.

$$
\frac{df}{dx}
=\frac{df}{du}\frac{du}{dx}
=\frac{1}{u}\cdot 2x
=\frac{2x}{x^2+1}.
$$

At $x=2$, the inner derivative is 4 and the outer derivative is $1/5$.
The resulting slope is $4/5$. Increasing $x$ by 0.01 should increase
$f$ by about 0.008. The actual increase is about 0.007988.

For the loss calculation, we'll need two derivative rules.

$$
\frac{d}{du}\ln(u)=\frac{1}{u}\quad(u>0),
\qquad
\frac{d}{du}e^u=e^u.
$$

## Write the loss in terms of logits

Let $z$ be the row of scores for the current character and $y$ the ID
of the target. In `t → h` we read row 58 of the weight matrix $W$ and
the target is column 46. The softmax denominator $S$ is shared by all
65 possible successors.

$$
S=\sum_j e^{z_j}, \qquad p_i=\frac{e^{z_i}}{S}.
$$

For one prediction, cross-entropy in nats is the negative natural
logarithm of the target probability.

$$
L=-\ln p_y=-\ln\left(\frac{e^{z_y}}{S}\right)=\ln S-z_y.
$$

There are two ways a score can affect this loss. Every score affects the
shared denominator. Only the target score appears in the second term.

## Differentiate the shared denominator

Change $z_i$ while holding the other scores fixed. Only the term
$e^{z_i}$ changes in the sum, so $\partial S/\partial z_i=e^{z_i}$.
Applying the chain rule to the logarithm gives

$$
\frac{\partial \ln S}{\partial z_i}
=\frac{1}{S}\frac{\partial S}{\partial z_i}
=\frac{e^{z_i}}{S}
=p_i.
$$

The derivative of the first term is exactly the probability the model
assigned to candidate $i$.

## Differentiate the target score

If $i=y$, raising $z_i$ by one raises $z_y$ by one. The derivative of
$-z_y$ is therefore $-1$. If $i\ne y$, the target score stays fixed and
the derivative of this term is zero. Combining both terms gives

$$
\frac{\partial L}{\partial z_i} =
\begin{cases}
p_i-1 & \text{if } i=y, \\
p_i & \text{if } i\ne y.
\end{cases}
$$

A **one-hot vector** $q$ has a 1 at the target index and zeros everywhere
else. This lets us express both cases in a single subtraction.

$$
\boxed{\nabla_z L=p-q}
$$

For example, if the target has ID 1, only the second entry changes when
we subtract the one-hot vector.

```text
Candidate ID        0      1      2      3
Prediction p     0.10   0.60   0.20   0.10
Target q         0.00   1.00   0.00   0.00
Gradient p − q  +0.10  −0.40  +0.20  +0.10
```

All entries of the gradient sum to zero. Both $p$ and $q$ sum to one.
This also explains why adding the same constant to every logit leaves
the loss unchanged.

## Which weights receive the gradient?

For `t → h`, the logit vector is `W[58]`. Its gradient has 65 entries.
The weight matrix has 4,225 entries. To get the weight gradient, put
the 65 derivatives into row 58 and leave the other rows at zero.

With all weights initialized to zero, each candidate has probability
$1/65$. We can predict the three numerical slopes from the formula.

| Weight changed | Derivative | Reason |
| --- | ---: | --- |
| `W[58, 46]` for `th` | $1/65-1$ | The target affects both terms of the loss. |
| `W[58, 43]` for `te` | $1/65$ | A competitor affects only the denominator. |
| `W[46, 43]` for `he` | $0$ | The input lookup never reads row 46. |

The pair `he` names the weight we change. The prediction being scored
is still `t → h`. The target `h` selects **column 46 within row 58**.
Changing row 46 leaves the entire forward pass unchanged.

## Compare the two methods in NumPy

Run this example from the project root after downloading Tiny Shakespeare.

```py
from pathlib import Path

import numpy as np

from mini_transformer.functional import cross_entropy, softmax
from mini_transformer.tokenizer import Tokenizer

text = Path("data/shakespeare.txt").read_text(encoding="utf-8")
tokenizer = Tokenizer(text)
V = len(tokenizer.vocab)
W = np.zeros((V, V))
x = tokenizer.encode("t")
y = tokenizer.encode("h")

# Analytical gradient for the one row selected by the input.
current, target = x[0], y[0]
grad_W = np.zeros_like(W)
grad_W[current] = softmax(W[current])
grad_W[current, target] -= 1  # Subtract the 1 in the one-hot target.

# Numerical slopes for the same prediction at the same starting weights.
loss = cross_entropy(W[x], y)
step = 1e-5
for pair in ("th", "te", "he"):
    i, j = tokenizer.encode(pair)
    changed = W.copy()
    changed[i, j] += step
    numerical = (cross_entropy(changed[x], y) - loss) / step
    print(pair, f"{grad_W[i, j]:+.6f}", f"{numerical:+.6f}")
```

```text
   Analytical  Numerical
th -0.984615  -0.984615
te +0.015385  +0.015385
he +0.000000  +0.000000
```

The finite difference approximates the derivative using a small step.
Agreement to six decimal places tells us the formula matches the observed
change in loss for these weights.

This check has a blind spot. With `W` at zero, every row gives the same
prediction, so reading the wrong row with `softmax(W[target])` would also
pass. [The next note](10-batched-gradients.md) repeats the check with
random weights.

The formula $p-q$ assumes one prediction and a natural logarithm, as in
`cross_entropy`. Measuring the loss in bits scales its gradient by
$1/\ln 2$. Averaging the loss over $N$ predictions scales each
prediction's contribution by $1/N$.

## Using the gradient to reduce the loss

The gradient points in the direction of steepest local increase in loss.
To reduce the loss, take a small step in the opposite direction. The
learning rate $\eta$ controls the size of that step.

$$
W_{\text{new}} = W - \eta \nabla_W L
$$

Continuing the `t → h` example above, take one step with the gradient we
just checked.

```py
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
