# Background

We're building a character-level transformer from scratch in NumPy.

## Next-character prediction

At each position, the model assigns a probability to every possible next
character. Training pairs each prefix with the character that follows it.

For example, the word `First` gives four predictions in one sequence.

```text
Input:     F  i  r  s
Target:    i  r  s  t
```

### Why predict at every position?

Given `Firs`, the next character in the corpus is `t`. We could train on
that prediction alone. But we also know what follows each shorter prefix
of `Firs`, so we can train on all four predictions in one forward pass.

During training, each position receives the actual preceding text from
the corpus. This is called **teacher forcing**. We compare each position's
predicted distribution with its target and average the losses across the
batch. With a context length of `T`, the prediction for token `T + 1` is the
last of those `T` predictions.

During generation, we already have `Firs`. We use the distribution at
the last position to sample one new character, append it, and repeat. The
model might sample `t` or choose a different continuation.

### Causal masking

The model processes all of `Firs` at once during training. That puts three
of the answers (`i`, `r`, and `s`) in the input itself. Without a restriction
on attention, the model could learn to copy the character one position ahead.

A **causal mask** lets each position attend only to itself and earlier
positions. Read across each row to see which input characters are visible
when predicting the target.

| Visible prefix | Target | `F` | `i` | `r` | `s` |
| --- | --- | :---: | :---: | :---: | :---: |
| `F` | `i` | ✓ | ✗ | ✗ | ✗ |
| `Fi` | `r` | ✓ | ✓ | ✗ | ✗ |
| `Fir` | `s` | ✓ | ✓ | ✓ | ✗ |
| `Firs` | `t` | ✓ | ✓ | ✓ | ✓ |

In the second row, the model uses `F` and `i` to predict `r`. Although `r`
is in the input, the mask blocks access to it from this row. In the next
row, `r` becomes part of the context for predicting `s`.

## Character tokenization

[Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)
contains **1,115,394 characters** and **65 distinct characters**. We preserve
case, punctuation, spaces, and line breaks so the original dialogue and
speaker labels survive a round trip through the tokenizer.

Each character gets its index in `sorted(set(text))`. Sorting makes the
mapping deterministic. The newline gets ID `0`, the space gets `1`, and
`First` becomes `[18, 47, 56, 57, 58]`.

- `stoi` maps each character to its integer ID.
- `itos` maps each ID back to the corresponding character.
- `decode(encode(text)) == text` must hold for the entire corpus.

An ID selects a row in the embedding matrix. Nearby IDs carry no inherent
similarity. The model learns a vector for each character during training.
Inference must use the same vocabulary order or the IDs will select the
wrong rows.

## Training and validation

Split the token stream before sampling windows. Neighboring windows can
share almost all their characters, so splitting them afterward could put
nearly identical examples in both sets.

With a 90/10 split, the first 1,003,854 tokens are used to update the model's
weights. The remaining 111,540 tokens measure how well it predicts held-out
text. Both sets use the same character IDs.

## Context windows and batches

For a context length of `T`, take `T + 1` consecutive tokens from one split.
The first `T` tokens are the input and the last `T` are the targets. The extra
token supplies the target for the final input position.

A batch stacks `B` such windows. Inputs and targets each have shape `(B, T)`,
giving `B × T` next-character predictions. Sample starting positions at random
while keeping the characters within each window in order.

### NumPy indexing

`starts[:, None]` inserts a length-one axis, changing `(B,)` to `(B, 1)`.
Adding `np.arange(T + 1)` uses broadcasting to build a grid of positions
with shape `(B, T + 1)`. Each row starts at its sampled position
and advances one character at a time.

Indexing a one-dimensional token array with that grid returns the token IDs
in the same shape. This is integer array indexing. From the resulting
`windows`, take `windows[:, :-1]` for inputs and `windows[:, 1:]` for targets.

### A batch from Tiny Shakespeare

The corpus opens with `First Citizen`. For a batch of two sequences with
context length four, choose the starts of the two words. The space at
position 5 puts the `C` at position 6.

```py
T = 4
starts = np.array([0, 6])
indices = starts[:, None] + np.arange(T + 1)
windows = data[indices]  # data is the one-dimensional array of token IDs
```

`indices` tells us **where to look** in the corpus. `windows` tells us
**which characters we found**, encoded as token IDs.

| Positions in the corpus | Token IDs | Text |
| --- | --- | --- |
| `[0, 1, 2, 3, 4]` | `[18, 47, 56, 57, 58]` | `First` |
| `[6, 7, 8, 9, 10]` | `[15, 47, 58, 47, 64]` | `Citiz` |

The two occurrences of `i` in `Citiz` occupy positions 7 and 9. Both have
token ID 47.

```py
x = windows[:, :-1]  # Drop the last character of each row
y = windows[:, 1:]   # Drop the first character of each row
```

Decoding the rows shows how each target shifts one character ahead.

| Window | Input `x` | Target `y` |
| --- | --- | --- |
| `First` | `Firs` | `irst` |
| `Citiz` | `Citi` | `itiz` |

Both arrays have shape `(2, 4)`, giving eight next-character predictions.

## Bigram language model

A bigram is a pair of consecutive tokens. The word `First` contains four
overlapping bigrams. We can read them straight down the columns of the
input and target arrays we built earlier.

```text
Current    F    i    r    s
Next       i    r    s    t
Pair       Fi   ir   rs   st
```

### How much context does it use?

The pair contains two characters, but one of them is the target. The
model sees only **one character of context**. To predict what comes after
`First`, it asks what usually follows `t`. It uses the same probability
distribution after `act` and `night`, since they also end in `t`.

$$
P(x_t \mid x_1, \ldots, x_{t-1}) \approx P(x_t \mid x_{t-1})
$$

The left side uses the entire prefix. The bigram model approximates it
using only the most recent token on the right.

### How does it learn?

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

### Representing the counts in NumPy

We repeat the same process for every character. With 65 possible current
characters and 65 possible next characters, we need a `65 × 65` matrix.
Each row represents the current character and each column represents a
possible successor.

```py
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
np.add.at(counts, (x, y), 1)
```

Each `x[i]` selects a row and `y[i]` selects a column. The important part
is how repeated indices behave. In `thth`, the pair `th` occurs twice.
`np.add.at` increments its cell twice. With a fresh zero matrix,
`counts[x, y] += 1` would update a temporary copy and write the same
incremented value back twice, leaving the count at one.

### From counts to conditional probability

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

### Generating text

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

## Measuring predictions with cross-entropy

In `First Citizen`, the character after the first `t` is a space. Our
bigram model assigns 34.10% to `h` and 24.64% to a space. Its most
likely guess is wrong. Would a model that assigned just 0.1% to the
space deserve the same score?

**Accuracy** counts both guesses as wrong. **Loss** lets us measure
how much probability each model assigned to the character that actually
appeared. During evaluation we look up that probability directly. We
don't need to sample a character.

### What should a loss function do?

Let $p$ be the probability assigned to the character that actually appears.
For our next-character predictions, we want a loss with three properties.

- Giving the correct character more probability should lower the loss.
- Giving it probability 1 should produce zero loss.
- Giving it a probability close to zero should carry a large penalty.

The negative logarithm has all three properties. In particular, the
penalty grows without bound as $p$ approaches zero.

### Scoring one prediction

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

### Why use a logarithm?

To score the continuation `he` after `t`, the bigram model multiplies
the probability of `h` after `t` by the probability of `e` after `h`.
For long passages, multiplying many small probabilities can produce a
number too small for the computer to represent. Logarithms turn the
product into a sum, so we can add the individual losses instead.

$$
-\log_2(p_1 p_2) = -\log_2(p_1) - \log_2(p_2)
$$

### Why not use `1 - p`?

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

### Scoring a sequence

Given the initial `F` in `First`, we have four predictions to score.

| Current | Target | Probability of target | Loss in bits |
| --- | --- | ---: | ---: |
| `F` | `i` | 17.21% | 2.54 |
| `i` | `r` | 5.83% | 4.10 |
| `r` | `s` | 5.52% | 4.18 |
| `s` | `t` | 13.55% | 2.88 |

### Cross-entropy loss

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

### How good is our model?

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

### What happens on unseen text?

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

## Laplace smoothing

**Smoothing changes the probabilities. Cross-entropy scores them.** We
can compare two versions of the bigram model by fitting both to the
same training text and scoring both on the same validation pairs.

### Empty rows and missing pairs

Consider the four-token vocabulary from the NumPy example. The sequence
`[1, 2, 1, 1, 3]` gives us four transitions, `1 → 2`, `2 → 1`, `1 → 1`
and `1 → 3`. The table below lists successors in the order `[0, 1, 2, 3]`.

| Current token | Observed counts | Probabilities without smoothing |
| --- | --- | --- |
| 0 | `[0, 0, 0, 0]` | `[1/4, 1/4, 1/4, 1/4]` |
| 1 | `[0, 1, 1, 1]` | `[0, 1/3, 1/3, 1/3]` |
| 2 | `[0, 1, 0, 0]` | `[0, 1, 0, 0]` |
| 3 | `[0, 0, 0, 0]` | `[1/4, 1/4, 1/4, 1/4]` |

Token 3 occurs only at the end, so it has no observed successor. Its
row stays uniform because `where=totals > 0` skips the entire row.
Token 1 has three successors, so its row does get divided by 3. The
zero in column 0 survives that division. If validation contains `1 → 0`,
the model assigns it zero probability and the loss becomes infinite.

### Adding one to every count

Laplace smoothing adds one imaginary observation, called a *pseudocount*,
to **each possible successor** before normalizing. For token 1 this gives

```text
Successor                 0    1    2    3
Observed counts           0    1    1    1     total 3
Add one per successor    +1   +1   +1   +1
Adjusted counts           1    2    2    2     total 7
Probabilities            1/7  2/7  2/7  2/7
```

Adding one to four cells increases the denominator by four. The new
probabilities still sum to 1. The previously unseen `1 → 0` now costs
$-\log_2(1/7) \approx 2.807$ bits. Each observed successor gives up a
little probability, dropping from $1/3$ to $2/7$.

### What does alpha control?

We can add any nonnegative amount $\alpha$ to each cell. If $C_{ij}$
counts the times token $j$ follows token $i$, $N_i$ is the sum of row
$i$, and $V$ is the vocabulary size, the new estimate is

$$
P_\alpha(j \mid i) = \frac{C_{ij} + \alpha}{N_i + \alpha V}.
$$

- `alpha=0` keeps the original frequencies. An empty row uses the uniform
  fallback because the denominator would otherwise be zero.
- `alpha=1` is Laplace smoothing, also called add-one smoothing.
- A fractional value such as `alpha=0.1` adds less weight to each possible
  successor. As alpha grows, the row moves closer to a uniform distribution.

The same alpha has a larger effect on a row with only three observations
than on a row with thousands. The added counts are equal in both cases,
but they make up a larger fraction of the smaller row's new total.

### Following the NumPy implementation

```py
adjusted = counts + alpha
totals = adjusted.sum(axis=1, keepdims=True)
probs = np.full(counts.shape, 1 / vocab_size)
np.divide(adjusted, totals, out=probs, where=totals > 0)
```

`adjusted` is a new array, so the model retains the real counts.
For a four-token vocabulary, `keepdims=True` produces a `(4, 1)` column
of totals. Both the division and the mask broadcast across each row.
Without it, a `(4,)` array would line up with the columns. NumPy would
accept the shapes but divide each column by a different row's total.
Check `probs.sum(axis=1)` to see that every row sums to one.

We can reproduce the single-pair loss with the project implementation.

```py
import numpy as np
from mini_transformer.bigram import BigramModel

tokens = np.array([1, 2, 1, 1, 3])
pair = np.array([1, 0])
for alpha in (0, 1):
    model = BigramModel(tokens, vocab_size=4, alpha=alpha)
    print(model.counts[1], model.probs[1])
    print(model.bits_per_character(pair))  # inf, then 2.807354...
```

`bits_per_character` uses the same cross-entropy calculation in both
cases. If any observed pair has probability zero, it returns infinity
explicitly so that we never need to evaluate `np.log2(0)`.

### Comparing both models on Tiny Shakespeare

```sh
uv run mini-transformer
uv run mini-transformer --alpha 1
```

| Model | Training BPC | Validation BPC | Validation pairs given zero probability |
| --- | ---: | ---: | ---: |
| Original (`alpha=0`) | 3.5374 | ∞ | 187 |
| Laplace (`alpha=1`) | 3.5412 | 3.5806 | 0 |

Take the `z!` in `buzz!`. Of the 320 training pairs starting with `z`,
none ends with `!`. Adding one count for each of the 65
possible successors gives `!` probability $1/(320 + 65) = 1/385$ after
`z`. That prediction now costs about 8.59 bits.

Training loss rises slightly because smoothing reserves probability for
events absent from the training text. The most likely character in each
row stays the same because we add the same amount to every cell.
Validation accuracy stays at 26.98% in both runs, even though the
validation cross-entropy changes substantially.

## From counts to logits

Our bigram model gets a distribution by dividing a row of counts by its
sum. The counts come from the corpus. How could we represent the same
distribution with numbers that a neural network can adjust freely?

Give each possible next character a score. These raw scores are called
**logits**. A higher score means a stronger preference. Scores can be
negative, and their sum has no special meaning. For example, dividing
`[2, 1, 0, -1]` by its sum gives `[1, 0.5, 0, -0.5]`. We can't sample from
that because a probability can't be negative.

### Softmax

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

### Preventing overflow in softmax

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

### Recovering our bigram probabilities

Recall the adjusted counts `[1, 2, 2, 2]` after Laplace smoothing.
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

### Cross-entropy directly from logits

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
in nats**. Our earlier `bits_per_character` uses base 2. For character
predictions we convert between the units with

$$
\text{BPC} = \frac{\text{mean loss in nats}}{\ln 2}.
$$

### Applying softmax to a Shakespeare batch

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

## Derivatives and partial derivatives

### How much does the output change?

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

### Changing one variable at a time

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

### Which scores affect a prediction?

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

### The gradient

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

### Where do those numbers come from?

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

### Using the gradient to reduce the loss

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
