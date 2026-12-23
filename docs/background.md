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
the corpus. This is called teacher forcing. We compare each position's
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

Run `uv run mini-transformer` from the project root to generate 300
characters. The prompt ends in a newline, so the first draw uses the
newline row. The rest of the prompt appears in the output but has no
influence on that draw.
