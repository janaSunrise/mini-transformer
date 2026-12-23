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
