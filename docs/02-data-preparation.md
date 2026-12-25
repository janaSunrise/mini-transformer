# Preparing training and validation data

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
from pathlib import Path

import numpy as np

from mini_transformer.data import split_data
from mini_transformer.tokenizer import Tokenizer

text = Path("data/shakespeare.txt").read_text(encoding="utf-8")
tokenizer = Tokenizer(text)
data, _ = split_data(tokenizer.encode(text))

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
