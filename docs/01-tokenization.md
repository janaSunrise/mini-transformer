# Tokenization and next-character prediction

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

```py
from pathlib import Path

from mini_transformer.tokenizer import Tokenizer

text = Path("data/shakespeare.txt").read_text(encoding="utf-8")
tokenizer = Tokenizer(text)
print(tokenizer.encode("First"))  # [18 47 56 57 58]
print(tokenizer.decode(tokenizer.encode(text)) == text)  # True
```

An ID selects a row in the embedding matrix. Nearby IDs carry no inherent
similarity. The model learns a vector for each character during training.
Inference must use the same vocabulary order or the IDs will select the
wrong rows.
