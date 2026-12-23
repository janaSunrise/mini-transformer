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

When predicting `r`, the model can use only `Fi`. A causal mask keeps later
characters hidden during training. During generation, we sample a character
from the predicted distribution, append it to the input, and repeat.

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
