# Laplace smoothing

**Smoothing changes the probabilities. Cross-entropy scores them.** We
can compare two versions of the bigram model by fitting both to the
same training text and scoring both on the same validation pairs.

## Empty rows and missing pairs

Consider a vocabulary of four tokens. The sequence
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

## Adding one to every count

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

## What does alpha control?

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

## Following the NumPy implementation

```py
import numpy as np

tokens = np.array([1, 2, 1, 1, 3])
vocab_size = 4
alpha = 1
counts = np.zeros((vocab_size, vocab_size), dtype=np.int32)
np.add.at(counts, (tokens[:-1], tokens[1:]), 1)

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

## Comparing both models on Tiny Shakespeare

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
Validation accuracy therefore stays the same, even though the validation
cross-entropy changes substantially. The command above only prints losses,
so measure accuracy separately.

```py
from pathlib import Path

from mini_transformer.bigram import BigramModel
from mini_transformer.data import split_data
from mini_transformer.tokenizer import Tokenizer

text = Path("data/shakespeare.txt").read_text(encoding="utf-8")
tokenizer = Tokenizer(text)
train, val = split_data(tokenizer.encode(text))

for alpha in (0, 1):
    model = BigramModel(train, len(tokenizer.vocab), alpha=alpha)
    guesses = model.probs.argmax(axis=1)  # Most likely successor in each row
    accuracy = (guesses[val[:-1]] == val[1:]).mean()
    print(alpha, f"{accuracy:.2%}")  # 26.98% for both
```
