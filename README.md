# Mini Transformer

A character-level transformer in NumPy. The goal is to fit the trained model in under 2,000 bytes.

## Setup

```sh
uv sync --locked
uv run scripts/download.py
```

The download script verifies the SHA-256 checksum of [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) and saves it to `data/shakespeare.txt`.

## Run the bigram baseline

```sh
uv run mini-transformer
```

The bigram model learns from the first 90% of the corpus and reports
training and validation loss in bits per character (BPC). It then generates
300 characters after `First Citizen:` and a newline. A fixed seed makes
the sample reproducible.

The default model assigns zero probability to some pairs in the validation
text, so its validation loss is infinite. Run the same comparison with
Laplace smoothing enabled.

```sh
uv run mini-transformer --alpha 1
```

## Notes

The numbered files in `docs/` follow the learning order. Each topic has
its own examples that you can run from the project root after setup.
