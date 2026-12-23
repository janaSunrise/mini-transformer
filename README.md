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

This learns character pairs from the first 90% of the corpus and generates
300 characters after `First Citizen:` and a newline. A fixed seed makes the
sample reproducible. See [how the model learns](docs/background.md#bigram-language-model).
