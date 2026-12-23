# Mini Transformer

A character-level transformer in NumPy. The goal is to fit the trained model in under 2,000 bytes.

## Setup

```sh
uv sync --locked
uv run scripts/download.py
```

The download script verifies the SHA-256 checksum of [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) and saves it to `data/shakespeare.txt`.
