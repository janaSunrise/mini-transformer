import argparse
from pathlib import Path

import numpy as np

from .bigram import BigramModel
from .data import split_data
from .tokenizer import Tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train, score and sample a character bigram model."
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.0,
        help="Count added to each pair (default 0, use 1 for Laplace smoothing)",
    )
    args = parser.parse_args()
    if not np.isfinite(args.alpha) or args.alpha < 0:
        parser.error("--alpha must be finite and nonnegative")

    text = Path("data/shakespeare.txt").read_text(encoding="utf-8")
    tokenizer = Tokenizer(text)
    train, val = split_data(tokenizer.encode(text))
    model = BigramModel(train, len(tokenizer.vocab), alpha=args.alpha)

    print(f"Training loss:   {model.bits_per_character(train):.4f} BPC")
    print(f"Validation loss: {model.bits_per_character(val):.4f} BPC\n")

    prompt = tokenizer.encode("First Citizen:\n")
    tokens = model.generate(prompt, num_tokens=300, rng=np.random.default_rng(42))
    print(tokenizer.decode(tokens))
