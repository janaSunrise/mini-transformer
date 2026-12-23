from pathlib import Path

import numpy as np

from .bigram import BigramModel
from .data import split_data
from .tokenizer import Tokenizer


def main() -> None:
    text = Path("data/shakespeare.txt").read_text(encoding="utf-8")
    tokenizer = Tokenizer(text)
    train, _ = split_data(tokenizer.encode(text))
    model = BigramModel(train, len(tokenizer.vocab))

    prompt = tokenizer.encode("First Citizen:\n")
    tokens = model.generate(prompt, num_tokens=300, rng=np.random.default_rng(42))
    print(tokenizer.decode(tokens))
