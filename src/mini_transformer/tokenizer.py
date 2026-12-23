import numpy as np


class Tokenizer:
    def __init__(self, text: str):
        self.vocab = sorted(set(text))
        if len(self.vocab) > 256:
            raise ValueError("A uint8 vocabulary supports at most 256 characters")

        self.stoi = {char: i for i, char in enumerate(self.vocab)}
        self.itos = dict(enumerate(self.vocab))

    def encode(self, text: str) -> np.ndarray:
        ids = (self.stoi[char] for char in text)
        return np.fromiter(ids, dtype=np.uint8, count=len(text))

    def decode(self, tokens: np.ndarray) -> str:
        return "".join(self.itos[token] for token in tokens)
