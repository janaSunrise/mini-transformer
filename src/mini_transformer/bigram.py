import numpy as np


class BigramModel:
    """Estimate next-token probabilities from adjacent pairs in a token stream."""

    def __init__(self, tokens: np.ndarray, vocab_size: int):
        if not 1 <= vocab_size <= 256:
            raise ValueError("A uint8 vocabulary must have 1 to 256 tokens")
        self.vocab_size = vocab_size
        self._validate_tokens(tokens)
        if len(tokens) < 2:
            raise ValueError("Training requires at least one token pair")

        self.counts = np.zeros((vocab_size, vocab_size), dtype=np.int32)
        np.add.at(self.counts, (tokens[:-1], tokens[1:]), 1)

        # Use a uniform distribution only for rows with no observed successor.
        totals = self.counts.sum(axis=1, keepdims=True)
        self.probs = np.full(self.counts.shape, 1 / vocab_size)
        np.divide(self.counts, totals, out=self.probs, where=totals > 0)

    def generate(
        self, prompt: np.ndarray, num_tokens: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Return the prompt followed by num_tokens sampled one at a time."""
        self._validate_tokens(prompt)
        if num_tokens < 0:
            raise ValueError("num_tokens must be nonnegative")

        tokens = np.empty(len(prompt) + num_tokens, dtype=np.uint8)
        tokens[:len(prompt)] = prompt
        for i in range(len(prompt), len(tokens)):
            previous = tokens[i - 1]
            tokens[i] = rng.choice(self.vocab_size, p=self.probs[previous])
        return tokens

    def _validate_tokens(self, tokens: np.ndarray) -> None:
        if tokens.ndim != 1 or len(tokens) == 0:
            raise ValueError("Expected a nonempty token sequence")
        if not np.issubdtype(tokens.dtype, np.integer):
            raise TypeError("Token IDs must be integers")
        if tokens.min() < 0 or tokens.max() >= self.vocab_size:
            raise ValueError("Token ID outside the vocabulary")
