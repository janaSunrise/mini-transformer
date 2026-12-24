import numpy as np


class BigramModel:
    """Estimate next-token probabilities from adjacent pairs in a token stream.

    The default alpha=0 uses observed frequencies. Set alpha=1 for Laplace
    smoothing. The counts array always contains the original observations.
    """

    def __init__(self, tokens: np.ndarray, vocab_size: int, *, alpha: float = 0.0):
        if not 1 <= vocab_size <= 256:
            raise ValueError("A uint8 vocabulary must have 1 to 256 tokens")
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and nonnegative")
        self.vocab_size = vocab_size
        self._validate_tokens(tokens)
        if len(tokens) < 2:
            raise ValueError("Training requires at least one token pair")

        self.counts = np.zeros((vocab_size, vocab_size), dtype=np.int32)
        np.add.at(self.counts, (tokens[:-1], tokens[1:]), 1)

        adjusted = self.counts + alpha
        # Each of the V columns adds alpha, so row i sums to N_i + alpha * V.
        totals = adjusted.sum(axis=1, keepdims=True)

        # With alpha=0 an unobserved context keeps its uniform distribution.
        self.probs = np.full(self.counts.shape, 1 / vocab_size)
        np.divide(adjusted, totals, out=self.probs, where=totals > 0)

    def bits_per_character(self, tokens: np.ndarray) -> float:
        """Return cross-entropy in bits, including infinite loss for impossible pairs."""
        self._validate_tokens(tokens)
        if len(tokens) < 2:
            raise ValueError("Scoring requires at least one token pair")
        target_probs = self.probs[tokens[:-1], tokens[1:]]

        if np.any(target_probs == 0):
            return float("inf")
        return float(-np.log2(target_probs).mean())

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
