import numpy as np


def split_data(
    tokens: np.ndarray,
    train_ratio: float = 0.9,
) -> tuple[np.ndarray, np.ndarray]:
    """Split a token stream into contiguous training and validation sets."""
    if tokens.ndim != 1:
        raise ValueError("tokens must be one-dimensional")
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1, exclusive")

    split = int(len(tokens) * train_ratio)
    if split == 0:
        raise ValueError("Too few tokens for a nonempty training split")
    return tokens[:split], tokens[split:]


def get_batch(
    data: np.ndarray,
    batch_size: int,
    context_length: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample inputs and next-token targets of shape (batch_size, context_length)."""
    if data.ndim != 1:
        raise ValueError("data must be one-dimensional")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not 1 <= context_length < len(data):
        raise ValueError("context_length must be positive and shorter than the data")

    starts = rng.integers(0, len(data) - context_length, size=batch_size)
    indices = starts[:, None] + np.arange(context_length + 1)
    windows = data[indices]
    return windows[:, :-1], windows[:, 1:]
