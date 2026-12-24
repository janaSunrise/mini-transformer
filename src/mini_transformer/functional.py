import numpy as np


def _shift_logits(logits: np.ndarray) -> np.ndarray:
    # Subtract in floating point so unsigned integers cannot wrap around.
    scores = logits.astype(np.result_type(logits.dtype, np.float32), copy=False)
    return scores - scores.max(axis=-1, keepdims=True)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Convert scores along the last axis into probabilities."""
    weights = np.exp(_shift_logits(logits))
    return weights / weights.sum(axis=-1, keepdims=True)


def cross_entropy(logits: np.ndarray, targets: np.ndarray) -> float:
    """Mean loss in nats for logits of shape (..., V) and target IDs of shape (...,)."""
    if targets.shape != logits.shape[:-1] or targets.size == 0:
        raise ValueError("Expected one target ID per prediction")
    if not np.issubdtype(targets.dtype, np.integer):
        raise TypeError("Target IDs must be integers")
    if targets.min() < 0 or targets.max() >= logits.shape[-1]:
        raise ValueError("Target ID outside the vocabulary")

    # Compute -log(p) directly so a tiny probability cannot round to zero first.
    shifted = _shift_logits(logits)
    log_totals = np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    target_scores = np.take_along_axis(shifted, targets[..., None], axis=-1)
    return float((log_totals - target_scores).mean())
