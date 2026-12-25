import numpy as np


def _shift_logits(logits: np.ndarray) -> np.ndarray:
    # Subtract in floating point so unsigned integers cannot wrap around.
    scores = logits.astype(np.result_type(logits.dtype, np.float32), copy=False)
    return scores - scores.max(axis=-1, keepdims=True)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Convert scores along the last axis into probabilities."""
    weights = np.exp(_shift_logits(logits))

    # p_i = w_i / Σ_j w_j
    # For (B, T, V) weights, the sum has shape (B, T, 1), so each
    # of the B × T predictions gets its own denominator.
    return weights / weights.sum(axis=-1, keepdims=True)


def cross_entropy(logits: np.ndarray, targets: np.ndarray) -> float:
    """Mean loss in nats for logits of shape (..., V) and target IDs of shape (...,)."""
    if targets.shape != logits.shape[:-1] or targets.size == 0:
        raise ValueError("Expected one target ID per prediction")
    if not np.issubdtype(targets.dtype, np.integer):
        raise TypeError("Target IDs must be integers")
    if targets.min() < 0 or targets.max() >= logits.shape[-1]:
        raise ValueError("Target ID outside the vocabulary")

    # For shifted scores s and target y, p_y = exp(s_y) / Σ_j exp(s_j).
    # Taking logs gives -ln(p_y) = ln(Σ_j exp(s_j)) - s_y.
    # This avoids rounding a tiny p_y to zero before taking its logarithm.
    shifted = _shift_logits(logits)
    log_totals = np.log(np.exp(shifted).sum(axis=-1, keepdims=True))

    # Gather s_y at each position. For a batch, both terms now have shape
    # (B, T, 1), so the mean below averages one loss per target character.
    target_scores = np.take_along_axis(shifted, targets[..., None], axis=-1)
    return float((log_totals - target_scores).mean())
