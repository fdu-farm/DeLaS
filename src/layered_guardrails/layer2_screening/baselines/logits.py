"""Token probabilities for AvgProb and semantic entropy."""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def token_log_probabilities(logits, token_ids):
    logits = np.asarray(logits, dtype=np.float64)
    token_ids = np.asarray(token_ids, dtype=int)
    if logits.ndim != 2 or token_ids.ndim != 1 or len(logits) != len(token_ids):
        raise ValueError("Logits and token IDs must have matching non-empty sequence lengths")
    if not len(token_ids) or not np.isfinite(logits).all():
        raise ValueError("Expected non-empty, finite raw model logits")
    if ((token_ids < 0) | (token_ids >= logits.shape[1])).any():
        raise ValueError("Token IDs are outside the vocabulary")
    return logits[np.arange(len(token_ids)), token_ids] - logsumexp(logits, axis=-1)


def average_probability(logits, token_ids):
    return float(np.exp(token_log_probabilities(logits, token_ids)).mean())
