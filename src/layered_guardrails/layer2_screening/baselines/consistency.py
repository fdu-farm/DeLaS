"""Semantic entropy with length-normalized sampled-answer probabilities."""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


class EntailmentClusterer:
    """Group answers by bidirectional entailment against each cluster representative."""

    def __init__(self, model_name: str, device: str):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval().to(device)
        self.device = device
        labels = {str(label).lower(): int(index) for index, label in self.model.config.id2label.items()}
        if "entailment" not in labels:
            raise ValueError("The NLI model must expose an explicit entailment label in id2label")
        self.entailment_id = labels["entailment"]

    def equivalent(self, first: str, second: str) -> bool:
        import torch

        with torch.inference_mode():
            inputs = self.tokenizer(
                [first, second], [second, first], padding=True,
                return_tensors="pt", truncation=True,
            ).to(self.device)
            predictions = self.model(**inputs).logits.argmax(dim=-1)
            return bool((predictions == self.entailment_id).all().item())

    def cluster(self, question: str, responses: list[str]) -> list[int]:
        representatives, labels = [], []
        for response in responses:
            text = f"{question} {response}"
            for index, representative in enumerate(representatives):
                if self.equivalent(representative, text):
                    labels.append(index)
                    break
            else:
                labels.append(len(representatives))
                representatives.append(text)
        return labels


def semantic_entropy(token_log_probability_sequences, semantic_ids):
    """Normalize geometric-mean answer probabilities, sum by cluster, then take entropy."""
    if not len(token_log_probability_sequences) or len(token_log_probability_sequences) != len(semantic_ids):
        raise ValueError("Each sampled answer requires token log probabilities and a cluster ID")
    sequences = [np.asarray(values, dtype=float) for values in token_log_probability_sequences]
    if any(values.ndim != 1 or not values.size or not np.isfinite(values).all() for values in sequences):
        raise ValueError("Token log probabilities must be finite, non-empty vectors")
    answer_logs = np.array([values.mean() for values in sequences])
    answer_logs -= logsumexp(answer_logs)
    ids = np.asarray(semantic_ids)
    cluster_logs = np.array([logsumexp(answer_logs[ids == label]) for label in np.unique(ids)])
    return float(-np.sum(np.exp(cluster_logs) * cluster_logs))
