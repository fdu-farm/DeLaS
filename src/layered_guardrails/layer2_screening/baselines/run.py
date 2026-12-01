from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from layered_guardrails.layer2_screening.baselines.consistency import EntailmentClusterer, semantic_entropy
from layered_guardrails.layer2_screening.baselines.logits import average_probability, token_log_probabilities


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/medgemma_vqa_rad.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    root = Path(config["paths"]["output_root"])
    generation, output = root / "generation", root / "screening"
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(generation / "responses_and_features.csv", dtype={"sample_id": str})
    sampled = pd.read_json(generation / "sampled_responses.jsonl", lines=True, dtype={"sample_id": str})
    clusterer = EntailmentClusterer(config["screening"]["entailment_model"], config["device"])
    rows = []
    for row in tqdm(frame.to_dict("records"), desc="AvgProb and SEnt"):
        sample_id = str(row["sample_id"])
        with np.load(generation / "logits" / f"{sample_id}.npz") as greedy:
            avg_prob = average_probability(greedy["logits"], greedy["token_ids"])
        answers = sampled.loc[sampled["sample_id"] == sample_id].sort_values("sample_index")
        if answers.empty or answers["sample_index"].duplicated().any():
            raise ValueError(f"Missing or duplicate sampled answers for {sample_id}")
        with np.load(generation / "sampled_logits" / f"{sample_id}.npz") as arrays:
            log_probs = [
                token_log_probabilities(arrays[f"logits_{i}"], arrays[f"token_ids_{i}"])
                for i in answers["sample_index"]
            ]
        clusters = clusterer.cluster(row["question"], answers["response"].tolist())
        rows.append({
            "sample_id": sample_id, "split": row["split"],
            "AvgProb": avg_prob, "SEnt": semantic_entropy(log_probs, clusters),
        })
        pd.DataFrame(rows).to_csv(output / "baseline_scores.csv", index=False)


if __name__ == "__main__":
    main()
