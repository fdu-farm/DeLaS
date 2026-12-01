from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

from layered_guardrails.layer2_screening.baselines import run
from layered_guardrails.layer2_screening.baselines.consistency import EntailmentClusterer, semantic_entropy
from layered_guardrails.layer2_screening.baselines.logits import average_probability, token_log_probabilities


class BaselineTests(unittest.TestCase):
    def test_actual_sampled_tokens_and_logit_shift_invariance(self):
        logits = np.log([[0.9, 0.1], [0.8, 0.2]])
        tokens = [1, 0]
        self.assertAlmostEqual(average_probability(logits, tokens), 0.45)
        expected = np.log([0.1, 0.8])
        np.testing.assert_allclose(token_log_probabilities(logits, tokens), expected)
        np.testing.assert_allclose(token_log_probabilities(logits + 1000, tokens), expected)
        with self.assertRaises(ValueError):
            token_log_probabilities(logits, [1])

    def test_semantic_entropy_cluster_mass_and_length_normalization(self):
        self.assertAlmostEqual(semantic_entropy([np.log([.5]), np.log([.5, .5])], [0, 1]), np.log(2))
        self.assertAlmostEqual(semantic_entropy([np.log([.5]), np.log([.5])], [0, 0]), 0)
        sequences = [np.log([.2]), np.log([.3]), np.log([.5])]
        self.assertAlmostEqual(semantic_entropy(sequences, [0, 0, 1]), np.log(2))
        with self.assertRaises(ValueError):
            semantic_entropy([], [])

    def test_representative_clustering(self):
        clusterer = EntailmentClusterer.__new__(EntailmentClusterer)
        clusterer.equivalent = lambda first, second: first == second
        self.assertEqual(clusterer.cluster("q", ["yes", "no", "yes"]), [0, 1, 0])

    def test_baseline_cli_reads_token_ids_and_writes_two_measures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            generation = root / "generation"
            (generation / "logits").mkdir(parents=True)
            (generation / "sampled_logits").mkdir()
            pd.DataFrame([{"sample_id": "001", "split": "test", "question": "q"}]).to_csv(
                generation / "responses_and_features.csv", index=False)
            (generation / "sampled_responses.jsonl").write_text("\n".join(
                json.dumps({"sample_id": "001", "sample_index": i, "response": response})
                for i, response in enumerate(["yes", "no"])))
            logits = np.log([[.8, .2]])
            np.savez(generation / "logits/001.npz", logits=logits, token_ids=[1])
            np.savez(generation / "sampled_logits/001.npz",
                     logits_0=logits, token_ids_0=[0], logits_1=logits, token_ids_1=[1])
            config = root / "config.yaml"
            config.write_text(yaml.safe_dump({
                "paths": {"output_root": str(root)}, "device": "cpu",
                "screening": {"entailment_model": "test-model"},
            }))
            with patch.object(sys, "argv", ["baselines", "--config", str(config)]):
                with patch.object(run, "EntailmentClusterer") as clusterer:
                    clusterer.return_value.cluster.return_value = [0, 1]
                    run.main()
            result = pd.read_csv(root / "screening/baseline_scores.csv", dtype={"sample_id": str})
            self.assertEqual(set(result.columns), {"sample_id", "split", "AvgProb", "SEnt"})
            self.assertEqual(result.iloc[0].sample_id, "001")
            self.assertAlmostEqual(result.iloc[0].AvgProb, .2)
            self.assertAlmostEqual(result.iloc[0].SEnt, -(.8 * np.log(.8) + .2 * np.log(.2)))


if __name__ == "__main__":
    unittest.main()
