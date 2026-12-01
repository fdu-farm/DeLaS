from __future__ import annotations

import importlib
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

from layered_guardrails.evaluation.metrics import safe_rate
from layered_guardrails.evaluation.run import test_screening_scores as screening_metrics
from layered_guardrails.layer0_inference.generation.data import load_vqa_rad
from layered_guardrails.layer1_selection.model_selection import (
    load_candidates, select_best_model, select_per_question, summarize_predictions,
)
from layered_guardrails.layer2_screening.delas_scr import DeLaSScr
from layered_guardrails.layer3_calibration.routing import route, routing_tables
from layered_guardrails.layer4_retrospection.run import summarize_groups
from layered_guardrails.scores import CALIBRATION_METHODS, as_confidence_pair, hallucination_risk


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def frame(self):
        return pd.DataFrame({
            "sample_id": ["001", "002", "003"], "question": ["q1", "q2", "q3"],
            "answer": ["a1", "a2", "a3"], "split": ["heldout"] * 3,
            "UC": [0.4, 0.6, 0.8], "DeLaS-Cal": [0.4, 0.6, 0.8],
            "correctness_label": [0, 1, 1], "question_type": ["organ", "organ", "modality"],
        })

    def workbook(self, name, frame):
        path = self.root / f"{name}.xlsx"
        frame.to_excel(path, sheet_name="AvgProb", index=False)
        return name, str(path)

    def test_question_accuracy_uses_only_disagreements(self):
        from layered_guardrails.layer1_selection.model_selection import question_selection_summary
        predictions = pd.DataFrame({
            "sample_id": ["001", "002", "003"] * 2,
            "model": ["a"] * 3 + ["b"] * 3,
            "measure": ["AvgProb"] * 6, "calibration": ["UC"] * 6,
            "confidence": [.9, .9, .9, .1, .1, .1],
            "correctness_label": [1, 0, 0, 1, 0, 1],
        })
        selected = select_per_question(predictions)
        row = question_selection_summary(selected, predictions).iloc[0]
        self.assertEqual(row.num_questions, 3)
        self.assertEqual(row.num_disagreement_questions, 1)
        self.assertEqual(row.selected_accuracy, 0)
        single = predictions.iloc[:3]
        row = question_selection_summary(select_per_question(single), single).iloc[0]
        self.assertEqual(row.num_disagreement_questions, 0)
        self.assertTrue(np.isnan(row.selected_accuracy))
        missing = predictions.drop(columns="correctness_label")
        row = question_selection_summary(select_per_question(missing), missing).iloc[0]
        self.assertTrue(np.isnan(row.selected_accuracy))
        self.assertTrue(np.isnan(row.num_disagreement_questions))

    def test_new_validation_split_overrides_source_split(self):
        source = {"id": "001", "image": object(), "question": "q", "answer": "a", "split": "train"}
        class Train:
            def train_test_split(inner, **kwargs):
                self.assertAlmostEqual(kwargs["test_size"], 2 / 9)
                return {"train": [], "test": [source]}
        dataset_module = SimpleNamespace(load_dataset=lambda *a, **k: {"train": Train()})
        with patch.dict(sys.modules, {"datasets": dataset_module}):
            item = next(load_vqa_rad("unused", None))
        self.assertEqual(item["split"], "validation")

    def test_labeling_validates_split_and_preserves_ids(self):
        from layered_guardrails.layer0_inference.labeling.run import initialize_output
        source = self.root / "source.csv"
        output = self.root / "labels.csv"
        frame = pd.DataFrame({"sample_id": ["001"], "question": ["q"],
                              "answer": ["a"], "response": ["r"]})
        frame.to_csv(source, index=False)
        with self.assertRaisesRegex(ValueError, "missing columns.*split"):
            initialize_output(source, output)
        frame["split"] = "train"
        frame.to_csv(source, index=False)
        self.assertEqual(initialize_output(source, output).iloc[0].sample_id, "001")

    def test_score_directions(self):
        values = np.array([0.1, 0.9])
        np.testing.assert_array_equal(hallucination_risk(values, "SEnt"), values)
        np.testing.assert_allclose(as_confidence_pair(values, values, "SEnt")[0], np.exp(-values))
        for measure in ["DeLaS-Scr", "AvgProb"]:
            np.testing.assert_allclose(hallucination_risk(values, measure), 1 - values)
        with self.assertRaises(ValueError):
            hallucination_risk(values, "unknown")

    def test_routing_equal_thresholds_and_empty_acceptance(self):
        values = [0, .4, .5, .6, np.nextafter(.6, 1), 1]
        self.assertEqual(route(values, .4, .6).tolist(),
                         ["reject", "reject", "review", "review", "accept", "accept"])
        self.assertEqual(safe_rate([0, 1], [.6, .7], .6), 1.)
        self.assertTrue(np.isnan(safe_rate([1], [.6], .6)))
        with self.assertRaises(ValueError):
            route([.5], .6, .4)
        with self.assertRaises(ValueError):
            route([np.nan], .4, .6)
        samples, summary = routing_tables(self.frame(), "AvgProb", {"balanced": [.4, .6]})
        self.assertEqual(len(samples), 6)
        np.testing.assert_array_equal(summary[["reject_count", "review_count", "accept_count"]],
                                      np.ones((2, 3)))
        self.assertTrue((summary["safe_rate"] == 1).all())

    def test_screening_metrics_use_only_configured_test_split(self):
        frame = pd.DataFrame({
            "sample_id": ["a", "b", "c", "d"], "split": ["train", "validation", "heldout", "heldout"],
            "hallucination_label": [0, 1, 0, 1], "AvgProb": [0., 1., 1., 0.],
        })
        result = screening_metrics(frame, "heldout", ["AvgProb"], "hallucination_label")
        self.assertEqual(result.iloc[0]["num_samples"], 2)
        self.assertEqual(result.iloc[0]["AUROC"], 1.)
        with self.assertRaises(ValueError):
            screening_metrics(frame, "test", ["AvgProb"], "hallucination_label")

    def test_metadata_is_preserved_without_inference(self):
        source = {"id": "001", "image": object(), "question": "q", "answer": "a", "question_type": "organ"}
        dataset_module = SimpleNamespace(load_dataset=lambda *a, **k: {"heldout": [source]})
        with patch.dict(sys.modules, {"datasets": dataset_module}):
            item = next(load_vqa_rad("unused", None))
        self.assertEqual(item["question_type"], "organ")
        self.assertNotIn("modality", item)
        self.assertEqual(item["sample_id"], "001")

    def test_subgroups_and_optional_labels(self):
        result = summarize_groups(self.frame(), "AvgProb", ["question_type"])
        organ = result[(result.group_value == "organ") & (result.calibration == "UC")].iloc[0]
        self.assertEqual(organ.num_samples, 2)
        self.assertEqual(organ.estimated_accuracy, .5)
        self.assertEqual(organ.observed_accuracy, .5)
        unlabeled = self.frame().drop(columns="correctness_label")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = summarize_groups(unlabeled, "AvgProb", ["organ"])
        self.assertEqual(len(caught), 1)
        self.assertNotIn("observed_accuracy", result)

    def test_model_selection_alignment_ties_and_label_independence(self):
        a, b = self.frame(), self.frame().iloc[::-1].copy()
        for method in CALIBRATION_METHODS:
            b[method] = [.8, .9, .2]
        b["correctness_label"] = 0
        candidates = [self.workbook("a", a), self.workbook("b", b)]
        predictions = load_candidates(candidates)
        selected = select_per_question(predictions)
        rows = selected[selected.calibration == "UC"].set_index("sample_id")
        self.assertEqual(rows.loc["001", "selected_model"], "a")
        self.assertEqual(rows.loc["002", "selected_model"], "b")
        self.assertEqual(rows.loc["003", "selected_model"], "a")
        self.assertEqual(rows.loc["002", "correctness_label"], 0)
        winners = select_best_model(summarize_predictions(predictions))
        self.assertTrue((winners["model"] == "b").all())
        a = a.drop(columns="correctness_label")
        b = b.drop(columns="correctness_label")
        self.assertEqual(len(select_per_question(load_candidates([
            self.workbook("a", a), self.workbook("b", b)
        ]))), 6)

    def test_model_selection_rejects_mismatched_or_duplicate_samples(self):
        a = self.frame()
        for change in ["missing", "question", "duplicate", "answer", "split"]:
            b = a.copy()
            if change == "missing":
                b = b.iloc[:2]
            elif change == "duplicate":
                b.loc[1, "sample_id"] = "001"
            else:
                b.loc[0, change] = "different"
            with self.subTest(change=change), self.assertRaises(ValueError):
                load_candidates([self.workbook("a", a), self.workbook("b", b)])

    def test_screening_probabilities_and_serialization(self):
        rng = np.random.default_rng(42)
        hidden = rng.normal(size=(40, 4)).astype(np.float32)
        labels = (hidden[:, 0] > 0).astype(int)
        delta = np.arange(40)
        scr = DeLaSScr().fit(delta[:24], hidden[:24], labels[:24])
        values = scr.confidence(delta, hidden)
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue(((values >= 0) & (values <= 1)).all())
        np.testing.assert_allclose(values + scr.hallucination_probability(delta, hidden), 1)
        path = self.root / "delas_scr.joblib"
        scr.save(path)
        np.testing.assert_array_equal(values, DeLaSScr.load(path).confidence(delta, hidden))

    def test_all_screening_components_fit_on_train(self):
        rng = np.random.default_rng(7)
        hidden = rng.normal(size=(30, 4)).astype(np.float32)
        delta = rng.uniform(0, 3, 30)
        labels = np.tile([0, 1], 15)
        model = DeLaSScr()
        with patch.object(model.linear_probe, "fit", wraps=model.linear_probe.fit) as probe_fit, \
             patch.object(model.causal, "fit", wraps=model.causal.fit) as causal_fit, \
             patch.object(model.meta, "fit", wraps=model.meta.fit) as meta_fit:
            model.fit(delta, hidden, labels)
        for fit in (probe_fit, causal_fit, meta_fit):
            fit.assert_called_once()
            self.assertEqual(len(fit.call_args.args[0]), len(labels))
            np.testing.assert_array_equal(fit.call_args.args[1], labels)
        np.testing.assert_allclose(meta_fit.call_args.args[0], model._stack(delta, hidden))

    def test_labeling_requires_model_before_client_or_output(self):
        labeling = importlib.import_module("layered_guardrails.layer0_inference.labeling.run")
        for settings in [{}, {"model": ""}, {"model": "  "}, {"model": None}]:
            config_path = self.root / "labeling.yaml"
            config_path.write_text(yaml.safe_dump({
                "paths": {"output_root": str(self.root)}, "labeling": settings,
            }))
            with self.subTest(settings=settings):
                with patch.object(sys, "argv", ["label", "--config", str(config_path)]):
                    with patch.object(labeling, "build_client") as client:
                        with patch.object(labeling, "initialize_output") as initialize:
                            with self.assertRaisesRegex(ValueError, "labeling.model.*--model"):
                                labeling.main()
                            client.assert_not_called()
                            initialize.assert_not_called()
        self.assertFalse((self.root / "labeling").exists())

    def test_labeling_model_configuration_and_cli_override(self):
        labeling = importlib.import_module("layered_guardrails.layer0_inference.labeling.run")
        output = self.root / "labeling"
        output.mkdir()
        config_path = self.root / "labeling.yaml"
        config_path.write_text(yaml.safe_dump({
            "paths": {"output_root": str(self.root)},
            "labeling": {"model": "configured-model"},
        }))
        for extra, expected in [([], "configured-model"), (["--model", " cli-model "], "cli-model")]:
            frame = pd.DataFrame([{
                "sample_id": "001", "question": "q", "answer": "a", "response": "r",
                "correctness_label": "pending", "hallucination_label": "pending",
                "evaluator_reason": "pending",
            }])
            with self.subTest(extra=extra):
                with patch.object(sys, "argv", ["label", "--config", str(config_path), *extra]):
                    with patch.object(labeling, "build_client"):
                        with patch.object(labeling, "initialize_output", return_value=frame):
                            with patch.object(labeling, "request_label", return_value=(1, "correct")) as request:
                                labeling.main()
                                self.assertEqual(request.call_args.args[1], expected)
            self.assertEqual(frame.loc[0, "correctness_label"], 1)

    def test_screening_without_validation(self):
        for name in ["generation", "screening", "labeling"]:
            (self.root / name).mkdir()
        config = {
            "paths": {"output_root": str(self.root)},
            "screening": {"label_column": "hallucination_label",
                          "train_split": "train", "test_split": "test"},
        }
        config_path = self.root / "config.yaml"
        config_path.write_text(yaml.safe_dump(config))
        frame = pd.DataFrame({
            "sample_id": [f"{i:03}" for i in range(12)],
            "split": ["train"] * 8 + ["test"] * 4,
            "Delta": np.arange(12) / 12,
        })
        frame.to_csv(self.root / "generation/responses_and_features.csv", index=False)
        frame[["sample_id", "split"]].to_csv(self.root / "screening/baseline_scores.csv", index=False)
        labels = frame[["sample_id"]].copy()
        labels["hallucination_label"] = np.tile([0, 1], 6)
        labels.to_csv(self.root / "labeling/labels.csv", index=False)
        screen = importlib.import_module("layered_guardrails.layer2_screening.run")
        hidden = np.random.default_rng(42).normal(size=(12, 3)).astype(np.float32)
        with patch.object(screen, "_load_hidden", side_effect=lambda directory, sid: hidden[int(sid)]), \
             patch.object(sys, "argv", ["screen", "--config", str(config_path)]):
            screen.main()
            result = pd.read_csv(self.root / "screening/screening_scores.csv")
            self.assertEqual(len(result), 12)
            self.assertTrue(result["DeLaS-Scr"].between(0, 1).all())
            config["screening"]["train_split"] = "absent"
            config_path.write_text(yaml.safe_dump(config))
            with self.assertRaisesRegex(ValueError, "non-empty training"):
                screen.main()
            config["screening"]["train_split"] = "test"
            config_path.write_text(yaml.safe_dump(config))
            with self.assertRaisesRegex(ValueError, "must differ"):
                screen.main()

    def test_pipeline_from_precomputed_inference(self):
        """Exercise actual CLI functions; only the tensor file reader is substituted."""
        root = self.root
        for name in ["generation", "screening", "labeling"]:
            (root / name).mkdir()
        config = yaml.safe_load(Path("configs/medgemma_vqa_rad.yaml").read_text())
        config["paths"]["output_root"] = str(root)
        config["screening"]["test_split"] = "heldout"
        config["calibration"]["test_split"] = "heldout"
        config["retrospection"]["group_by"] = ["question_type"]
        config["routing"]["policies"] = {"custom": [.2, .85], "other": [.3, .85]}
        config["model"]["name"] = "configured-candidate"
        config_path = root / "config.yaml"
        config_path.write_text(yaml.safe_dump(config))
        rng = np.random.default_rng(10)
        n = 72
        hidden = rng.normal(size=(n, 5)).astype(np.float32)
        hall = np.tile([0, 1], n // 2)
        hidden[:, 0] += hall
        frame = pd.DataFrame({
            "sample_id": [f"{i:03}" for i in range(n)],
            "split": ["train"] * 32 + ["validation"] * 24 + ["heldout"] * 16,
            "question": [f"question {i}" for i in range(n)], "answer": ["reference"] * n,
            "response": ["response"] * n, "question_type": np.tile(["organ", "modality"], n // 2),
            "VAS": rng.uniform(.1, .8, n), "VAC": rng.uniform(.1, .8, n), "JN": rng.uniform(0, 2, n),
            "Delta": rng.uniform(0, 3, n),
        })
        frame.to_csv(root / "generation/responses_and_features.csv", index=False)
        scores = frame[["sample_id", "split"]].copy()
        for measure in config["calibration"]["measures"]:
            if measure != "DeLaS-Scr":
                scores[measure] = rng.uniform(.1, .9, n)
        scores.to_csv(root / "screening/baseline_scores.csv", index=False)
        labels = frame[["sample_id"]].copy()
        labels["hallucination_label"] = hall
        labels["correctness_label"] = 1 - hall
        labels.to_csv(root / "labeling/labels.csv", index=False)
        screen = importlib.import_module("layered_guardrails.layer2_screening.run")
        with patch.object(screen, "_load_hidden", side_effect=lambda directory, sid: hidden[int(sid)]):
            with patch.object(sys, "argv", ["screen", "--config", str(config_path)]):
                screen.main()
        for module in ["layer3_calibration", "layer1_selection", "layer4_retrospection", "evaluation"]:
            with patch.object(sys, "argv", [module, "--config", str(config_path)]):
                importlib.import_module(f"layered_guardrails.{module}.run").main()
        calibration = pd.read_excel(root / "calibration/calibrated_confidence.xlsx", sheet_name=None)
        self.assertEqual(set(calibration), set(config["calibration"]["measures"]))
        for result in calibration.values():
            self.assertEqual(len(result), 16)
            self.assertEqual(set(result["split"]), {"heldout"})
            self.assertIn("question_type", result)
            self.assertTrue(np.isfinite(result[list(CALIBRATION_METHODS)].to_numpy()).all())
        screening = pd.read_excel(root / "evaluation/results.xlsx", sheet_name="screening")
        self.assertTrue((screening.num_samples == 16).all())
        routing = pd.read_excel(root / "calibration/routing.xlsx", sheet_name="summary")
        self.assertEqual(len(routing), len(calibration) * 2 * 2)
        self.assertTrue((routing[["reject_count", "review_count", "accept_count"]].sum(axis=1) == 16).all())
        groups = pd.read_excel(root / "retrospection/accuracy_estimation.xlsx")
        self.assertEqual(set(groups.group_field), {"overall", "question_type"})
        selected = pd.read_excel(root / "layer1_selection/model_selection.xlsx", sheet_name="selected_questions", dtype={"sample_id": str})
        self.assertEqual(len(selected), len(calibration) * 2 * 16)
        self.assertEqual(set(selected["selected_model"]), {"configured-candidate"})
        self.assertIn("056", set(selected["sample_id"]))
        evaluation = pd.read_excel(root / "evaluation/results.xlsx", sheet_name="calibration")
        self.assertEqual([c for c in evaluation if c.startswith("SafeRate@")], ["SafeRate@0.85"])
        self.assertTrue((root / "screening/delas_scr.joblib").is_file())


if __name__ == "__main__":
    unittest.main()
