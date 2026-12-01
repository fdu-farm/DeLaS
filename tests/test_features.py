"""Image intervention checks without loading a VLM."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from layered_guardrails.layer0_inference.generation.features import vision_intervention


class InterventionTests(unittest.TestCase):
    def test_jn_sums_response_nll_and_ignores_trailing_tokens(self):
        from layered_guardrails.layer0_inference.generation.features import jacobian_norm, last_valid_step
        tokenizer = SimpleNamespace(
            all_special_ids=[2, 3],
            convert_ids_to_tokens=lambda ids: [{0: "prompt", 1: "answer", 2: "<eos>",
                                                3: "<end_of_turn>", 4: "\n"}[i] for i in ids],
        )
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(0.))

            def forward(self, input_ids, pixel_values, **kwargs):
                logits = torch.zeros((*input_ids.shape, 5))
                logits[:, :, 1] = pixel_values.sum()
                return SimpleNamespace(logits=logits)

        inputs = {"input_ids": torch.tensor([[0]]), "pixel_values": torch.tensor([1.])}
        expected = 2 * (1 - np.e / (np.e + 4))
        for tail in [[], [2], [3, 4, 2]]:
            outputs = SimpleNamespace(sequences=torch.tensor([[0, 1, 1, *tail]]))
            self.assertEqual(last_valid_step(outputs, 1, tokenizer), 1)
            self.assertAlmostEqual(jacobian_norm(Model(), inputs, outputs, tokenizer), expected, places=6)
        with self.assertRaisesRegex(ValueError, "no valid token"):
            last_valid_step(SimpleNamespace(sequences=torch.tensor([[0, 2, 4]])), 1, tokenizer)

    def test_seeded_intervention_preserves_image_contract(self):
        image = Image.fromarray(np.arange(32 * 24 * 3, dtype=np.uint8).reshape(24, 32, 3))
        def run(seed):
            return vision_intervention(image, 10, .1, .07,
                                       generator=torch.Generator().manual_seed(seed))
        first = run(42)
        self.assertEqual(first.size, image.size)
        self.assertEqual(first.mode, image.mode)
        np.testing.assert_array_equal(np.asarray(first), np.asarray(run(42)))
        self.assertFalse(np.array_equal(np.asarray(first), np.asarray(run(43))))

    def test_large_poisson_scale_preserves_bright_pixels(self):
        image = Image.fromarray(np.full((32, 32), 255, dtype=np.uint8))
        with patch("layered_guardrails.layer0_inference.generation.features.torch.poisson",
                   wraps=torch.poisson) as poisson:
            result = vision_intervention(
                image, 0, 0, 0, brightness=0, contrast=0, poisson_scale=1000,
                generator=torch.Generator().manual_seed(42),
            )
        torch.testing.assert_close(poisson.call_args.args[0], torch.full((1, 32, 32), 1000.))
        self.assertGreater(np.asarray(result).mean(), 240)

    def test_brightness_contrast_and_poisson_are_applied(self):
        image = Image.fromarray(np.tile(np.arange(32, dtype=np.uint8) * 6, (24, 1)))
        module = "layered_guardrails.layer0_inference.generation.features"
        from torchvision.transforms import functional as TF
        with patch(module + ".TF.adjust_brightness", wraps=TF.adjust_brightness) as brightness, \
             patch(module + ".TF.adjust_contrast", wraps=TF.adjust_contrast) as contrast, \
             patch(module + ".torch.poisson", wraps=torch.poisson) as poisson:
            result = vision_intervention(image, 0, 0, 0,
                                         generator=torch.Generator().manual_seed(42))
        for adjustment in (brightness, contrast):
            adjustment.assert_called_once()
            self.assertTrue(.8 <= adjustment.call_args.args[1] <= 1.2)
        poisson.assert_called_once()
        rates = poisson.call_args.args[0]
        self.assertTrue(torch.isfinite(rates).all())
        self.assertTrue(((rates >= 0) & (rates <= 70)).all())
        self.assertFalse(np.array_equal(np.asarray(image), np.asarray(result)))


if __name__ == "__main__":
    unittest.main()
