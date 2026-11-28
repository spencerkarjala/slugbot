"""Reject damaged FP8 checkpoints before caching them in a resident worker."""
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from fp8_loader import load_fp8_model


class TinyEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.proj = nn.Linear(2, 2, bias=False)


class CheckpointValidationTests(unittest.TestCase):
    def test_nan_weight_names_the_damaged_tensor(self):
        weights = torch.tensor([[0.5, float("nan")], [0.25, 1.0]]).to(torch.float8_e4m3fn)
        with patch("fp8_loader.iter_checkpoint", return_value=[("proj.weight", weights)]):
            with self.assertRaisesRegex(ValueError, "Non-finite weights in broken.safetensors: proj.weight"):
                load_fp8_model(TinyEncoder, None, Path("broken.safetensors"), "cpu")

    def test_valid_weights_remain_fp8(self):
        weights = torch.tensor([[0.5, 0.0], [0.25, 1.0]]).to(torch.float8_e4m3fn)
        with patch("fp8_loader.iter_checkpoint", return_value=[("proj.weight", weights)]):
            model = load_fp8_model(TinyEncoder, None, Path("valid.safetensors"), "cpu")
        self.assertEqual(model.proj.weight.dtype, torch.float8_e4m3fn)
        self.assertTrue(torch.equal(model.proj.weight.float(), weights.float()))


if __name__ == "__main__":
    unittest.main()
