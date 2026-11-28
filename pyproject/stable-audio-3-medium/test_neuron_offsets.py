"""CPU checks against SA3's actual feed-forward implementation."""

from types import SimpleNamespace
import unittest

import torch
from stable_audio_3.models.transformer import FeedForward

from neuron_offsets import neuron_modifications


class NeuronOffsetTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.layers = [SimpleNamespace(ff=FeedForward(2, mult=2, zero_init_output=False)) for _ in range(2)]
        self.model = SimpleNamespace(dit=SimpleNamespace(model=SimpleNamespace(
            transformer=SimpleNamespace(layers=self.layers)
        )))
        self.offsets = [
            {"layer": 0, "neuron": 1, "offset": 0.5},
            {"layer": 0, "neuron": 3, "offset": -2.0},
        ]

    def test_constant_offsets_across_batches_frames_and_repeated_calls(self):
        ff = self.layers[0].ff
        weights = {key: value.clone() for key, value in ff.state_dict().items()}
        projection = ff.ff[2]
        expected_delta = 0.5 * projection.weight[:, 1] - 2.0 * projection.weight[:, 3]
        # Two batch rows cover conditional/unconditional CFG; batch=1 also
        # checks the packed feed-forward representation used by SA3.
        for shape in ((2, 5, 2), (1, 10, 2)):
            x = torch.randn(shape)
            original = x.clone()
            baseline = ff(x)
            other_baseline = self.layers[1].ff(x)
            for _request in range(2):
                with neuron_modifications(self.model, self.offsets):
                    for _step in range(3):
                        torch.testing.assert_close(ff(x) - baseline, expected_delta.expand_as(baseline))
                        torch.testing.assert_close(self.layers[1].ff(x), other_baseline)
                torch.testing.assert_close(ff(x), baseline)
                self.assertEqual(len(projection._forward_pre_hooks), 0)
            torch.testing.assert_close(x, original)
        for key, value in ff.state_dict().items():
            torch.testing.assert_close(value, weights[key])

    def test_generation_error_removes_hooks_before_next_request(self):
        x = torch.randn(2, 5, 2)
        baseline = self.layers[0].ff(x)
        with self.assertRaisesRegex(RuntimeError, "generation failed"):
            with neuron_modifications(self.model, self.offsets):
                raise RuntimeError("generation failed")
        with neuron_modifications(self.model, None):
            torch.testing.assert_close(self.layers[0].ff(x), baseline)
        self.assertEqual(len(self.layers[0].ff.ff[2]._forward_pre_hooks), 0)

    def test_each_layer_gets_its_own_offsets(self):
        offsets = self.offsets + [{"layer": 1, "neuron": 0, "offset": 3.0}]
        x = torch.randn(1, 5, 2)
        baseline = self.layers[1].ff(x)
        expected_delta = 3.0 * self.layers[1].ff.ff[2].weight[:, 0]
        with neuron_modifications(self.model, offsets):
            torch.testing.assert_close(self.layers[1].ff(x) - baseline, expected_delta.expand_as(baseline))

    def test_invalid_configuration_installs_no_hooks(self):
        for entry in (
            {"layer": -1, "neuron": 0, "offset": 1},
            {"layer": 2, "neuron": 0, "offset": 1},
            {"layer": 1, "neuron": -1, "offset": 1},
            {"layer": 1, "neuron": 4, "offset": 1},
            {"layer": 1, "neuron": 0, "offset": float("nan")},
            {"layer": 1, "neuron": 0, "offset": float("inf")},
            self.offsets[0],
        ):
            with self.subTest(entry=entry):
                with self.assertRaises(ValueError):
                    with neuron_modifications(self.model, self.offsets + [entry]):
                        self.fail("invalid configuration accepted")
                for layer in self.layers:
                    self.assertEqual(len(layer.ff.ff[2]._forward_pre_hooks), 0)

    def test_delta_gains_use_previous_raw_activation_and_reset_each_request(self):
        projection = self.layers[0].ff.ff[2]
        # Multipliers expected when the raw activation moves 1 -> 2 -> 4.
        for gain, second, third in (
            (-1, 1, 2), (-0.5, 1.5, 3), (0, 2, 4), (0.5, 2.5, 5), (1, 3, 6),
        ):
            for shape in ((2, 5, 4), (1, 10, 4)):
                original = torch.randn(shape)
                inputs = [original, original * 2, original * 4]
                expected = []
                for raw, multiplier in zip(inputs, (1, second, third)):
                    adjusted = raw.clone()
                    adjusted[..., 1] = original[..., 1] * multiplier
                    expected.append(projection(adjusted))
                offsets = [{"layer": 0, "neuron": 1, "offset": gain}]
                for _request in range(2):
                    with neuron_modifications(self.model, offsets, deltas=True):
                        for raw, want in zip(inputs, expected):
                            snapshot = raw.clone()
                            torch.testing.assert_close(projection(raw), want)
                            torch.testing.assert_close(raw, snapshot)
                    self.assertEqual(len(projection._forward_pre_hooks), 0)

    def test_delta_history_is_separate_per_layer_and_cleared_on_error(self):
        projections = [layer.ff.ff[2] for layer in self.layers]
        offsets = [
            {"layer": 0, "neuron": 1, "offset": 1.0},
            {"layer": 1, "neuron": 1, "offset": -1.0},
        ]
        first = torch.randn(2, 5, 4)
        second = first * 2
        expected = []
        for projection, multiplier in zip(projections, (3, 1)):
            adjusted = second.clone()
            adjusted[..., 1] = first[..., 1] * multiplier
            expected.append((projection(first), projection(adjusted)))
        with self.assertRaisesRegex(RuntimeError, "generation failed"):
            with neuron_modifications(self.model, offsets, deltas=True):
                for i, raw in enumerate((first, second)):
                    for projection, wants in zip(projections, expected):
                        torch.testing.assert_close(projection(raw), wants[i])
                raise RuntimeError("generation failed")
        for projection in projections:
            self.assertEqual(len(projection._forward_pre_hooks), 0)
        baselines = [projection(second) for projection in projections]
        with neuron_modifications(self.model, offsets, deltas=True):
            for projection, baseline in zip(projections, baselines):
                torch.testing.assert_close(projection(second), baseline)

    def test_delta_gain_validation(self):
        for gain in (-1.01, 1.01, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                with neuron_modifications(self.model, [{"layer": 0, "neuron": 1, "offset": gain}], deltas=True):
                    self.fail("invalid gain accepted")
            self.assertEqual(len(self.layers[0].ff.ff[2]._forward_pre_hooks), 0)


if __name__ == "__main__":
    unittest.main()
