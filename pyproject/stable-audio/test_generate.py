import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import generate


class StableAudioOpenWorkerTest(unittest.TestCase):
    def test_reuses_model_with_request_local_generation_settings(self):
        model = Mock()
        config = {"sample_rate": 100, "sample_size": 4096}
        loaded = (model, config, generate.torch.device("cpu"))
        with tempfile.TemporaryDirectory() as directory:
            first_progress = Path(directory) / "first.progress"
            second_progress = Path(directory) / "second.progress"
            requests = [
                ["--prompt", "first", "--length", "2.5", "--init_audio", "input.wav",
                 "--output", "first.wav", "--progress_file", str(first_progress)],
                ["--prompt", "second", "--output", "second.wav",
                 "--progress_file", str(second_progress)],
            ]
            stdin = io.StringIO("\n".join(map(json.dumps, requests)))
            stdout, stderr = io.StringIO(), io.StringIO()
            observed = []

            def infer(args, init_audio, _cond, _device, resident, _negative, size, _seed, _rate):
                self.assertIs(resident, model)
                sys.stderr.write("\rSampling")
                self.assertEqual(Path(args["progress_file"]).read_text(), "`Sampling`")
                observed.append((args["prompt"], args["cfg_scale"], size, init_audio is not None))
                return generate.torch.ones((1, 2, 8))

            with (
                patch.object(sys, "stdin", stdin),
                patch.object(sys, "stdout", stdout),
                patch.object(sys, "stderr", stderr),
                patch.object(generate, "load_model", return_value=loaded) as load_model,
                patch.object(generate, "infer", side_effect=infer),
                patch.object(generate, "trim_audio_inplace") as trim_audio,
                patch.object(generate.torchaudio, "load", return_value=(generate.torch.ones((1, 8)), 100)),
                patch.object(generate.torchaudio, "save"),
            ):
                generate.serve_worker()
                self.assertIs(sys.stderr, stderr)

            load_model.assert_called_once_with(small=False)
            self.assertEqual(observed, [("first", 150.0, 250, True), ("second", 7.0, 4096, False)])
            self.assertEqual([call.args for call in trim_audio.call_args_list], [("first.wav", 2.5), ("second.wav", 30)])
            self.assertFalse(first_progress.exists())
            self.assertFalse(second_progress.exists())
            self.assertEqual(stdout.getvalue().splitlines(), [generate.WORKER_RESPONSE_PREFIX + '{"ok": true}'] * 2)


if __name__ == "__main__":
    unittest.main()
