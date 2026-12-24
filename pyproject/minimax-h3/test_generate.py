import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import generate


class VideoTest(unittest.TestCase):
    def test_worker_reuses_model_and_rejects_image_fields(self):
        request = dict(prompt="paper boat", output="test.mp4", seed=42)
        lines = [request, request, dict(request, init_image="photo.png")]
        stdin = io.StringIO("".join(json.dumps(x) + "\n" for x in lines))
        stdout = io.StringIO()
        with patch.object(generate, "H3") as model, patch("sys.stdin", stdin), \
                patch("sys.stdout", stdout), patch("sys.stderr", io.StringIO()):
            generate.serve_worker()
        model.assert_called_once_with()
        self.assertEqual(model.return_value.generate.call_count, 2)
        replies = [json.loads(line.removeprefix(generate.PREFIX)) for line in stdout.getvalue().splitlines()]
        self.assertEqual([r["ok"] for r in replies], [True, True, False])
        self.assertIn("init_image", replies[-1]["error"])

    def test_video_only_exact_duration(self):
        import av
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.mp4"
            req = generate.Request("boat", str(path), length=1, width=64, height=32)
            frames = torch.zeros((39, 32, 64, 3))
            frames[23:, :, :, 0] = 1
            generate.encode(req, frames)
            with av.open(path) as video:
                self.assertEqual(len(video.streams), 1)
                stream = video.streams.video[0]
                self.assertEqual(stream.average_rate, 24)
                self.assertEqual(stream.codec_context.name, "h264")
                decoded = list(video.decode(video=0))
                self.assertEqual(len(decoded), 24)
                self.assertEqual((decoded[0].width, decoded[0].height), (64, 32))
                self.assertGreater(decoded[-1].to_ndarray(format="rgb24")[0, 0, 0], 240)
            with self.assertRaises(ValueError):
                generate.encode(req, frames[:23])


if __name__ == "__main__":
    unittest.main()
