import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import safetensors.torch as st
import torch

from checkpoint_loader import DirectReader, load_checkpoint


class CheckpointStorageTests(unittest.TestCase):
    def test_checkpoint_dtypes_and_bytes_survive_direct_loading(self):
        weights = {
            "fp8": torch.tensor([0.5, -0.25, 0.0, 1.0]).to(torch.float8_e4m3fn),
            "bf16": torch.tensor([0.5, -1.5], dtype=torch.bfloat16),
            "packed": torch.tensor([0, 127, 255], dtype=torch.uint8),
            "counter": torch.tensor([42], dtype=torch.int64),
            "empty": torch.empty(0, 2),
        }
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "mixed.safetensors"
            st.save_file(weights, str(path))
            loaded = load_checkpoint(path)
            self.assertEqual(loaded.keys(), weights.keys())
            for name, expected in weights.items():
                self.assertEqual(loaded[name].dtype, expected.dtype)
                self.assertEqual(loaded[name].shape, expected.shape)
                self.assertTrue(torch.equal(loaded[name].view(torch.uint8), expected.view(torch.uint8)))

    def test_direct_reads_handle_unaligned_offsets_and_eof(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "unaligned.bin"
            data = bytes(range(256)) * 35000 + b"end"
            path.write_bytes(data)
            real_open = os.open
            with patch("checkpoint_loader.os.open", wraps=real_open) as opened:
                with DirectReader(path) as reader:
                    self.assertEqual(reader.read_at(3, len(data) - 3), data[3:])
                    self.assertEqual(reader.read_at(len(data) - 3, 3), b"end")
                    with self.assertRaises(ValueError):
                        reader.read_at(len(data), 1)
                self.assertTrue(opened.call_args.args[1] & os.O_DIRECT)


    def test_tensors_are_not_backed_by_the_checkpoint(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "weights.safetensors"
            original = torch.arange(16, dtype=torch.float32).reshape(4, 4)
            st.save_file({"weight": original}, str(path))
            before = hashlib.sha256(path.read_bytes()).digest()
            for _ in range(4):
                loaded = load_checkpoint(path)["weight"]
                self.assertTrue(torch.equal(loaded, original))
                # mmap's copy-on-write can also survive a CPU mutation, so check
                # storage ownership too: no filename and no mapped checkpoint.
                self.assertIsNone(loaded.untyped_storage().filename)
                if Path("/proc/self/maps").exists():
                    self.assertNotIn(str(path), Path("/proc/self/maps").read_text())
                loaded.fill_(float("nan"))
                self.assertEqual(hashlib.sha256(path.read_bytes()).digest(), before)
            self.assertTrue(torch.equal(load_checkpoint(path)["weight"], original))


if __name__ == "__main__":
    unittest.main()
