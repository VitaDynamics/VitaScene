"""The sample capture and the direct synthetic scan should agree geometrically."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from vbotscene.colmap import prepare
from vbotscene.scan import Scan


class SyntheticCaptureTests(unittest.TestCase):
    def test_video_round_trip(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        original, capture, imported = root / "original", root / "capture", root / "imported"
        examples = Path(__file__).resolve().parents[1] / "examples"
        for script, output in [("synthetic_scan.py", original), ("synthetic_capture.py", capture)]:
            subprocess.run(
                [sys.executable, "-B", examples / script, "--output", output, "--rooms", "2"],
                check=True,
                cwd=root,
            )
        report = prepare(capture, imported)
        expected, actual = Scan(original), Scan(imported)
        self.assertEqual(report["frame_indices"], list(range(expected.n)))
        self.assertEqual(report["depth_source"], "depth")
        np.testing.assert_allclose(actual.poses, expected.poses, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(actual.K, expected.K)
        np.testing.assert_array_equal(actual.z, expected.z)
        np.testing.assert_array_equal(actual.valid, expected.valid)
