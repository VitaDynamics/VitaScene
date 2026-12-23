"""Exercise both COLMAP model formats against a small local video."""

import json
import struct
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from vitascene.author.scan import Scan as AuthorScan
from vitascene.colmap import prepare
from vitascene.scan import Scan

try:
    import cv2
except ImportError:
    cv2 = None


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.capture = self.base / "capture"
        self.out = self.base / "scan"
        self.model = self.capture / "sparse" / "0"
        self.model.mkdir(parents=True)
        self.frames = self.capture / "frames.csv"
        self.frames.write_text("image_name,frame_index\nlast.jpg,2\nfirst view.jpg,0\n")
        (self.model / "cameras.txt").write_text(
            "# Camera list\n7 PINHOLE 32 24 10 12 16.5 12.5\n0 SIMPLE_PINHOLE 32 24 8 16 12\n"
        )
        self.images = self.model / "images.txt"
        # The second pose rotates the world 90 degrees about Z and translates by (0, 1, 0).
        self.images.write_text(
            "# Images\n"
            "29 0.70710678 0 0 0.70710678 0 1 0 0 last.jpg\n\n"
            "4 1 0 0 0 0 0 0 7 first view.jpg\n"
            "16.5 12.5 123 16.4 12.5 9 4 4 -1 25 21 88\n"
        )
        self.points = self.model / "points3D.txt"
        self.point_records = (
            "123 0 0 4 255 0 0 0 4 0\n"
            "9 0 0 2 255 0 0 0 4 1\n"
            "88 0 0 -5 255 0 0 0 4 3\n"  # Behind the camera.
            "89 1 0 5 255 0 0 0 99 1\n"  # No observation from camera 4.
        )

    def video(self):
        if cv2 is None:
            self.skipTest("Requires opencv-python-headless")
        video = self.capture / "video.mp4"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 5, (32, 24))
        if not writer.isOpened():
            self.skipTest("OpenCV has no MPEG-4 encoder")
        try:
            for bgr in [(0, 0, 255), (0, 255, 0), (255, 0, 0)]:
                writer.write(np.full((24, 32, 3), bgr, dtype=np.uint8))
        finally:
            writer.release()

    def test_dense_pose_pixel_centers_and_frame_alignment(self):
        self.video()
        depth = self.capture / "depth"
        depth.mkdir()
        a = np.full((24, 32), 3.0, dtype=np.float32)
        a[0, :3] = [0, -1, np.nan]
        np.save(depth / "000000.npy", a)
        np.save(depth / "000002.npy", np.full_like(a, 4))
        report = prepare(self.capture, self.out)
        self.assertEqual(report, json.loads((self.out / "metadata.json").read_text()))
        self.assertEqual(report["depth_source"], "depth")
        self.assertEqual(report["frame_indices"], [0, 2])
        self.assertEqual(report["valid_pixels_per_frame"], [765, 768])
        scan = Scan(self.out)
        np.testing.assert_allclose(scan.K[0], [[10, 0, 16], [0, 12, 12], [0, 0, 1]])
        np.testing.assert_allclose(scan.K[1], [[8, 0, 15.5], [0, 8, 11.5], [0, 0, 1]])
        np.testing.assert_allclose(scan.eyes[1], [-1, 0, 0], atol=1e-10)
        np.testing.assert_allclose(scan.poses[1, :3, 0], [0, -1, 0], atol=1e-10)
        np.testing.assert_allclose(scan.z[:, 12, 16], [3, 4])
        self.assertFalse(scan.valid[0, 0, :3].any())
        authored = AuthorScan(self.out)
        for i, channel in [(0, 0), (1, 2)]:
            _, payload = authored.photo(i)
            with Image.open(BytesIO(payload)) as image:
                self.assertGreater(image.getpixel((12, 12))[channel], 220)
        with self.assertRaises(FileExistsError):
            prepare(self.capture, self.out)

    def test_sparse_observed_tracks_only_and_nearest_depth(self):
        self.video()
        self.points.write_text(self.point_records)
        report = prepare(self.capture, self.out)
        self.assertEqual(report["depth_source"], "sparse_tracks")
        self.assertEqual(report["valid_pixels_per_frame"], [1, 0])
        self.assertAlmostEqual(report["valid_fraction"], 1 / (2 * 32 * 24))
        scan = AuthorScan(self.out)
        self.assertEqual(scan.z[0, 12, 16], 2)
        np.testing.assert_allclose(scan.points(stride=1), [[0, 0, 2]])

    def test_sparse_inconsistent_or_empty_measurements(self):
        self.video()
        self.points.write_text("")
        with self.assertRaisesRegex(ValueError, "missing point"):
            prepare(self.capture, self.out)
        self.frames.write_text("image_name,frame_index\nlast.jpg,2\n")
        with self.assertRaisesRegex(ValueError, "No measured depth"):
            prepare(self.capture, self.out)
        self.assertFalse(self.out.exists())

    def test_binary_model(self):
        self.video()
        (self.model / "cameras.bin").write_bytes(struct.pack("<QiiQQ3d", 1, 8, 0, 32, 24, 8, 16.5, 12.5))
        images = struct.pack("<Q", 2)
        for i, name in enumerate([b"first view.jpg", b"last.jpg"]):
            images += struct.pack("<i7di", i + 1, 1, 0, 0, 0, -i, 0, 0, 8) + name + b"\0"
            images += struct.pack("<Qddq", 1, 16.5 - 4 * i, 12.5, 777)
        (self.model / "images.bin").write_bytes(images)
        (self.model / "points3D.bin").write_bytes(
            struct.pack("<QQdddBBBdQiiii", 1, 777, 0, 0, 2, 255, 0, 0, 0.0, 2, 1, 0, 2, 0)
        )
        prepare(self.capture, self.out)
        scan = Scan(self.out)
        np.testing.assert_allclose(scan.points(stride=1), [[0, 0, 2], [0, 0, 2]])

    def test_invalid_frame_mapping(self):
        for rows in ["a.jpg,-1", "a,1\nb,1", "a,1\na,2", "unknown.jpg,1", ""]:
            with self.subTest(rows=rows):
                self.frames.write_text("image_name,frame_index\n" + rows)
                with self.assertRaises(ValueError):
                    prepare(self.capture, self.out)
                self.assertFalse(self.out.exists())

    def test_bad_pose_and_truncated_binary(self):
        self.images.write_text(self.images.read_text().replace("0.70710678", "nan"))
        with self.assertRaisesRegex(ValueError, "unit quaternion"):
            prepare(self.capture, self.out)
        (self.model / "cameras.bin").write_bytes(b"\x00")
        with self.assertRaisesRegex(ValueError, "Truncated"):
            prepare(self.capture, self.out)

    def test_missing_frame_and_misaligned_depth_leave_no_output(self):
        self.video()
        self.points.write_text(self.point_records)
        self.frames.write_text("image_name,frame_index\nlast.jpg,3\n")
        with self.assertRaisesRegex(ValueError, "frame 3"):
            prepare(self.capture, self.out)
        self.assertFalse(self.out.exists())
        self.frames.write_text("image_name,frame_index\nlast.jpg,2\n")
        (self.capture / "depth").mkdir()
        with self.assertRaises(FileNotFoundError):
            prepare(self.capture, self.out)
        np.save(self.capture / "depth" / "000002.npy", np.ones((32, 24)))
        with self.assertRaisesRegex(ValueError, "shape"):
            prepare(self.capture, self.out)
        self.assertFalse(self.out.exists())
