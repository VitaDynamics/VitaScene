"""Small CPU depth renderer shared by the camera audit and the color sampler."""

import ctypes as ct
import functools
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np


@functools.lru_cache(maxsize=1)
def _renderer():
    # Build a private, short-lived library once per process. No precompiled binary required.
    with tempfile.TemporaryDirectory(prefix="vitascene-") as folder:
        path = Path(folder) / "raster.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(path),
            ],
            check=True,
        )
        fn = ct.CDLL(str(path)).rasterize
        fn.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 8
        fn.restype = None
        return fn


def render(xyz, rgba, labels, pose, K, width, height):
    """Render OpenCV camera-to-world in metres. Misses have infinite depth and label -1."""
    pose = np.asarray(pose, dtype=float)
    K = np.ascontiguousarray(K, dtype="f8")
    xyz = np.ascontiguousarray(xyz, dtype="f8")
    labels = np.ascontiguousarray(labels, dtype="i4")
    rgba = np.ascontiguousarray(rgba, dtype="u1")
    n = len(xyz)
    if (
        xyz.shape != (n, 3, 3)
        or rgba.shape != (n, 4)
        or labels.shape != (n,)
        or pose.shape != (4, 4)
        or K.shape != (3, 3)
        or not (0 < width <= 8192 and 0 < height <= 8192)
        or n >= 2**31
    ):
        raise ValueError("Invalid raster input dimensions")
    if not all(np.isfinite(a).all() for a in (pose, K, xyz)):
        raise ValueError("Nonfinite camera or geometry")
    r = pose[:3, :3].T
    view = np.ascontiguousarray(np.column_stack([r, -r @ pose[:3, 3]]), dtype="f8")
    rgb = np.full((height, width, 3), [80, 100, 118], dtype="u1")
    depth = np.full((height, width), np.inf, dtype="f4")
    owner = np.full((height, width), -1, dtype="i4")
    arrays = (xyz, view, K, rgba, labels, rgb, depth, owner)
    _renderer()(width, height, n, *(a.ctypes.data for a in arrays))
    return rgb, depth, owner
