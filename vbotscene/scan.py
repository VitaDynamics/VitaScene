"""The scan interface uses OpenCV, integer pixel centers, metric depth and Z-up world coordinates."""

import hashlib
from pathlib import Path

import numpy as np


def valid_depth(z, jump=0.05):
    """Invalidate both endpoints of each 4-neighbour relative depth discontinuity."""
    good = np.isfinite(z) & (z > 0)
    keep = good.copy()
    for axis in (-1, -2):
        a, b = np.swapaxes(z, axis, -1), np.swapaxes(good, axis, -1)
        cut = (
            b[..., 1:]
            & b[..., :-1]
            & (np.abs(np.diff(a, axis=-1)) > jump * np.minimum(a[..., 1:], a[..., :-1]))
        )
        mask = np.swapaxes(keep, axis, -1)
        mask[..., 1:] &= ~cut
        mask[..., :-1] &= ~cut
    return keep


class Scan:
    def __init__(self, directory):
        base = Path(directory)
        with np.load(base / "scan.npz", allow_pickle=False) as d:
            poses, K, z = d["poses"], d["K"], d["z"]
            valid = d["valid"] if "valid" in d else valid_depth(z)
        self._set_data(base, poses, K, z, valid)

    @classmethod
    def from_arrays(cls, directory, poses, K, z, valid):
        """A calibrated in-memory scan before writing the final world transform."""
        scan = cls.__new__(cls)
        scan._set_data(Path(directory), poses, K, z, valid)
        return scan

    def _set_data(self, base, poses, K, z, valid):
        self.poses = np.asarray(poses, dtype=float)
        self.K = np.asarray(K, dtype=float)
        self.z = np.asarray(z, dtype="f4")
        self.valid = np.asarray(valid, dtype=bool)
        self.n, self.height, self.width = self.z.shape
        self.photos = base / "rgb"
        if (
            self.n == 0
            or self.poses.shape != (self.n, 4, 4)
            or self.K.shape != (self.n, 3, 3)
            or self.valid.shape != self.z.shape
            or not np.isfinite(self.K).all()
            or not np.isfinite(self.poses).all()
            or not np.isfinite(self.z[self.valid]).all()
            or np.any(self.z[self.valid] <= 0)
        ):
            raise ValueError("Invalid intrinsics, poses or aligned depth")
        R = self.poses[:, :3, :3]
        if (
            not np.allclose(np.linalg.det(R), 1, atol=0.005)
            or not np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=0.005)
            or not np.allclose(self.poses[:, 3, :], [0, 0, 0, 1])
            or not np.allclose(self.K[:, 2], [0, 0, 1])
            or np.any(self.K[:, (0, 1), (0, 1)] <= 0)
            or np.any(np.linalg.det(self.K) <= 0)
        ):
            raise ValueError("Expected metric rigid transforms and calibrated pinhole intrinsics")
        self.eyes = self.poses[:, :3, 3]

    def points(self, stride=4):
        clouds = []
        for i in range(self.n):
            y, x = np.where(self.valid[i, ::stride, ::stride])
            y *= stride
            x *= stride
            rays = np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(self.K[i]).T
            clouds.append((rays * self.z[i, y, x, None]) @ self.poses[i, :3, :3].T + self.eyes[i])
        return np.vstack(clouds)


def scan_digest(evidence):
    """Bind each reviewed draft to its calibrated measurements and ordered photographs."""
    digest = hashlib.sha256()
    for array in (evidence.poses, evidence.K, evidence.z, evidence.valid):
        digest.update(str(array.shape).encode())
        digest.update(memoryview(array) if array.flags.c_contiguous else array.tobytes())
    for index in range(evidence.n):
        with (evidence.photos / f"{index:04d}.jpg").open("rb") as frame:
            digest.update(hashlib.file_digest(frame, "sha256").digest())
    return digest.hexdigest()
