"""Change the authoring datum once. A recorded run reuses its original transform."""

import json
from pathlib import Path

import numpy as np

from .ground import normalize


def apply_reference(scan, record):
    """Apply one reversible world transform, keeping camera-space measurements intact."""
    try:
        T = np.asarray(record["room_from_input"], float)
        applied = record["applied"]
        z = record["floor_z_m"]
        expected = np.eye(4)
        rotated = record.get("rotation_applied", False)
        if T.shape != (4, 4) or not np.isfinite(T).all() or type(rotated) is not bool:
            raise ValueError("Invalid ground transformation")
        if rotated:
            R = T[:3, :3]
            if (
                not applied
                or not np.isfinite(float(z))
                or not np.allclose(R.T @ R, np.eye(3), atol=1e-9, rtol=0)
                or not np.isclose(np.linalg.det(R), 1, atol=1e-9, rtol=0)
                or R[2, 2] < np.cos(np.deg2rad(8.001))
            ):
                raise ValueError("Invalid ground rotation")
            expected[:3, :3] = R
            expected[2, 3] = T[2, 3]
        elif applied:
            expected[2, 3] = -float(z)
        if (
            type(applied) is not bool
            or (not applied and z is not None)
            or not np.array_equal(T, expected)
            or np.shape(record["input_from_room"]) != (4, 4)
            or not np.allclose(np.linalg.inv(expected), record["input_from_room"], atol=1e-9, rtol=0)
        ):
            raise ValueError("Ground transform mismatch")
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("Invalid recorded ground transform") from exc
    scan.poses = T @ scan.poses
    scan.eyes = scan.poses[:, :3, 3]
    scan.ground = record
    return T


def center_ground(scan):
    matrix, report = normalize(scan)
    return apply_reference(
        scan,
        dict(report, room_from_input=matrix.tolist(), input_from_room=np.linalg.inv(matrix).tolist()),
    )


def restore_ground(scan, run):
    """Legacy layouts have no transform and remain in the input coordinate frame."""
    path = Path(run) / "ground.json"
    if path.is_file():
        apply_reference(scan, json.loads(path.read_bytes()))
    return scan
