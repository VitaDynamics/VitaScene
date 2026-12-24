"""Local measurement frame. Only geometry and camera rays rotate, never the images."""

from types import SimpleNamespace

import numpy as np


def basis(yaw_deg):
    angle = np.deg2rad(yaw_deg)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def local_scan(scan, yaw_deg):
    rotation = basis(yaw_deg)
    poses = scan.poses.copy()
    poses[:, :3] = rotation @ scan.poses[:, :3]
    return SimpleNamespace(
        poses=poses,
        eyes=poses[:, :3, 3],
        unproject=rotation @ scan.unproject,
        K=scan.K,
        z=scan.z,
        width=scan.width,
        height=scan.height,
        valid=scan.valid,
    )


def world_path(row, at):
    u = int(row["axis"] == "y")
    ends = np.full((2, 2), float(at))
    ends[:, u] = row["span"]
    return (ends @ basis(row["yaw_deg"])[:2, :2]).round(6).tolist()


def corners(box):
    x, y, _, u, v = box[:5]
    return np.array([[x, y], [u, y], [u, v], [x, v]])


def orient(boxes, yaw_deg):
    """World bounds for indexing plus exact footprints for contacts, rendering and cuts."""
    rotation = basis(yaw_deg)[:2, :2]
    bounds, quads = [], []
    for box in boxes:
        q = corners(box) @ rotation
        bounds.append([*q.min(0).tolist(), box[2], *q.max(0).tolist(), *box[5:]])
        quads.append(q.tolist())
    return bounds, quads


def intersects(box, quad, other, other_quad=None):
    """Strict positive-volume overlap via the separating axes of both rectangles."""
    from ..joinery import EPS, _overlap

    if not _overlap(box, other):
        return False
    a = np.asarray(quad) if quad is not None else corners(box)
    b = np.asarray(other_quad) if other_quad is not None else corners(other)
    axes = np.concatenate((a[1:3] - a[:2], b[1:3] - b[:2]))
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    left, right = a @ axes.T, b @ axes.T
    overlap = np.minimum(left.max(0), right.max(0)) - np.maximum(left.min(0), right.min(0))
    return bool(np.all(overlap > EPS))
