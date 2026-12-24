"""Generate a calibrated RGB-D scan of adjoining rooms using only NumPy and Pillow.

python examples/synthetic_scan.py --output work/synthetic
vbotscene plan --scan work/synthetic --output work/plan
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

COLORS = ((69, 132, 130), (190, 110, 81), (76, 102, 139), (167, 130, 61))


def geometry(rooms):
    """Axis-aligned boxes in metres, with open doorways along the X axis."""
    wall = (223, 225, 219)
    length = 6 * rooms
    yield (-0.1, -3, -0.1), (length + 0.1, 3, 0), (188, 161, 132)
    yield (-0.1, -3, 2.8), (length + 0.1, 3, 2.9), (248, 246, 241)
    for y in (-3.1, 3):
        yield (-0.1, y, 0), (length + 0.1, y + 0.1, 2.8), wall
    for x in (-0.1, length):
        yield (x, -3, 0), (x + 0.1, 3, 2.8), wall
    for x in range(6, length, 6):
        for y0, y1, z in ((-3, -0.8, 0), (0.8, 3, 0), (-0.8, 0.8, 2.2)):
            yield (x - 0.06, y0, z), (x + 0.06, y1, 2.8), wall
    # A tall cabinet and a low bench distinguish the rooms from the walls.
    for i, color in enumerate(COLORS[:rooms]):
        x = 6 * i + 3
        yield (x - 1.7, 2.4, 0), (x, 2.98, 2.1), color
        yield (x, -2.96, 0), (x + 2.2, -2.2, 0.55), color


def trajectory(rooms):
    for center in range(3, 6 * rooms, 6):
        # Follow a circle facing the tangent, then look ahead down the centre aisle.
        for angle in np.linspace(np.pi, 3 * np.pi, 18, endpoint=False):
            yield camera(center + 1.35 * np.cos(angle), 1.35 * np.sin(angle), angle + np.pi / 2)
        for dx in (0, 1.5, 2.5):
            yield camera(center + dx, 0, 0)


def camera(x, y, yaw):
    """OpenCV camera-to-world transform with a downward tilt in a Z-up world."""
    tilt = np.deg2rad(14)
    right = np.array([np.sin(yaw), -np.cos(yaw), 0])
    forward = np.array([np.cos(yaw) * np.cos(tilt), np.sin(yaw) * np.cos(tilt), -np.sin(tilt)])
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
    pose[:3, 3] = (x, y, 1.45)
    return pose


def render(pose, rays, boxes):
    # Camera rays have Z=1. The nearest intersection parameter is axial depth.
    origin = pose[:3, 3]
    direction = rays @ pose[:3, :3].T
    inverse = 1 / np.where(np.abs(direction) < 1e-10, 1e-10, direction)
    depth = np.full(rays.shape[:2], np.inf, dtype=np.float32)
    rgb = np.zeros(rays.shape, dtype=np.uint8)
    for low, high, color in boxes:
        a = (low - origin) * inverse
        b = (high - origin) * inverse
        near = np.minimum(a, b).max(axis=2)
        far = np.maximum(a, b).min(axis=2)
        hit = (near > 0) & (near <= far) & (near < depth)
        depth[hit] = near[hit]
        rgb[hit] = color
    if not np.isfinite(depth).all():
        raise ValueError("A ray escaped the synthetic shell")
    light = np.clip(1.06 - 0.045 * depth, 0.55, 1)
    return depth, (rgb * light[..., None]).astype(np.uint8)


def generate(output, rooms):
    width, height = 160, 96
    intrinsics = np.array([[86, 0, (width - 1) / 2], [0, 86, (height - 1) / 2], [0, 0, 1]])
    v, u = np.indices((height, width))
    rays = np.stack((u, v, np.ones_like(u)), axis=-1) @ np.linalg.inv(intrinsics).T
    boxes = list(geometry(rooms))
    poses = np.array(list(trajectory(rooms)))
    z = np.empty((len(poses), height, width), dtype=np.float32)
    output.mkdir(parents=True, exist_ok=False)
    (output / "rgb").mkdir()
    for i, pose in enumerate(poses):
        z[i], rgb = render(pose, rays, boxes)
        Image.fromarray(rgb).save(output / "rgb" / f"{i:04d}.jpg", quality=95)

    # Reject both endpoints of depth jumps at occlusion boundaries.
    valid = np.ones(z.shape, dtype=bool)
    for axis in (1, 2):
        d = z.swapaxes(-1, axis)
        mask = valid.swapaxes(-1, axis)
        jump = np.abs(np.diff(d)) > 0.05 * np.minimum(d[..., :-1], d[..., 1:])
        mask[..., :-1] &= ~jump
        mask[..., 1:] &= ~jump
    K = np.broadcast_to(intrinsics, (len(poses), 3, 3))
    np.savez_compressed(output / "scan.npz", poses=poses, K=K, z=z, valid=valid)
    print(f"Created {len(poses)} synthetic RGB-D views in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New scan directory")
    parser.add_argument("--rooms", type=int, choices=range(1, len(COLORS) + 1), default=4)
    args = parser.parse_args()
    generate(args.output, args.rooms)
