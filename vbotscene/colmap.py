"""Prepare a calibrated scan from a video and an undistorted, metric COLMAP model."""

import csv
import json
import struct
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from .scan import Scan, valid_depth


def _frame_map(path):
    frames = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        if rows.fieldnames != ["image_name", "frame_index"]:
            raise ValueError("Expected frames.csv header image_name,frame_index")
        for row in rows:
            name, index = row["image_name"], row["frame_index"]
            if None in row or not name.strip() or not index or not index.isdecimal():
                raise ValueError(f"Invalid frames.csv row {rows.line_num}")
            if int(index) in frames:
                raise ValueError(f"Duplicate frame_index {index}")
            frames[int(index)] = name
    if not frames or len(set(frames.values())) != len(frames):
        raise ValueError("Expected distinct image names and at least one frame in frames.csv")
    return dict(sorted(frames.items()))


def _text_records(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            if path.stem == "images":
                # Each pose is followed by a keypoint line, possibly empty.
                header = line.strip().split(maxsplit=9)
                row = next(f, None)
                if len(header) != 10 or row is None:
                    raise ValueError(f"Malformed image record in {path}")
                keys = row.split()
                if len(keys) % 3:
                    raise ValueError(f"Incomplete keypoint in {path}")
                yield int(header[0]), header[1:8], int(header[8]), header[9], keys[2::3]
            elif path.stem == "cameras":
                uid, model, width, height, *params = line.split()
                yield int(uid), model, int(width), int(height), params
            else:
                uid, x, y, z, _ = line.split(maxsplit=4)
                yield int(uid), (x, y, z)


def _binary_records(path):
    """Read little-endian COLMAP records, keeping the image side of each track."""
    with path.open("rb") as f:
        size = path.stat().st_size

        def read(fmt):
            record = struct.Struct("<" + fmt)
            data = f.read(record.size)
            if len(data) != record.size:
                raise ValueError(f"Truncated COLMAP record in {path}")
            return record.unpack(data)

        def count(stride):
            (n,) = read("Q")
            if n > (size - f.tell()) // stride:
                raise ValueError(f"Invalid record length in {path}")
            return n

        for _ in range(count(1)):
            if path.stem == "images":
                uid, *pose, camera = read("i7di")
                name = bytearray()
                while (c := f.read(1)) != b"\0":
                    if not c:
                        raise ValueError(f"Truncated image name in {path}")
                    name.extend(c)
                # Each keypoint is (x, y, point3D_id). Untriangulated IDs read as -1.
                data = f.read(count(24) * 24)
                ids = np.frombuffer(data, dtype="<i8")[2::3].copy()
                yield uid, pose, camera, name.decode("utf-8"), ids
            elif path.stem == "cameras":
                uid, model_id, width, height = read("iiQQ")
                if model_id not in (0, 1):
                    raise ValueError("Undistort the model to SIMPLE_PINHOLE or PINHOLE first")
                model = ("SIMPLE_PINHOLE", "PINHOLE")[model_id]
                yield uid, model, width, height, read("3d" if model_id == 0 else "4d")
            else:
                uid, x, y, z = read("Qddd11x")  # Skip RGB and reprojection error.
                f.seek(count(8) * 8, 1)
                yield uid, (x, y, z)
        if f.tell() != size:
            raise ValueError(f"Trailing data in {path}")


def _load_model(model, names, sparse):
    suffix = ".bin" if (model / "cameras.bin").exists() else ".txt"
    read = _binary_records if suffix == ".bin" else _text_records
    cameras, views, points = {}, {}, {}
    for uid, kind, width, height, params in read(model / ("cameras" + suffix)):
        if kind == "SIMPLE_PINHOLE":
            params = [params[0], *params] if params else []
        elif kind != "PINHOLE":
            raise ValueError("Undistort the model to SIMPLE_PINHOLE or PINHOLE first")
        if len(params) != 4 or uid in cameras or uid < 0 or min(width, height) <= 0:
            raise ValueError(f"Invalid or repeated camera {uid}")
        fx, fy, cx, cy = map(float, params)
        if min(fx, fy) <= 0 or not np.isfinite([fx, fy, cx, cy]).all():
            raise ValueError(f"Invalid intrinsics for camera {uid}")
        # COLMAP places the first pixel center at (0.5, 0.5).
        K = np.array([[fx, 0, cx - 0.5], [0, fy, cy - 0.5], [0, 0, 1]])
        cameras[uid] = (height, width), K

    seen = set()
    for uid, pose, camera, name, ids in read(model / ("images" + suffix)):
        if uid < 0 or uid in seen or name in views or camera not in cameras:
            raise ValueError(f"Invalid or repeated image {uid} ({name}) or unknown camera")
        seen.add(uid)
        if name in names:
            xyz_ids = [i for i in map(int, ids) if i != -1] if sparse else []
            views[name] = (*cameras[camera], _camera_pose(pose), xyz_ids)
    missing = names - views.keys()
    if missing:
        raise ValueError(f"Unregistered COLMAP image in frames.csv: {min(missing)}")

    if sparse:
        for uid, xyz in read(model / ("points3D" + suffix)):
            if uid < 0 or uid in points:
                raise ValueError(f"Invalid or repeated point {uid}")
            points[uid] = tuple(map(float, xyz))
    return views, points


def _camera_pose(values):
    """Invert a Hamilton world-to-camera transform."""
    p = np.asarray(values, dtype=float)
    norm = np.linalg.norm(p[:4])
    if not np.isfinite(p).all() or abs(norm - 1) > 1e-3:
        raise ValueError("Expected a finite pose with a unit quaternion")
    w, x, y, z = p[:4] / norm
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    R = np.eye(3) + 2 * (w * skew + skew @ skew)
    pose = np.eye(4)
    pose[:3, :3] = R.T
    pose[:3, 3] = -R.T @ p[4:]
    return pose


def _sparse_depth(z, K, pose, ids, points):
    """Project only this view's observed landmarks and keep the nearest depth per pixel."""
    if not ids:
        return
    try:
        xyz = np.array([points[i] for i in ids])
    except KeyError as e:
        raise ValueError(f"Image references missing point {e.args[0]}") from e
    if not np.isfinite(xyz).all():
        raise ValueError("Expected finite COLMAP points")
    camera = (xyz - pose[:3, 3]) @ pose[:3, :3]
    camera = camera[camera[:, 2] > 0]
    uvz = camera @ K.T
    pixels = np.floor(uvz[:, :2] / uvz[:, 2:] + 0.5)
    inside = ((pixels >= 0) & (pixels < z.shape[::-1])).all(axis=1)
    x, y = pixels[inside].astype(int).T
    z.fill(np.inf)
    np.minimum.at(z, (y, x), camera[inside, 2])
    z[~np.isfinite(z)] = 0


def _dense_depth(path, z):
    try:
        depth = np.load(path, allow_pickle=False)
    except (EOFError, ValueError) as e:
        raise ValueError(f"Malformed NumPy depth map: {path}") from e
    if not isinstance(depth, np.ndarray) or depth.shape != z.shape or depth.dtype.kind != "f":
        raise ValueError(f"Expected floating-point axial depth in metres, shape {z.shape}: {path}")
    z[:] = depth
    z[~np.isfinite(z) | (z <= 0)] = 0


def _extract(video, frames, views, photos):
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("Install opencv-python-headless to import video") from error

    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open {video}")
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        if cap.get(cv2.CAP_PROP_ORIENTATION_AUTO) > 0:
            raise ValueError("The video decoder could not disable automatic rotation")
        cursor = 0
        for i, (index, name) in enumerate(frames.items()):
            while cursor <= index:
                ok, bgr = cap.read()
                if not ok:
                    raise ValueError(f"Cannot decode video frame {cursor} on the way to {index}")
                cursor += 1
            if bgr.shape[:2] != views[name][0]:
                raise ValueError(f"Video frame {index} dimensions disagree with camera for {name}")
            image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            image.save(photos / f"{i:04d}.jpg", quality=95, subsampling=0)
    finally:
        cap.release()


def prepare(capture: Path, output: Path) -> dict:
    """Create a new scan directory without modifying the source capture."""
    capture, output = Path(capture), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    frames = _frame_map(capture / "frames.csv")
    sparse = not (capture / "depth").exists()
    views, points = _load_model(capture / "sparse" / "0", set(frames.values()), sparse)
    shapes, K, poses, tracks = zip(*(views[name] for name in frames.values()), strict=True)
    if len(set(shapes)) != 1:
        raise ValueError("All selected frames must have the same image dimensions")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp) / "scan"
        (root / "rgb").mkdir(parents=True)
        _extract(capture / "video.mp4", frames, views, root / "rgb")
        height, width = shapes[0]
        z = np.zeros((len(frames), height, width), dtype=np.float32)
        valid = np.empty(z.shape, dtype=bool)
        for i, index in enumerate(frames):
            if sparse:
                _sparse_depth(z[i], K[i], poses[i], tracks[i], points)
                valid[i] = z[i] > 0
            else:
                _dense_depth(capture / "depth" / f"{index:06d}.npy", z[i])
                valid[i] = valid_depth(z[i])
        if not valid.any():
            raise ValueError("No measured depth pixels in the selected frames")
        scan = Scan.from_arrays(root, poses, K, z, valid)
        np.savez_compressed(root / "scan.npz", poses=scan.poses, K=scan.K, z=z, valid=valid)
        report = {
            "frames": scan.n,
            "frame_indices": list(frames),
            "width": width,
            "height": height,
            "units": "m",
            "depth_source": "sparse_tracks" if sparse else "depth",
            "valid_fraction": float(valid.mean()),
            "valid_pixels_per_frame": valid.sum(axis=(1, 2)).tolist(),
        }
        (root / "metadata.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        root.rename(output)
    return report
