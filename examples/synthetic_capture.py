"""Generate a metric video capture with known COLMAP cameras and aligned depth.

python examples/synthetic_capture.py --output work/capture --rooms 2
vitascene prepare --input work/capture --output work/scan
vitascene check --scan work/scan
vitascene plan --scan work/scan --output work/plan
"""

import argparse
import csv
import io
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from . import synthetic_scan
else:
    import synthetic_scan


def extrinsics(pose):
    """Convert camera-to-world to a COLMAP quaternion and translation."""
    R = pose[:3, :3].T
    t = -R @ pose[:3, 3]
    # For a unit Hamilton quaternion q, this matrix is 4 q q^T - I.
    # The principal eigenvector remains well defined at 180 degrees.
    m = np.empty((4, 4))
    m[0, 0] = np.trace(R)
    m[0, 1:] = m[1:, 0] = [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]
    m[1:, 1:] = R + R.T - np.eye(3) * m[0, 0]
    q = np.linalg.eigh(m)[1][:, -1]
    return np.r_[-q if q[0] < 0 else q, t]


def export(scan, output):
    with np.load(scan / "scan.npz", allow_pickle=False) as arrays:
        poses, K, depth = arrays["poses"], arrays["K"][0], arrays["z"]
    count, height, width = depth.shape
    model = output / "sparse" / "0"
    model.mkdir(parents=True)
    (output / "depth").mkdir()
    # All views share one camera. COLMAP measures pixels from the upper-left corner.
    intrinsics = (K[0, 0], K[1, 1], K[0, 2] + 0.5, K[1, 2] + 0.5)
    params = " ".join(map(str, intrinsics))
    (model / "cameras.txt").write_text(f"1 PINHOLE {width} {height} {params}\n")
    (model / "points3D.txt").write_text("# Synthetic depth is supplied separately.\n")

    movie = cv2.VideoWriter(
        str(output / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 6, (width, height)
    )
    if not movie.isOpened():
        raise RuntimeError("This example requires an OpenCV build with an MPEG-4 encoder")
    try:
        with (
            (output / "frames.csv").open("w", newline="") as table,
            (model / "images.txt").open("w") as images,
        ):
            frames = csv.writer(table)
            frames.writerow(("image_name", "frame_index"))
            for i, pose in enumerate(poses):
                name = f"view_{i:04d}.jpg"
                photo = cv2.imread(str(scan / "rgb" / f"{i:04d}.jpg"))
                if photo is None:
                    raise ValueError(f"Could not read synthetic frame {i}")
                movie.write(photo)
                np.save(output / "depth" / f"{i:06d}.npy", depth[i])
                frames.writerow((name, i))
                values = " ".join(f"{x:.17g}" for x in extrinsics(pose))
                # The second line is empty because we have no sparse 2D tracks.
                images.write(f"{i + 1} {values} 1 {name}\n\n")
    finally:
        movie.release()
    return count


def generate(output, rooms):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new capture directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        scan = Path(temp) / "scan"
        capture = Path(temp) / "capture"
        with redirect_stdout(io.StringIO()):
            synthetic_scan.generate(scan, rooms)
        count = export(scan, capture)
        capture.rename(output)
    print(f"Created {count} video frames, COLMAP poses and depth maps in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New capture directory")
    parser.add_argument("--rooms", type=int, choices=range(1, len(synthetic_scan.COLORS) + 1), default=2)
    args = parser.parse_args()
    generate(args.output, args.rooms)
