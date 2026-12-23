"""Pixel measurements, global occupancy and view selection for the authoring loop."""

from functools import cached_property
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw

from ..reference import center_ground
from ..scan import Scan as CalibratedScan
from .evidence import vertical_runs


def jpeg(image):
    stream = BytesIO()
    image.save(stream, format="JPEG", quality=95, subsampling=0)
    return stream.getvalue()


def index(i, count):
    if type(i) is not int or not 0 <= i < count:
        raise ValueError(f"Expected an index between 0 and {count - 1}")
    return i


def _codes(cells):
    """Pack signed voxel triples for fast row-wise set operations."""
    return np.ascontiguousarray(cells, dtype="<i4").view("V12").ravel()


class Scan(CalibratedScan):
    pitch = 0.09

    def __init__(self, root, *, normalize_ground=False):
        super().__init__(root)
        if not self.valid.any():
            raise ValueError("Expected at least one measured depth pixel")
        if normalize_ground:
            center_ground(self)
        self.unproject = self.poses[:, :3, :3] @ np.linalg.inv(self.K)
        self.centers, self.cells = self._occupancy()

    def _world(self, i, x, y):
        rays = np.column_stack((x, y, np.ones_like(x))) @ self.unproject[i].T
        return self.eyes[i] + rays * self.z[i, y, x, None]

    @cached_property
    def low_surfaces(self):
        """Independent evidence about absolute Z, including possible horizontal furniture."""
        levels = []
        for i in range(self.n):
            # Exclude uncertain depth boundaries from both tangents of the local plane.
            start = max(2, self.height // 2)
            v, u = np.nonzero(self.valid[i, start:-3:4, 3:-3:4])
            y, x = start + 4 * v, 3 + 4 * u
            good = (
                self.valid[i, y, x - 2]
                & self.valid[i, y, x + 2]
                & self.valid[i, y - 2, x]
                & self.valid[i, y + 2, x]
            )
            x, y = x[good], y[good]
            if len(x) < 50:
                continue
            dx = self._world(i, x + 2, y) - self._world(i, x - 2, y)
            dy = self._world(i, x, y + 2) - self._world(i, x, y - 2)
            normal = np.cross(dx, dy)
            flat = np.abs(normal[:, 2]) > 0.95 * np.linalg.norm(normal, axis=1)
            z = self._world(i, x[flat], y[flat])[:, 2]
            low = z[z <= self.eyes[i, 2] - 0.28]
            if len(low) >= 50:
                levels.append((i, float(np.quantile(low, 0.2))))
        if not levels:
            return dict(frames=0)
        # Each frame has one vote. Show the spread and original observations as well as the median.
        z = np.array([height for _, height in levels])
        p10, median, p90 = np.quantile(z, [0.1, 0.5, 0.9])
        examples = {}
        for value in (p10, median, p90):
            i, h = levels[np.argmin(np.abs(z - value))]
            examples[i] = round(h, 3)
        return dict(
            frames=len(levels),
            median_z_m=round(float(median), 3),
            p10_p90_m=[round(float(p10), 3), round(float(p90), 3)],
            frame_z_m=list(map(list, examples.items())),
        )

    def _occupancy(self):
        views = []
        for i in range(self.n):
            y, x = np.nonzero(self.valid[i])
            cells = np.floor(self._world(i, x, y) / self.pitch)
            views.append(np.unique(_codes(cells)))
        codes, inverse = np.unique(np.concatenate(views), return_inverse=True)
        offsets = np.cumsum([len(v) for v in views])
        cells = np.split(inverse.ravel(), offsets[:-1])
        centers = (codes.view("<i4").reshape(-1, 3) + 0.5) * self.pitch
        return centers, cells

    def coverage(self, seen, limit=8):
        remaining = np.ones(len(self.centers), bool)
        for i in seen:
            remaining[self.cells[i]] = False
        fraction = round(1.0 - float(remaining.mean()), 3)
        candidates = []
        for _ in range(limit):
            added = [int(remaining[c].sum()) for c in self.cells]
            i = int(np.argmax(added))
            if not added[i]:
                break
            candidates.append(
                dict(
                    frame=i,
                    new_cells=added[i],
                    xyz=self.eyes[i].round(3).tolist(),
                    forward=self.poses[i, :3, 2].round(3).tolist(),
                )
            )
            remaining[self.cells[i]] = False
        return dict(seen_fraction=fraction, greedy_next_views=candidates)

    def measure(self, i, uv):
        index(i, self.n)
        xy = np.asarray(uv)
        if (
            xy.ndim != 2
            or xy.shape[1] != 2
            or xy.dtype.kind not in "iu"
            or (xy < 0).any()
            or (xy >= [self.width, self.height]).any()
        ):
            raise ValueError("Use in-frame integer [u,v] pixels")
        x, y = xy.T
        valid = self.valid[i, y, x]
        result = [None] * len(x)
        xyz = self._world(i, x[valid], y[valid]).round(4)
        for j, point in zip(np.flatnonzero(valid), xyz, strict=False):
            result[j] = point.tolist()
        return result

    def photo(self, i):
        index(i, self.n)
        path = self.photos / f"{i:04d}.jpg"
        buf = path.read_bytes()
        with Image.open(BytesIO(buf)) as img:
            if img.format != "JPEG" or img.size != (self.width, self.height) or img.getexif():
                raise ValueError("Expected an aligned JPEG without EXIF metadata")
            img.verify()
        uv = [
            [int((x + 0.5) * self.width / 4), int((y + 0.5) * self.height / 3)]
            for y in range(3)
            for x in range(4)
        ]
        pose = dict(
            frame=i, K=self.K[i].tolist(), c2w=self.poses[i].tolist(), uv=uv, xyz=self.measure(i, uv)
        )
        return pose, buf

    def region(self, bounds):
        low, high = np.asarray(bounds, float).reshape(2, 3)
        if not np.isfinite([low, high]).all() or not np.all(high > low):
            raise ValueError("Expected finite [xmin,ymin,zmin,xmax,ymax,zmax]")
        keep = ((self.centers >= low) & (self.centers < high)).all(axis=1)
        points = self.centers[keep]
        hits = [int(keep[v].sum()) for v in self.cells]
        return dict(
            occupied_cells=len(points),
            xyz_quantiles_10_50_90=(
                np.quantile(points, [0.1, 0.5, 0.9], axis=0).round(3).tolist() if len(points) else []
            ),
            cameras_by_visible_cells=[
                [int(i), hits[i]] for i in np.argsort(-np.asarray(hits))[:8] if hits[i]
            ],
        )

    def plan(self, mask=None):
        """Top view of distinct measured cells, retaining an explicit metric origin."""
        centers = self.centers if mask is None else self.centers[mask]
        extent = np.vstack((centers[:, :2], self.eyes[:, :2]))
        low = np.floor(extent.min(0)).astype(int)
        high = np.ceil(extent.max(0)).astype(int)
        span = np.maximum(high - low, 1)
        scale = 800 / span.max()
        width, height = np.ceil(span * scale).astype(int)

        def xy(p):
            return (
                np.rint([36 + (p[0] - low[0]) * scale, 14 + (high[1] - p[1]) * scale])
                .astype(int)
                .tolist()
            )

        im = Image.new("RGB", (int(width + 72), int(height + 48)), "white")
        draw = ImageDraw.Draw(im)
        step = max(1, int(np.ceil(36 / scale)))
        for x in range(low[0], high[0] + 1, step):
            u, v = xy([x, low[1]])
            draw.line((u, 14, u, v), "#d2dbe0")
            draw.text((u - 4, v + 5), str(x), fill="black")
        for y in range(low[1], high[1] + 1, step):
            u, v = xy([low[0], y])
            draw.line((u, v, 36 + width, v), "#d2dbe0")
            draw.text((4, v - 6), str(y), fill="black")
        cells, counts = np.unique(centers[:, :2], axis=0, return_counts=True)
        radius = max(0, int(scale * self.pitch / 2))
        for p, c in zip(cells, counts, strict=False):
            x, y = xy(p)
            ink = int(max(35, 227 - c * 10))
            draw.rectangle((x - radius, y - radius, x + radius, y + radius), (ink,) * 3)
        if self.n >= 2:
            draw.line([tuple(xy(p)) for p in self.eyes], "#df4636", width=2)
        return jpeg(im)

    def describe(self):
        z, counts = np.unique(self.centers[:, 2], return_counts=True)
        peaks = [[round(float(z[i]), 3), int(counts[i])] for i in np.argsort(-counts)[:16]]
        track = np.unique(np.linspace(0, self.n - 1, min(20, self.n)).round().astype(int))
        return dict(
            frames=self.n,
            ground_reference=dict(
                applied=getattr(self, "ground", {}).get("applied", False),
                spread_m=getattr(self, "ground", {}).get("spread_m"),
            ),
            image_wh=[self.width, self.height],
            world_min=self.centers.min(0).round(3).tolist(),
            world_max=self.centers.max(0).round(3).tolist(),
            pitch_m=self.pitch,
            occupied=len(self.centers),
            high_coverage_z_counts=peaks,
            low_horizontal_surfaces=self.low_surfaces,
            vertical_run_columns=[
                "tangent",
                "normal_coordinate",
                "start",
                "end",
                "median_low_z",
                "median_high_z",
            ],
            vertical_runs=vertical_runs(self.centers, self.pitch),
            track=[[int(i), *self.eyes[i].round(3).tolist()] for i in track],
            **self.coverage(set(), 12),
        )
