"""Project the prepared scene's labeled vehicles into its calibrated front cameras."""

import itertools
import json
import zipfile
from pathlib import Path

import numpy as np

from assets import CAMERAS, RESIDENTIAL
from residential import scene_archive
from vision import SIZE


CORNERS = np.array(list(itertools.product((-0.5, 0.5), repeat=3)))
VEHICLE_COLORS = {(0, 46, 136), (204, 55, 0)}  # Ludus Car and Truck front-face palette.


class Lens:
    def __init__(self, values):
        self.center = np.array(values[:2])
        self.native = np.array(values[2:4])
        radius = np.linalg.norm(np.maximum(self.center, self.native - self.center))
        distances = np.linspace(0, radius, 200)
        angles = np.polynomial.polynomial.polyval(distances, values[4:10])
        if values[10] != 1 or values[11:] != [1, 0, 0]:
            raise ValueError("Unexpected distortion model for this pinned camera rig")
        self.forward = np.polynomial.polynomial.polyfit(angles[angles > 1e-6], distances[angles > 1e-6], 5)
        self.forward[0] = 0

    def box(self, points, pose):
        xyz = (points - pose[:3, 3]) @ pose[:3, :3]
        if xyz[:, 2].min() <= 0.1 or xyz[:, 2].min() > 200:
            return None
        radial = np.linalg.norm(xyz[:, :2], axis=1)
        theta = np.arctan2(radial, xyz[:, 2])
        radius = np.polynomial.polynomial.polyval(theta, self.forward)
        uv = (self.center + xyz[:, :2] * (radius / np.maximum(radial, 1e-9))[:, None]) * SIZE / self.native
        box = np.r_[uv.min(axis=0), uv.max(axis=0)]
        if np.any(box[2:] < 0) or np.any(box[:2] >= SIZE):
            return None
        return np.clip(box, (0, 0, 0, 0), (*SIZE, *SIZE)), float(xyz[:, 2].mean())


def interpolate_orientation(a, b, t):
    dot = float(np.dot(a, b))
    if dot < 0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        q = (1 - t) * a + t * b
    else:
        angle = np.arccos(np.clip(dot, -1, 1))
        q = (np.sin((1 - t) * angle) * a + np.sin(t * angle) * b) / np.sin(angle)
    return q / np.linalg.norm(q)


class VehicleTracks:
    def __init__(self, cache):
        with zipfile.ZipFile(scene_archive(Path(cache))) as archive:

            def read(name):
                return json.loads(archive.read(f"{RESIDENTIAL}/{name}.json"))

            scene, poses, groups = read("scene"), read("poses"), read("tracks")
        self.lenses = [Lens(scene["cameras"][k]["intrinsics"]) for k in CAMERAS]
        self.poses = [np.array(poses[k]) for k in CAMERAS]
        self.start = int(scene["start_us"])
        self.source_fps = scene["frames"] * 1e6 / (int(scene["end_us"]) - self.start)
        moving = next(g["tracks"] for g in groups if g["prim"] == 5)
        self.actors = {}
        for index, t in enumerate(moving):
            if tuple(np.rint(np.array(t["colors"][:3]) * 255).astype(int)) not in VEHICLE_COLORS:
                continue
            self.actors[index] = (
                np.array(t["timestamps_us"], dtype=np.int64),
                np.array(t["translations"]),
                np.array(t["quaternions_xyzw"]),
                CORNERS * np.array(t["scale"]),
            )

    def project(self, frame):
        stamp = self.start + round(frame * 1e6 / self.source_fps)
        views = [{}, {}]
        for index, (stamps, centers, quats, offsets) in self.actors.items():
            if not stamps[0] <= stamp <= stamps[-1]:
                continue
            hi = min(np.searchsorted(stamps, stamp), len(stamps) - 1)
            lo = max(0, hi - 1)
            frac = (stamp - stamps[lo]) / max(1, stamps[hi] - stamps[lo])
            q = interpolate_orientation(quats[lo], quats[hi], frac)
            center = (1 - frac) * centers[lo] + frac * centers[hi]
            vec = q[:3]
            world = center + offsets + 2 * np.cross(vec, np.cross(vec, offsets) + q[3] * offsets)
            for view, lens in enumerate(self.lenses):
                projected = lens.box(world, self.poses[view][frame])
                if projected is not None:
                    views[view][index] = projected
        return views
