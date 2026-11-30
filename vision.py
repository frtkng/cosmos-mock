"""Measure the lead vehicle in generated RGB against the corresponding WSM cuboid."""

from pathlib import Path

import av
import cv2
import numpy as np

from assets import detector_file, sample_files
from media import FPS

SIZE = (832, 480)
PERIOD = 300


def control_phase(index, wsm_end):
    if wsm_end == "loop":
        return index % PERIOD
    if wsm_end == "hold":
        return np.minimum(index, PERIOD - 1)
    raise ValueError(f"Unknown WSM ending: {wsm_end}")


def overlap(box, reference):
    a, b = np.asarray(box), np.asarray(reference)
    inter = float(np.prod(np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))))
    return inter / max(1.0, np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - inter)


def match(candidates, expected):
    if not candidates:
        return None, 0.0
    box = max(candidates, key=lambda item: overlap(item, expected))
    return np.asarray(box, dtype=float), float(overlap(box, expected))


def decoded(path, *, stride=1, offset=0):
    with av.open(str(path)) as video:
        if video.streams.video[0].average_rate != FPS:
            raise ValueError(f"Source rate mismatch in {path}")
        count = 0
        for i, frame in enumerate(video.decode(video=0)):
            if frame.pts is None or frame.pts * frame.time_base * FPS != i:
                raise ValueError(f"Source PTS mismatch at {i} in {path}")
            count += 1
            if i % stride == offset:
                yield frame.reformat(width=SIZE[0], height=SIZE[1], format="rgb24").to_ndarray()
        if count != PERIOD:
            raise ValueError(f"Source has {count} frames, expected {PERIOD}")


def wsm_box(image):
    # The rear face of this particular lead vehicle is light blue in the published
    # daytime WSM. Nearby opposing vehicles mainly show dark blue front faces.
    mask = cv2.inRange(image, (76, 130, 169), (122, 184, 225))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    choices = [s for s, center in zip(stats[1:], centers[1:], strict=True)
               if 0.46 * SIZE[0] < center[0] < 0.65 * SIZE[0] and s[1] > 200 and s[4] >= 45]
    if not choices:
        raise ValueError("The pinned lead-car WSM annotation is missing")
    x, y, w, h, _ = max(choices, key=lambda s: s[4]).tolist()
    return np.array([x, y, x + w, y + h], dtype=float)


class VehicleDetector:
    def __init__(self, path):
        self.net = cv2.dnn.readNetFromONNX(str(path))
        grids, strides = [], []
        for stride in (8, 16, 32):
            side = 640 // stride
            y, x = np.mgrid[:side, :side]
            grids.append(np.stack([x, y], axis=-1).reshape(-1, 2))
            strides.extend([stride] * side * side)
        self.grid = np.concatenate(grids)
        self.strides = np.array(strides)[:, None]

    def boxes(self, image, camera):
        # A fixed central road crop preserves detail for the distant wide-angle car.
        # Its position is independent of the WSM box used later for matching.
        area = (290, 252, 260, 184) if camera == 0 else (180, 210, 500, 260)
        return self.boxes_in(image, area)

    def boxes_in(self, image, area):
        x, y, w, h = area
        crop = image[y:y+h, x:x+w]
        scale = min(640 / w, 640 / h)
        rw, rh = round(w * scale), round(h * scale)
        padded = np.full((640, 640, 3), 114, np.uint8)
        padded[:rh, :rw] = cv2.resize(crop, (rw, rh))
        self.net.setInput(cv2.dnn.blobFromImage(padded))
        pred = self.net.forward()[0]
        classes = pred[:, 5:].argmax(axis=1)
        scores = pred[:, 4] * pred[np.arange(len(pred)), 5 + classes]
        use = np.isin(classes, (2, 5, 7)) & (scores >= 0.25)
        if not use.any():
            return []
        wh = np.exp(pred[use, 2:4]) * self.strides[use] / scale
        center = (pred[use, :2] + self.grid[use]) * self.strides[use] / scale + [x, y]
        xy = center - wh / 2
        keep = cv2.dnn.NMSBoxes(np.c_[xy, wh].tolist(), scores[use].tolist(), 0.24, 0.50)
        return np.c_[xy, xy + wh][np.asarray(keep, dtype=int).reshape(-1)].tolist()


class DriveReference:
    def __init__(self, cache, offset=1, wsm_end="loop"):
        paths = sample_files(Path(cache))
        self.detector = VehicleDetector(detector_file(Path(cache)))
        self.offset, self.wsm_end = offset, wsm_end
        self.boxes = [{i: wsm_box(rgb) for i, rgb in enumerate(decoded(path))
                       if i % FPS == offset or (wsm_end == "hold" and i == PERIOD - 1)}
                      for path in paths["wsm"]]
        self.reference_iou = []
        for camera, path in enumerate(paths["rgb"]):
            scores = [round(match(self.detector.boxes(rgb, camera), self.boxes[camera][k * FPS + offset])[1], 4)
                      for k, rgb in enumerate(decoded(path, stride=FPS, offset=offset))]
            self.reference_iou.append(scores)
        self.calibrated = [sum(x >= 0.25 for x in scores) >= 8 for scores in self.reference_iou]

    def observe(self, frame_index, camera, view):
        phase = control_phase(frame_index + self.offset, self.wsm_end)
        return self.boxes[camera][phase], self.detector.boxes(view, camera)
