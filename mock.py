"""Two calibrated pinhole views of a moving lead vehicle on a level road."""

import math

import cv2
import numpy as np

from media import FPS, Movie, Trace

W, H = 256, 144
FOCAL = (125.0, 250.0)
HORIZON = 62
CAMERA_Y = 1.6
CAR_W, CAR_H = 2.0, 1.5


def lead_pose(t):
    # Longitudinal distance and lateral position relative to the moving ego car, metres.
    return 13 + 2.6 * math.sin(t * 0.32) + 1.4 * math.cos(t * 0.19), 0.9 * math.sin(t * 0.44)


def truth(t, camera):
    distance, lateral = lead_pose(t)
    focal = FOCAL[camera]
    x = W / 2 + focal * lateral / distance
    base = HORIZON + focal * CAMERA_Y / distance
    w, h = focal * CAR_W / distance, focal * CAR_H / distance
    return np.array([x - w / 2, base - h, x + w / 2, base], dtype=float)


def backdrop():
    image = np.zeros((H, W, 3), np.uint8)
    for y in range(HORIZON):
        image[y] = (94 + y, 158 + y // 2, 189 + y // 2)
    image[HORIZON:] = (79, 112, 83)
    cv2.fillPoly(image, [np.array([[W//2, HORIZON], [W + 72, H], [-72, H]])], (70, 78, 83))
    for side in (-1, 1):
        cv2.line(image, (W//2, HORIZON), (W//2 + side*188, H), (206, 212, 193), 2)
        for i in range(5):
            x = W // 2 + side * (40 + i*20)
            cv2.circle(image, (x, HORIZON-2), int(2+i*0.9), (65, 98, 83), -1)
    return image


def render(t, camera, background, shift, missing):
    frame = background.copy()
    focal = FOCAL[camera]
    # Markers pass every 8 metres as the ego car advances at 9 metres/second.
    for k in range(7):
        z = 1.2 + (k * 8 - t * 9) % 56
        x, y = round(W / 2 - focal * 1.65 / z), round(HORIZON + focal * CAMERA_Y / z)
        far = z + 2.4
        cv2.line(frame, (x, y), (round(W/2 - focal*1.65/far), round(HORIZON + focal*CAMERA_Y/far)),
                 (240, 215, 145), max(1, round(focal * 0.12 / z)))
    for k in range(5):
        z = 4 + (k * 13 - 9 * t) % 65
        for side in (-1, 1):
            x = round(W / 2 + side * focal * 4.8 / z)
            top = round(HORIZON + focal * (CAMERA_Y-0.9) / z)
            base = round(HORIZON + focal * CAMERA_Y / z)
            cv2.line(frame, (x, top), (x, base), (207, 218, 209), max(1, round(focal * 0.12 / z)))
    if not missing:
        box = truth(t, camera)
        box[[0, 2]] += shift
        x0, y0, x1, y1 = np.rint(box).astype(int).tolist()
        wide, high = x1-x0, y1-y0
        cv2.ellipse(frame, ((x0+x1)//2, y1), (wide//2+1, 2), 0, 0, 360, (44, 51, 53), -1)
        for edge in (x0, x1 - 3):
            cv2.rectangle(frame, (edge, y1-3), (edge+2, y1), (36, 43, 46), -1)
        profile = np.array([(x0, y0+high//3), (x0+wide//6, y0), (x1-wide//6-1, y0),
                            (x1-1, y0+high//3), (x1-1, y1-2), (x0, y1-2)], np.int32)
        cv2.fillConvexPoly(frame, profile, (215, 49, 38))
        cv2.rectangle(frame, (x0+wide//5, y0+2), (x1-wide//5-1, y0+high//3), (51, 81, 94), -1)
        cv2.line(frame, (x0+2, y1-4), (x0+wide//4, y1-4), (255, 114, 82), 1)
        cv2.line(frame, (x1-wide//4, y1-4), (x1-2, y1-4), (255, 114, 82), 1)
        cv2.line(frame, (x0+wide*2//5, y1-4), (x1-wide*2//5, y1-4), (218, 212, 185), 1)
    return frame


def observe(view):
    # Detect the target from decoded pixels, independently of the simulated state.
    mask = cv2.inRange(view, (145, 5, 0), (255, 99, 98))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    return [[x, y, x + w, y + h]] if w * h >= 12 else []


def generate(folder, seconds, fault):
    bg = backdrop()
    start = max(2, seconds // 2)
    trace = Trace(folder, "mock", seconds, cameras=["wide", "tele"], view_size=[W, H],
                  seed=0, fixture_fault=fault, fault_start_s=start if fault != "none" else None)
    with Movie(folder / "drive.mp4", W * 2, H) as movie:
        for first in range(0, FPS * seconds, 12):
            count = min(12, FPS * seconds - first)
            for i in range(first, first + count):
                t = i / FPS
                during = start <= t < start + 4
                sample_t = start if during and fault == "freeze" else t
                frames = [render(sample_t, v, bg, 42 if during and fault == "jump" and v == 1 else 0,
                                 during and fault == "disappear" and v == 1) for v in range(2)]
                movie.add(np.concatenate(frames, axis=1))
            trace.record(count)
    trace.finish()
