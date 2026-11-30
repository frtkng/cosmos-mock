"""Assemble the four measured drives into a local report with synchronized video."""

import json
import subprocess
from contextlib import ExitStack
from pathlib import Path

import av
import cv2
import numpy as np

from compare_drives import ACTOR, CASES, NAMES, ROAD, read_pairs, summarize
from evaluate import save_csv
from media import Movie, write_json
from residential_tracks import VehicleTracks
from vision import SIZE


LABELS = (
    "Residential / continuous",
    "Residential / 10 s rewind",
    "Daytime / 10 s rewind",
    "Daytime / last-frame hold",
)


def shaded(box, others, depth):
    area = np.prod(box[2:] - box[:2])
    if area <= 0:
        return True
    for b, d in others.values():
        if d >= depth:
            continue
        intersection = np.maximum(0, np.minimum(b[2:], box[2:]) - np.maximum(b[:2], box[:2]))
        if np.prod(intersection) / area >= 0.50:
            return True
    return False


def visibility(runs, tracks):
    blocked = {}
    for case in CASES[:2]:
        previous = {v: {} for v in NAMES}
        for row in runs[case]["samples"]:
            p, v = row["source"], row["view"]
            if p not in blocked:
                blocked[p] = [
                    {a for a, (b, d) in cam.items() if shaded(b, cam, d)} for cam in tracks.project(p)
                ]
            hidden = blocked[p][NAMES.index(v)]
            if row["focus"]:
                row["focus"]["occluded"] = ACTOR in hidden
            for obs in row["vehicles"]:
                a = obs["actor"]
                obs["motion_usable"] = (
                    a is not None and a not in hidden and previous[v].get(obs["track"]) == (a, True)
                )
            previous[v] = {o["track"]: (o["actor"], o["actor"] not in hidden) for o in row["vehicles"]}


def rectangle(panel, box, color, side):
    if box is None:
        return
    x, y, w, h = ROAD
    a = np.rint((np.asarray(box) - [x, y, x, y]) * [424 / w, 186 / h, 424 / w, 186 / h]).astype(int)
    a[[0, 2]] += side * 424
    cv2.rectangle(panel, tuple(a[:2]), tuple(a[2:]), color, 1, cv2.LINE_AA)


def videos(out, runs):
    for v in NAMES:
        with ExitStack() as stack:
            clips = [stack.enter_context(av.open(str(out / c / f"{v}.mp4"))) for c in CASES]
            movie = stack.enter_context(Movie(out / f"comparison-{v}.mp4", 848, 840))
            for i, frames in enumerate(zip(*(c.decode(video=0) for c in clips), strict=True)):
                tiles = []
                stills = []
                for case, label, frame in zip(CASES, LABELS, frames, strict=True):
                    rgb = frame.to_ndarray(format="rgb24")
                    bar = np.full((24, 848, 3), (26, 36, 44), np.uint8)
                    cv2.putText(
                        bar,
                        f"{label}  /  {v}  /  {(240 + i) / 30:.3f} s",
                        (8, 17),
                        0,
                        0.48,
                        (249, 249, 246),
                        1,
                        cv2.LINE_AA,
                    )
                    tiles.append(np.vstack((bar, rgb)))
                    if i in (90, 102, 117):
                        r = next(
                            s for s in runs[case]["samples"] if s["view"] == v and s["frame"] == 240 + i
                        )
                        annotated = rgb.copy()
                        focus = r["focus"]
                        for obj in r["vehicles"]:
                            rectangle(
                                annotated, obj["box"], (255, 68, 98) if obj["weak"] else (46, 206, 166), 1
                            )
                        if focus and focus.get("expected") is not None and not focus.get("occluded"):
                            rectangle(annotated, focus["expected"], (255, 208, 37), 0)
                        stills.append(np.vstack((bar, annotated)))
                movie.add(np.vstack(tiles))
                if stills:
                    j = 240 + i
                    cv2.imwrite(
                        str(out / f"{v}-{j}.jpg"), cv2.cvtColor(np.vstack(stills), cv2.COLOR_RGB2BGR)
                    )
            if movie.count != 120:
                raise ValueError("Comparison must cover all 120 frames from seconds 8 to 12")


def continuous_examples(out, data):
    # One example per view from the continuous clip, matched to the same source frame.
    examples = (("wide", (246, 249, 252)), ("tele", (63, 75, 87)))
    ids = {i for _, frames in examples for i in frames}
    gen = {i: pair for i, pair in enumerate(read_pairs(out / "continuous" / "drive.mp4")) if i in ids}
    wsm = {
        i: pair for i, pair in enumerate(read_pairs(out / "continuous" / "source-wsm.nut")) if i - 1 in ids
    }
    for view, frames in examples:
        v = NAMES.index(view)
        strips = []
        rows = {s["frame"]: s for s in data["samples"] if s["view"] == view}
        shared = set.intersection(*({o["track"] for o in rows[i]["vehicles"] if o["weak"]} for i in frames))
        tid = min(shared) if shared else None
        for i in frames:
            row = rows[i]
            item = next((o for o in row["vehicles"] if o["track"] == tid and o["weak"]), None)
            if item is None:
                # A repeat inference can produce other detections. Keep the location from
                # the original trial clearly unmarked when that candidate is unavailable.
                box = None
                cx, cy = 380, 235
            else:
                box = np.rint(item["box"]).astype(int)
                cx, cy = np.rint((box[:2] + box[2:]) / 2).astype(int)
            left = int(np.clip(cx - 74, 0, SIZE[0] - 148))
            top = int(np.clip(cy - 36, 0, SIZE[1] - 72))
            pieces = []
            for label, im in (("WSM", wsm[i + 1][v]), ("Generated", gen[i][v])):
                raw = im.copy()
                if box is not None:
                    cv2.rectangle(raw, tuple(box[:2]), tuple(box[2:]), (255, 195, 25), 1)
                tile = cv2.resize(raw[top : top + 72, left : left + 148], (296, 144))
                bar = np.full((22, 296, 3), (26, 36, 44), np.uint8)
                cv2.putText(
                    bar,
                    f"{view} / {i / 30:.2f}s / {label}",
                    (5, 15),
                    0,
                    0.42,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                pieces.append(np.vstack((bar, tile)))
            strips.append(np.hstack(pieces))
        cv2.imwrite(str(out / f"early-{view}.jpg"), cv2.cvtColor(np.vstack(strips), cv2.COLOR_RGB2BGR))


def bonnet(obj):
    l, t, r, b = obj["box"]
    return l < 416 < r and r - l > 416 and t > 320 and b > 400


def compare_paired_pixels(out):
    """Report decoded RGB differences in the shared road region in 8-bit intensity units."""
    continuous, rewind = (read_pairs(out / case / "drive.mp4") for case in CASES[:2])
    x, y, w, h = ROAD
    differences = {name: [] for name in NAMES}
    for first, second in zip(continuous, rewind, strict=True):
        for view, a, b in zip(NAMES, first, second, strict=True):
            differences[view].append(
                float(cv2.absdiff(a[y : y + h, x : x + w], b[y : y + h, x : x + w]).mean())
            )
    paired = {}
    for view, values in differences.items():
        if len(values) != 360:
            raise ValueError("Paired comparison requires 360 synchronized frames")
        paired[view] = {
            "mean_absolute_rgb_before_9s": round(float(np.mean(values[:270])), 4),
            "mean_absolute_rgb_from_boundary": round(float(np.mean(values[299:])), 4),
        }
    return paired


def finish(out, cache):
    runs = {c: json.loads((out / c / "observations.json").read_text(encoding="utf-8")) for c in CASES}
    for run in runs.values():
        for row in run["samples"]:
            # YOLOX sometimes returns the ego bonnet as a single, broad foreground vehicle.
            row["vehicles"] = [o for o in row["vehicles"] if not bonnet(o)]
    for c in CASES[1:]:
        for k in ("region", "instance", "image"):
            if runs[c][k] != runs[CASES[0]][k]:
                raise ValueError(f"Unexpected difference in infrastructure: {k}")
        for k in (
            "model_revision",
            "engine_revision",
            "tokenizer_revision",
            "wan_revision",
            "seed",
            "view_size",
            "fps",
            "cameras",
            "history_latents",
            "torch",
            "cuda",
            "gpu",
        ):
            if runs[c]["run"][k] != runs[CASES[0]]["run"][k]:
                raise ValueError(f"Unexpected difference in generation conditions: {k}")
    first, other = (runs[c]["run"] for c in CASES[:2])
    for k in ("opening_sha256", "scene_prompt", "sample_archive_sha256", "source_wsm_rgb_sha256"):
        if first[k] != other[k]:
            raise ValueError(f"New-scene paired experiment differs in {k}")
    tracks = VehicleTracks(cache)
    visibility(runs, tracks)
    poses = tracks.poses[0][:390, :3, 3]
    geo = dict(
        path_m=round(float(np.linalg.norm(np.diff(poses, axis=0), axis=1).sum()), 2),
        continuous_boundary_m=round(float(np.linalg.norm(poses[300] - poses[299])), 4),
        rewind_boundary_m=round(float(np.linalg.norm(poses[0] - poses[299])), 3),
    )
    stats = {}
    metrics = []
    detections = []
    focus = []
    for key, data in runs.items():
        stats[key] = {}
        for v in NAMES:
            rows = [s for s in data["samples"] if s["view"] == v]
            stats[key][v] = {}
            for title, window in (
                ("all", rows),
                ("before", [s for s in rows if 240 <= s["frame"] < 299]),
                ("after", [s for s in rows if s["frame"] >= 299]),
            ):
                result = summarize(window)
                stats[key][v][title] = result
                metrics.append(dict(case=key, view=v, window=title, **result))
            for row in rows:
                base = dict(
                    case=key,
                    view=v,
                    frame=row["frame"],
                    time_s=round(row["frame"] / 30, 4),
                    source_frame=row["source"],
                )
                detections.extend(dict(**base, **vehicle) for vehicle in row["vehicles"])
                if row["focus"]:
                    f = row["focus"]
                    focus.append(
                        dict(
                            **base,
                            source_box=f["expected"],
                            tracked=f["track_box"],
                            best=f["best_box"],
                            iou=f["lead_iou"],
                            split=f["two_boxes"],
                            occluded=f.get("occluded", False),
                        )
                    )
    # CSV schemas stay the same across old clips (no 3D actor IDs) and new clips.
    for o in detections:
        o.setdefault("motion_usable", None)
    for name, values in (("metrics", metrics), ("detections", detections), ("focus", focus)):
        save_csv(out / (name + ".csv"), values)
    videos(out, runs)
    continuous_examples(out, runs["continuous"])
    project = Path(__file__).resolve().parent
    if (project / "REVISION").is_file():
        rev = (project / "REVISION").read_text(encoding="utf-8").strip()
    else:
        try:
            rev = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=project, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            rev = None
    result = dict(
        scene_geometry=geo,
        paired_pixels=compare_paired_pixels(out),
        metrics=stats,
        revision=rev,
        runs={k: {f: v for f, v in d.items() if f != "samples"} for k, d in runs.items()},
    )
    write_json(out / "comparison.json", result)
    template = (project / "continuous-report.html.in").read_text(encoding="utf-8")
    blob = json.dumps(result, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    (out / "index.html").write_text(template.replace("__DATA__", blob), encoding="utf-8")
    print(out.resolve() / "index.html", flush=True)
