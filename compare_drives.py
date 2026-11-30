# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["av==16.1.0", "numpy==2.2.6", "opencv-python-headless==4.12.0.88"]
# ///
"""Measure vehicle support and image motion in the continuous and comparison rollouts."""

import argparse
import json
import shutil
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from assets import RESIDENTIAL, detector_file, sample_files, sha
from evaluate import trace_ok
from inspect_wsm import observe
from media import FPS, Movie, write_json
from residential import audit_capture
from residential_tracks import VehicleTracks
from vision import SIZE, VehicleDetector, decoded, overlap, wsm_box


CASES = ("continuous", "residential-loop", "previous-loop", "previous-hold")
SCENES = {c: (RESIDENTIAL if c in CASES[:2] else "daytime_scene") for c in CASES}
ENDINGS = dict(zip(CASES, ("continuous", "loop", "loop", "hold")))
NAMES = ("wide", "tele")
ROAD = (60, 144, 712, 312)
FOCUS = ((277, 166, 287, 146), (95, 128, 465, 220))
SAMPLES = set(range(0, 360, 3)) | {298, 299, 359}
ANCHOR = 282
ACTOR = 77  # Selected from the source annotations, before inspecting the generated video.


def phase(case, i):
    if case == "continuous":
        return i + 1
    return min(i + 1, 299) if case == "previous-hold" else (i + 1) % 300


def read_pairs(path):
    with av.open(str(path)) as movie:
        stream = movie.streams.video[0]
        if (stream.width, stream.height, stream.average_rate) != (2 * SIZE[0], SIZE[1], FPS):
            raise ValueError(f"Unexpected video geometry: {path}")
        for i, f in enumerate(movie.decode(stream)):
            if f.pts * f.time_base != Fraction(i, FPS):
                raise ValueError(f"Invalid PTS in {path} at {i}")
            yield np.hsplit(f.to_ndarray(format="rgb24"), 2)


def source_pairs(folder, cache, case):
    if SCENES[case] == RESIDENTIAL:
        yield from read_pairs(folder / "source-wsm.nut")
    else:
        paths = sample_files(cache)["wsm"]
        yield from zip(*(decoded(p) for p in paths), strict=True)


def vehicle_mask(rgb):
    # Ludus uses blue gradients for cars and orange gradients for trucks/buses.
    # Channel margins admit antialiased edges and the older sample's MP4 compression.
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    return ((b >= 88) & (b - r >= 45) & (b - g >= 18)) | (
        (r >= 142) & (r - g >= 36) & (g - b >= 22) & (b < 115)
    )


def support(mask, box):
    b = np.array(box)
    lo, hi = b[:2], b[2:]
    x, y = np.floor(lo + 0.2 * (hi - lo)).astype(int)
    r, d = np.ceil(hi - 0.2 * (hi - lo)).astype(int)
    return float(mask[y:d, x:r].mean())


def inside(box, area=ROAD):
    x, y, w, h = area
    l, t, r, b = box
    return r - l >= 12 and b - t >= 10 and l >= x + 2 and t >= y + 2 and r <= x + w - 2 and b <= y + h - 2


def assign(left, right, threshold):
    pairs = sorted(((overlap(a, b), i, j) for i, a in left.items() for j, b in right.items()), reverse=True)
    result = {}
    used = set()
    for score, i, j in pairs:
        if score < threshold:
            break
        if i not in result and j not in used:
            result[i] = j
            used.add(j)
    return result


def center(box):
    box = np.asarray(box)
    return (box[:2] + box[2:]) / 2


def eligible_actors(boxes):
    return {
        a: b
        for a, (b, depth) in boxes.items()
        if inside(b)
        and all(
            overlap(b, other) < 0.4
            for other_id, (other, dist) in boxes.items()
            if other_id != a and dist < depth
        )
    }


def road_tile(rgb):
    x, y, w, h = ROAD
    return cv2.resize(rgb[y : y + h, x : x + w], (424, 186), interpolation=cv2.INTER_AREA)


def load_controls(folder, cache, case, tracks):
    frames = {}
    needed = {phase(case, i) for i in SAMPLES}
    shown = {phase(case, i) for i in range(240, 360)}
    for p, views in enumerate(source_pairs(folder, cache, case)):
        if p not in needed and p not in shown:
            continue
        entry = {}
        if p in needed:
            entry["masks"] = [vehicle_mask(im) for im in views]
            if tracks is None:
                entry["focus"] = [wsm_box(im) for im in views]
                entry["actors"] = [{}, {}]
            else:
                boxes = tracks.project(p)
                entry["focus"] = [v[ACTOR][0] if ACTOR in v else None for v in boxes]
                entry["actors"] = [eligible_actors(v) for v in boxes]
        if p in shown:
            entry["tiles"] = [road_tile(im) for im in views]
        frames[p] = entry
    return frames


def copy_recording(folder, out):
    for name in (
        "drive.mp4",
        "controls.mp4",
        "run.json",
        "chunks.jsonl",
        "sagemaker.json",
        "request.json",
        "report.json",
        "source-wsm.nut",
        "control-indices.json",
    ):
        src, dst = folder / name, out / name
        if src.is_file() and src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)


def measure(folder, cache, case, out):
    from contextlib import ExitStack

    folder, out, cache = Path(folder), Path(out), Path(cache)
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if (
        run.get("scene", "daytime_scene") != SCENES[case]
        or run.get("wsm_end", "loop") != ENDINGS[case]
        or run["frames_written"] != 360
        or not trace_ok(folder, run)
    ):
        raise ValueError(f"Unexpected run for {case}")
    new = SCENES[case] == RESIDENTIAL
    capture = (
        audit_capture(folder, save=False)
        if new
        else json.loads((folder / "report.json").read_text(encoding="utf-8"))
    )
    tracks = VehicleTracks(cache) if new else None
    controls = load_controls(folder, cache, case, tracks)
    detector = VehicleDetector(detector_file(cache))
    out.mkdir(parents=True, exist_ok=True)
    copy_recording(folder, out)
    rows = []
    prev = [{}, {}]
    seq = [0, 0]
    focus_track = [None, None]
    old_ids = [{}, {}]
    old_phase = None
    old_frame = None
    with ExitStack() as stack:
        writers = [stack.enter_context(Movie(out / f"{v}.mp4", 848, 186)) for v in NAMES]
        for i, views in enumerate(read_pairs(folder / "drive.mp4")):
            p = phase(case, i)
            if i not in SAMPLES and i < 240:
                continue
            source = controls[p]
            for v, im in enumerate(views):
                if i >= 240:
                    writers[v].add(np.hstack((source["tiles"][v], road_tile(im))))
                if i not in SAMPLES:
                    continue
                boxes = {k: np.asarray(b) for k, b in enumerate(detector.boxes_in(im, ROAD)) if inside(b)}
                mapped = assign(boxes, prev[v], 0.30)
                current = {}
                for k, b in boxes.items():
                    if k not in mapped:
                        seq[v] += 1
                        mapped[k] = seq[v]
                    current[mapped[k]] = b
                actors = source["actors"][v]
                chosen = assign(current, actors, 0.25)
                obs = []
                for k, b in current.items():
                    a = chosen.get(k)
                    flow = None
                    if a is not None and k in old_ids[v] and old_ids[v][k][0] == a and p > old_phase:
                        oldb, oldref = old_ids[v][k][1:]
                        residual = (center(b) - center(oldb)) - (center(actors[a]) - center(oldref))
                        flow = float(
                            np.linalg.norm(residual) / max(12, oldref[2] - oldref[0]) * 3 / (i - old_frame)
                        )
                    occ = support(source["masks"][v], b)
                    obs.append(
                        dict(
                            track=k,
                            box=b.round(2).tolist(),
                            wsm_coverage=round(occ, 4),
                            weak=bool(occ < 0.10),
                            actor=a,
                            residual_widths_per_100ms=round(flow, 4) if flow is not None else None,
                        )
                    )
                old_ids[v] = {k: (a, current[k], actors[a]) for k, a in chosen.items()}
                prev[v] = current
                anchor = None
                if i >= ANCHOR:
                    expected = source["focus"][v]
                    found = detector.boxes_in(im, FOCUS[v]) if new else detector.boxes(im, v)
                    if expected is not None:
                        anchor, focus_track[v] = observe(found, expected, focus_track[v], i)
                        anchor["expected"] = np.asarray(expected).round(2).tolist()
                    else:
                        from vision import match

                        track = focus_track[v]
                        if track is not None:
                            candidate, score = match(found, track)
                            track = candidate if score >= 0.30 else None
                        focus_track[v] = track
                        anchor = dict(
                            expected=None,
                            track_box=None if track is None else track.round(2).tolist(),
                            best_box=None,
                            lead_iou=None,
                            two_boxes=None,
                        )
                rows.append(dict(frame=i, view=NAMES[v], source=p, vehicles=obs, focus=anchor))
            if i in SAMPLES:
                old_phase, old_frame = p, i
    if len(rows) != 2 * len(SAMPLES):
        raise ValueError("Incomplete vehicle observations")
    req = json.loads((folder / "request.json").read_text(encoding="utf-8"))
    svc = json.loads((folder / "sagemaker.json").read_text(encoding="utf-8"))
    if svc["TrainingJobStatus"] != "Completed":
        raise ValueError("Unfinished AWS job")
    machine = svc["ResourceConfig"].get("SelectedInstanceType") or svc["ResourceConfig"]["InstanceType"]
    data = dict(
        case=case,
        job=req["job"],
        region=req["region"],
        instance=machine,
        image=req["image"],
        usd_per_hour=req["hourly_usd_by_instance"][machine],
        billable_seconds=svc["BillableTimeInSeconds"],
        mp4_sha256=sha(folder / "drive.mp4"),
        run=run,
        capture={
            k: capture.get(k)
            for k in (
                "frames",
                "pts_errors",
                "source_indices_rewinds",
                "source_indices_holds",
                "source_identical_neighbors_wide_tele",
            )
        },
        samples=rows,
    )
    write_json(out / "observations.json", data)
    print(f"{case} {len(rows)} camera/timestamp observations", flush=True)


def summarize(rows):
    weak = total = 0
    distinct = visible = hits = track_same = occluded = 0
    residual = []
    episodes = []
    active = {}
    for r in rows:
        i = r["frame"]
        present = {v["track"] for v in r["vehicles"] if v["weak"]}
        for k in set(active) - present:
            episodes.append(active.pop(k))
        for v in r["vehicles"]:
            total += 1
            weak += int(v["weak"])
            if v["weak"]:
                a = active.setdefault(v["track"], [i, i, v["track"]])
                a[1] = i
            if v["residual_widths_per_100ms"] is not None and v.get("motion_usable", True):
                residual.append(v["residual_widths_per_100ms"])
        f = r["focus"]
        if f and f.get("occluded"):
            occluded += 1
        if f and f["expected"] is not None and not f.get("occluded"):
            visible += 1
            hits += int(f["lead_iou"] >= 0.25)
            distinct += int(f["two_boxes"])
            track_same += int(f.get("track_best_iou") == 1.0 and f["lead_iou"] >= 0.25)
    episodes.extend(active.values())
    sustained = [e for e in episodes if e[1] - e[0] >= 6]
    return dict(
        samples=len(rows),
        candidates=total,
        weak=weak,
        weak_percent=round(100 * weak / total, 1) if total else None,
        sustained=sustained,
        focus_visible=visible,
        focus_hits=hits,
        focus_separate=distinct,
        focus_same=track_same,
        focus_occluded=occluded,
        movement_pairs=len(residual),
        large_residuals=sum(x > 0.5 for x in residual),
        max_residual=round(max(residual), 3) if residual else None,
    )


if __name__ == "__main__":
    from drive_report import finish

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".sim-auto-cache"))
    parser.add_argument("--out", type=Path, required=True)
    for case in CASES:
        parser.add_argument("--" + case, dest=case, type=Path)
    parser.add_argument("--finish-only", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if not args.finish_only:
        supplied = False
        for case in CASES:
            folder = getattr(args, case)
            if folder:
                measure(folder, args.cache, case, args.out / case)
                supplied = True
        if not supplied:
            parser.error("Supply at least one result folder or --finish-only")
    if args.finish_only or all((args.out / c / "observations.json").is_file() for c in CASES):
        finish(args.out, args.cache)
