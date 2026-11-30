import csv
import json
import math
from collections import Counter
from pathlib import Path

import av
import cv2
import numpy as np

import mock
from assets import CAMERAS, ENGINE_REV, MODEL, MODEL_REV, RESIDENTIAL, RESIDENTIAL_REV, SAMPLE_REV
from media import FPS, write_json
from vision import DriveReference, PERIOD, SIZE, match

# Exploratory thresholds, fixed before examining generated Cosmos video.
LIMITS = {"min_iou": 0.25, "max_scale_log_error": 0.55, "max_motion_error_widths": 1.0,
          "static_luma_delta": 0.10, "freeze_frames": 30, "cut_luma_delta": 38.0,
          "min_detector_reference_hits_of_10": 8, "max_iou_drop": 0.20, "repeat_luma_delta": 1.0}


def trace_ok(folder, manifest):
    count = chunks = 0
    latent = 1
    last_control = 0
    target = manifest["seconds"] * FPS
    if manifest["mode"] == "cosmos":
        residential = manifest.get("scene") == RESIDENTIAL
        ending = manifest.get("wsm_end", "loop")
        if ending not in (("loop","hold","continuous") if residential else ("loop","hold")):
            return False
        identity = dict(model=MODEL, model_revision=MODEL_REV, engine_revision=ENGINE_REV,
                        sample_revision=RESIDENTIAL_REV if residential else SAMPLE_REV,
                        cameras=list(CAMERAS), view_size=list(SIZE), period_frames=None if ending=="continuous" else PERIOD,
                        control_offset=1, initial_frames_discarded=1, seed=0)
        if any(manifest.get(k) != v for k, v in identity.items()):
            return False
    for line in (folder / "chunks.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        n = row["count"]
        if (row["session"] != manifest["session"] or row["chunk"] != chunks or row["first"] != count or
                not isinstance(n, int) or n < 1):
            return False
        if manifest["mode"] == "cosmos":
            end = row["latent_to"]
            raw = (end - latent) * 4 + int(chunks == 0)
            if (row["latent_from"] != latent or end <= latent or row["passes"] != 4 or
                    row["raw_frames"] != raw or n != min(target - count, raw - int(chunks == 0)) or
                    row["control_until"] < max(end, last_control) or row["memory_tokens"] <= 0 or
                    row["clean_pass"] != (count + n < target)):
                return False
            latent, last_control = end, row["control_until"]
        count += n
        chunks += 1
    return (count == target == manifest["target_frames"] == manifest.get("frames_written") and
            chunks == manifest.get("chunks"))


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def luma_thumbnail(frame):
    if frame.format.name != "yuv420p":
        frame = frame.reformat(format="yuv420p")
    plane = frame.planes[0]
    pixels = np.frombuffer(plane, np.uint8).reshape(plane.height, plane.line_size)[:, :frame.width]
    return cv2.resize(pixels, (160, 48), interpolation=cv2.INTER_AREA)


def audit(folder, cache):
    from report import write_report
    folder = Path(folder)
    manifest = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    mode = manifest["mode"]
    if mode not in {"cosmos", "mock"}:
        raise ValueError(f"Unrecognized source {mode}")
    seconds = manifest["seconds"]
    target = seconds * FPS
    cv2.setNumThreads(3)
    wsm_end = manifest.get("wsm_end", "loop")
    reference = DriveReference(cache, manifest["control_offset"], wsm_end) if mode == "cosmos" else None
    looping = reference is not None and wsm_end == "loop"
    samples, events = [], []
    window_deltas = [0.0] * math.ceil(seconds / 4)
    last = None
    last_positions = None
    freeze = [0, 0]
    active = {}

    def mark(kind, view, index, duration=1):
        # Fuse adjacent frames / consecutive one-second samples of the same finding.
        key = kind, view
        stop = min(target, index + duration)
        previous = active.get(key)
        if previous and index <= previous[0]:
            stop = max(previous[0], stop)
            event = previous[1]
        else:
            event = {"kind": kind, "view": view, "start": round(index / FPS, 3)}
            events.append(event)
        event["end"] = round(stop / FPS, 3)
        active[key] = (stop, event)

    try:
        trace_valid = trace_ok(folder, manifest)
    except (OSError, KeyError, ValueError, TypeError):
        trace_valid = False
    pts_errors = 0
    seam_count = seam_cuts = read = 0
    cycle_samples = {}
    repeat_run = [0, 0]
    with av.open(str(folder / "drive.mp4")) as video:
        stream = video.streams.video[0]
        width, height = manifest["view_size"]
        header_ok = (len(video.streams.video) == 1 and stream.average_rate == FPS and stream.width == width * 2
                     and stream.height == height and manifest["fps"] == FPS)
        for index, frame in enumerate(video.decode(stream)):
            read += 1
            if frame.pts is None or frame.pts * frame.time_base * FPS != index:
                pts_errors += 1
            if index >= target or not header_ok:
                continue
            small = luma_thumbnail(frame)
            seam = looping and (index + manifest["control_offset"]) % PERIOD == 0
            if seam:
                seam_count += 1
            if last is not None:
                difference = cv2.absdiff(small, last)
                for v, part in enumerate(np.hsplit(difference, 2)):
                    delta = float(np.mean(part))
                    win = index // (FPS * 4)
                    window_deltas[win] = max(window_deltas[win], delta)
                    freeze[v] = freeze[v] + 1 if delta < LIMITS["static_luma_delta"] else 0
                    if freeze[v] == LIMITS["freeze_frames"]:
                        mark("freeze", v, index - freeze[v] + 1, freeze[v])
                    elif freeze[v] > LIMITS["freeze_frames"]:
                        mark("freeze", v, index)
                    if delta > LIMITS["cut_luma_delta"]:
                        if seam:
                            seam_cuts += 1
                        else:
                            mark("cut", v, index)
            last = small
            if index % FPS:
                continue
            t = index // FPS
            if looping:
                phase = index % PERIOD
                old = cycle_samples.get(phase)
                if old is not None:
                    for v, delta in enumerate(np.hsplit(cv2.absdiff(small, old), 2)):
                        nearly_same = float(delta.mean()) < LIMITS["repeat_luma_delta"]
                        repeat_run[v] = repeat_run[v] + 1 if nearly_same else 0
                        if repeat_run[v] == PERIOD // FPS:
                            mark("cycle_replay", v, index-PERIOD+FPS, PERIOD)
                        elif repeat_run[v] > PERIOD // FPS:
                            mark("cycle_replay", v, index, FPS)
                cycle_samples[phase] = small
            views = np.hsplit(frame.to_ndarray(format="rgb24"), 2)
            scores, scales, positions = [], [], []
            coordinates = {}
            for v, view in enumerate(views):
                expected, candidates = (reference.observe(index, v, view) if reference else
                                        (mock.truth(t, v), mock.observe(view)))
                found, score = match(candidates, expected)
                scores.append(round(score, 4))
                camera = ("wide", "tele")[v]
                for source, box in (("expected", expected), ("detected", found)):
                    for axis, value in zip(("x0", "y0", "x1", "y1"), box if box is not None else [None]*4):
                        coordinates[f"{camera}_{source}_{axis}"] = None if value is None else round(float(value), 2)
                if found is None or score < LIMITS["min_iou"]:
                    mark("position_or_missing", v, index, FPS)
                    scales.append(None)
                    positions.append(None)
                else:
                    expected_w = expected[2] - expected[0]
                    scales.append((found[2] - found[0]) / expected_w)
                    # Subtract expected image motion before comparing successive samples.
                    positions.append(((found[:2]+found[2:]) - (expected[:2]+expected[2:])) / (2 * expected_w))
                    same_cycle = not looping or index % PERIOD != 0
                    if last_positions and last_positions[v] is not None and same_cycle:
                        if np.linalg.norm(positions[v] - last_positions[v]) > LIMITS["max_motion_error_widths"]:
                            mark("motion", v, index, FPS)
            cross = None
            if None not in scales:
                cross = round(abs(math.log(scales[1] / scales[0])), 4)
                if cross > LIMITS["max_scale_log_error"]:
                    mark("cross_view_size", "both", index, FPS)
            last_positions = positions
            samples.append(dict(second=t, wide_iou=scores[0], tele_iou=scores[1], cross_log_error=cross,
                                **coordinates))
    integrity = header_ok and trace_valid and read == target and pts_errors == 0 and len(samples) == seconds
    calibrated = reference is None or all(reference.calibrated)
    drift = None
    if len(samples) >= 600:
        drift = {key: round(float(np.median([r[key] for r in samples[:300]]) -
                                 np.median([r[key] for r in samples[-300:]])), 4)
                 for key in ("wide_iou", "tele_iou")}
        for v, drop in enumerate(drift.values()):
            if drop > LIMITS["max_iou_drop"]:
                mark("drift", v, (seconds-300)*FPS, 300*FPS)
    # Short or incomplete media never earns a one-hour result.
    if not integrity:
        verdict = "INVALID"
    elif not calibrated:
        verdict = "INCONCLUSIVE"
    elif events:
        verdict = "REVIEW"
    else:
        verdict = "WITHIN_LIMITS"
    windows = []
    for s in range(0, len(samples), 4):
        group = samples[s:s+4]
        windows.append({"start_s": s, "end_s": s+len(group),
                        "wide_iou": round(sum(r["wide_iou"] for r in group)/len(group), 4),
                        "tele_iou": round(sum(r["tele_iou"] for r in group)/len(group), 4),
                        "max_luma_delta": round(window_deltas[s//4], 3)})
    minutes = []
    for s in range(0, len(samples), 60):
        group = samples[s:s+60]
        minutes.append({"start_s": s, "end_s": s+len(group),
                        "wide_iou": round(float(np.mean([r["wide_iou"] for r in group])), 4),
                        "tele_iou": round(float(np.mean([r["tele_iou"] for r in group])), 4),
                        "flagged": any(e["start"] < s+len(group) and e["end"] > s for e in events)})
    report = dict(verdict=verdict, mode=mode, seconds=seconds, fps=FPS, frames=read,
                  one_hour_coverage=bool(seconds == 3600 and integrity), integrity=bool(integrity),
                  trace_valid=trace_valid, pts_errors=pts_errors, header_ok=header_ok, samples=len(samples),
                  calibrated=calibrated, reference_iou=reference.reference_iou if reference else None,
                  baseline_minus_tail_iou=drift, input_seams=seam_count, seam_view_cuts=seam_cuts,
                  thresholds=LIMITS, events=sorted(events, key=lambda e:e["start"]), minutes=minutes,
                  event_counts=dict(Counter(e["kind"] for e in events)), run=manifest)
    save_csv(folder / "samples.csv", samples)
    save_csv(folder / "windows-4s.csv", windows)
    save_csv(folder / "minutes.csv", minutes)
    write_json(folder / "report.json", report)
    write_report(folder, report)
    return report
