"""Render a recorded two-camera trajectory and audit the exact controls read by Sim-Auto."""

import hashlib
import json
import zipfile
from fractions import Fraction

import av
import numpy as np

from assets import CAMERAS, RESIDENTIAL, RESIDENTIAL_REV, RESIDENTIAL_ZIP_SHA, fetch, sha
from media import FPS, Movie, write_json
from vision import PERIOD, SIZE


def scene_archive(cache):
    url = (
        f"https://huggingface.co/datasets/nvidia/omni-dreams-scenes/resolve/{RESIDENTIAL_REV}"
        f"/scenes/synthetic-first-frames/{RESIDENTIAL}.zip"
    )
    return fetch(url, cache / (RESIDENTIAL + ".zip"), RESIDENTIAL_ZIP_SHA)


def frame_indices(start, end, source_count, ending):
    if not 0 <= start < end:
        raise ValueError(f"Invalid control range [{start}, {end})")
    idx = np.arange(start, end)
    if ending == "continuous":
        if end > source_count:
            raise ValueError(f"Control range ends at {end}, beyond {source_count} recorded frames")
        return idx
    if source_count < PERIOD:
        raise ValueError(f"A 10-second control needs at least {PERIOD} recorded frames")
    if ending == "loop":
        return idx % PERIOD
    if ending == "hold":
        return np.minimum(idx, PERIOD - 1)
    raise ValueError(f"Invalid WSM ending {ending}")


def render_inputs(folder, cache, horizon, ending):
    from cosmos3_nano_sim_auto.impl.conditioning.ludus_controls import open_clip

    archive = scene_archive(cache)
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            dest = (cache / member.filename).resolve()
            if not dest.is_relative_to((cache / RESIDENTIAL).resolve()):
                raise ValueError("Unexpected path in the prepared scene")
        source.extractall(cache)
    root = (cache / RESIDENTIAL).resolve()
    meta = json.loads((root / "scene.json").read_text(encoding="utf-8"))
    sample = json.loads((root / "sample.json").read_text(encoding="utf-8"))
    count = max(390, horizon) if ending == "continuous" else 390
    if count > meta["frames"]:
        raise ValueError(f"Only {meta['frames']} poses exist in this scene")
    renderer = open_clip(root, CAMERAS, wanted=count, requested_fps=FPS)
    controls = np.empty((2, count, SIZE[1], SIZE[0], 3), dtype=np.uint8)
    digest = hashlib.sha256()
    with (
        av.open(str(folder / "source-wsm.nut"), "w", format="nut") as lossless,
        Movie(folder / "controls.mp4", SIZE[0] * 2, SIZE[1]) as preview,
    ):
        stream = lossless.add_stream("ffv1", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = SIZE[0] * 2, SIZE[1], "bgr0"
        stream.codec_context.thread_count = 2
        for start in range(0, count, 8):
            end = min(count, start + 8)
            frames = renderer.render(start, end).reshape(2, end - start, SIZE[1], SIZE[0], 3)
            controls[:, start:end] = frames.cpu().numpy()
            for i in range(start, end):
                pair = np.hstack(controls[:, i])
                digest.update(pair.tobytes())
                frame = av.VideoFrame.from_ndarray(pair, format="rgb24")
                frame.pts, frame.time_base = i, Fraction(1, FPS)
                for packet in stream.encode(frame):
                    lossless.mux(packet)
                preview.add(pair)
        for packet in stream.encode():
            lossless.mux(packet)
    paths = [root / "initial_rgb" / (name + ".png") for name in CAMERAS]
    details = dict(
        scene=RESIDENTIAL,
        sample_revision=RESIDENTIAL_REV,
        source_clip_id=meta["source_clip_id"],
        source_frames=count,
        recorded_pose_count=meta["frames"],
        source_start_us=int(meta["start_us"]),
        source_wsm_rgb_sha256=digest.hexdigest(),
        opening_sha256=[sha(p) for p in paths],
        opening_type="NVIDIA FirstFrameGen, one scene-aligned RGB PNG per camera",
        sample_archive_sha256=RESIDENTIAL_ZIP_SHA,
        scene_prompt=sample["prompt"],
    )
    return controls, paths, details


def audit_capture(folder, *, save=True):
    from evaluate import trace_ok

    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    target, count = run["target_frames"], run["source_frames"]
    calls = json.loads((folder / "control-indices.json").read_text(encoding="utf-8"))
    actual = []
    for entry in calls:
        if entry["requested_start"] != len(actual):
            raise ValueError("Noncontiguous WSM request")
        actual.extend(entry["source_indices"])
    wanted = frame_indices(0, 1 + 4 * ((target + 3) // 4), count, run["wsm_end"])
    if actual != wanted.tolist() or not trace_ok(folder, run):
        raise ValueError("Control indices or latent rollout history differ from the requested experiment")
    digest = hashlib.sha256()
    duplicate_frames = [0, 0]
    for name, total in (("drive.mp4", target), ("source-wsm.nut", count)):
        with av.open(str(folder / name)) as video:
            stream = video.streams.video[0]
            if (stream.width, stream.height, stream.average_rate) != (SIZE[0] * 2, SIZE[1], FPS):
                raise ValueError(f"Invalid geometry or FPS in {name}")
            seen = 0
            previous = None
            for i, frame in enumerate(video.decode(stream)):
                if frame.pts is None or frame.pts * frame.time_base != Fraction(i, FPS):
                    raise ValueError(f"Nonsequential PTS in {name} at frame {i}")
                if name == "source-wsm.nut":
                    rgb = frame.to_ndarray(format="rgb24")
                    digest.update(rgb.tobytes())
                    if previous is not None:
                        for v, (a, b) in enumerate(zip(np.hsplit(rgb, 2), np.hsplit(previous, 2))):
                            duplicate_frames[v] += int(np.array_equal(a, b))
                    previous = rgb
                seen += 1
            if seen != total:
                raise ValueError(f"Expected {total} frames in {name}, got {seen}")
    if digest.hexdigest() != run["source_wsm_rgb_sha256"]:
        raise ValueError("Decoded WSM archive differs from the tensor source")
    summary = dict(
        verdict="CAPTURED",
        mode="cosmos",
        seconds=run["seconds"],
        frames=target,
        source_frames=count,
        source_indices_count=len(actual),
        source_indices_min=min(actual),
        source_indices_max=max(actual),
        source_indices_rewinds=sum(a > b for a, b in zip(actual, actual[1:])),
        source_indices_holds=sum(a == b for a, b in zip(actual, actual[1:])),
        source_identical_neighbors_wide_tele=duplicate_frames,
        trace_valid=True,
        pts_errors=0,
    )
    if not save:
        return summary
    write_json(folder / "report.json", summary)
    (folder / "report.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>住宅街の走行映像</title>'
        f"<h1>住宅街の走行映像（{run['wsm_end']}）</h1><p>広角・望遠の {target} 枚を復号しました。"
        "以下の入力映像は元の連続記録です。実際に使った番号は入力履歴にあります。</p>"
        '<video controls style="width:min(100%,1100px)" src="drive.mp4"></video>'
        '<p><a href="controls.mp4">連続WSM</a> ／ <a href="control-indices.json">入力履歴</a>'
        ' ／ <a href="report.json">収録検証</a></p>',
        encoding="utf-8",
    )
    return summary
