# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["av==16.1.0", "numpy==2.2.6", "opencv-python-headless==4.12.0.88"]
# ///
"""Compare a 12-second loop rollout and a matched last-WSM-frame hold on the CPU."""

import argparse
import json
import subprocess
from contextlib import ExitStack
from pathlib import Path

import av
import cv2
import numpy as np

from assets import CAMERAS, DIGESTS, SAMPLE_REV, detector_file, sample_files, sha
from evaluate import save_csv, trace_ok
from media import FPS, Movie, write_json
from vision import PERIOD, SIZE, VehicleDetector, control_phase, decoded, match, overlap, wsm_box


START = 8 * FPS
END = 12 * FPS
ANCHOR = 282  # 9.4 s, before the 288..303 chunk containing the WSM change.
SAMPLES = set(range(START, END, 3)) | {298, 299, 359}
VIEWS = ("wide", "tele")
MODES = ("loop", "hold")
ROAD = ((250, 245, 610, 407), (132, 191, 732, 461))
TILE = (480, 216)


def road(image, view):
    x, y, r, b = ROAD[view]
    return cv2.resize(image[y:b, x:r], TILE, interpolation=cv2.INTER_LINEAR)


def panel(label, image):
    bar = np.full((26, image.shape[1], 3), (24, 32, 43), np.uint8)
    cv2.putText(bar, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (246, 249, 250), 1, cv2.LINE_AA)
    return np.vstack((bar, image))


def save_image(path, image):
    success, data = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                                 [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not success:
        raise ValueError(f"Unable to encode {path}")
    path.write_bytes(data.tobytes())


def read_sources(cache, detector):
    paths = sample_files(cache)
    shown = {(i + 1) % PERIOD for i in range(START, END)}
    measured = {(i + 1) % PERIOD for i in SAMPLES} | {PERIOD - 1}
    maps, scenes, expected, counts = [{} for _ in VIEWS], [{} for _ in VIEWS], [], []
    for v in range(len(VIEWS)):
        boxes, detections = [], {}
        for i, image in enumerate(decoded(paths["wsm"][v])):
            boxes.append(wsm_box(image))
            if i in shown:
                maps[v][i] = road(image, v)
        for i, image in enumerate(decoded(paths["rgb"][v])):
            if i in shown:
                scenes[v][i] = road(image, v)
            if i in measured:
                detections[i] = len(detector.boxes(image, v))
        expected.append(np.array(boxes))
        counts.append(detections)
    return maps, scenes, expected, counts


def compare_geometry(boxes):
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    normal = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    return dict(last_box=boxes[-1].astype(int).tolist(), first_box=boxes[0].astype(int).tolist(),
                normal_pairs=len(normal), median_px=round(float(np.median(normal)), 3),
                p95_px=round(float(np.percentile(normal, 95)), 3), max_px=round(float(normal.max()), 3),
                wrap_px=round(float(np.linalg.norm(centers[0] - centers[-1])), 3))


def rounded(box):
    return None if box is None else np.asarray(box).round(2).tolist()


def observe(boxes, expected, previous, frame):
    best, score = match(boxes, expected)
    track = None
    if frame == ANCHOR and score >= 0.25:
        track = best
    elif frame > ANCHOR and previous is not None:
        candidate, association = match(boxes, previous)
        if association >= 0.30:
            track = candidate
    mutual = float(overlap(track, best)) if track is not None and best is not None else None
    return dict(detections=len(boxes), lead_iou=round(score, 4), best_box=rounded(best),
                track_box=rounded(track), track_best_iou=None if mutual is None else round(mutual, 4),
                two_boxes=bool(mutual is not None and mutual < 0.10 and score >= 0.25)), track


def outline(image, box, color):
    if box is not None:
        l, t, r, b = np.rint(box).astype(int)
        cv2.rectangle(image, (l,t), (r,b), color, 2, cv2.LINE_AA)


def load_pair(folders):
    result = {}
    for mode, folder in folders.items():
        run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        if (run["mode"] != "cosmos" or run.get("wsm_end", "loop") != mode or run["seconds"] != 12
                or not trace_ok(folder, run)):
            raise ValueError(f"Expected a complete 12-second {mode} rollout at {folder}")
        result[mode] = run
    for field in ("model_revision", "sample_revision", "engine_revision", "tokenizer_revision", "wan_revision",
                  "captions", "seed", "cameras", "view_size", "fps", "control_offset", "gpu", "torch", "cuda"):
        if result["loop"][field] != result["hold"][field]:
            raise ValueError(f"Comparison differs in {field}")
    return result


def job_details(folders, runs):
    details = {}
    for mode, folder in folders.items():
        request = json.loads((folder / "request.json").read_text(encoding="utf-8"))
        service = json.loads((folder / "sagemaker.json").read_text(encoding="utf-8"))
        if service["TrainingJobStatus"] != "Completed" or service["TrainingJobName"] != request["job"]:
            raise ValueError(f"Training job records do not describe a completed run at {folder}")
        config = service["ResourceConfig"]
        instance = config.get("SelectedInstanceType") or config["InstanceType"]
        details[mode] = dict(job=request["job"], region=request["region"], instance=instance,
                             image=request["image"], bundle_sha256=request["bundle_sha256"],
                             usd_per_hour=request["hourly_usd_by_instance"][instance],
                             billable_seconds=service["BillableTimeInSeconds"], sha256_mp4=sha(folder/"drive.mp4"),
                             runtime_minutes_limit=request["max_minutes"], run=runs[mode])
    for field in ("image", "instance"):
        if details["loop"][field] != details["hold"][field]:
            raise ValueError(f"Comparison jobs differ in {field}")
    return details


def analyze(folders, cache, out):
    details = job_details(folders, load_pair(folders))
    out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(3)
    detector = VehicleDetector(detector_file(cache))
    maps, scenes, expected, reference_counts = read_sources(cache, detector)
    geometry = {view: compare_geometry(expected[v]) for v, view in enumerate(VIEWS)}
    edge = [np.hstack([panel(f"{view} / WSM {p}", maps[v][p]) for p in (299, 0)])
            for v, view in enumerate(VIEWS)]
    save_image(out / "wsm-edge.jpg", np.vstack(edge))
    tracks = {(v, m): None for v in range(len(VIEWS)) for m in MODES}
    samples, diffs = [], []
    with ExitStack() as stack:
        readers = [stack.enter_context(av.open(str(folders[m] / "drive.mp4"))) for m in MODES]
        for reader in readers:
            stream = reader.streams.video[0]
            if (stream.width, stream.height, stream.average_rate) != (2 * SIZE[0], SIZE[1], FPS):
                raise ValueError("Unexpected output geometry or frame rate")
        writers = [stack.enter_context(Movie(out / f"{view}-comparison.mp4", TILE[0] * 2, (TILE[1]+26)*2))
                   for view in VIEWS]
        for i, pair in enumerate(zip(*(r.decode(video=0) for r in readers), strict=True)):
            if any(f.pts is None or f.pts * f.time_base * FPS != i for f in pair):
                raise ValueError(f"Misaligned PTS at {i}")
            videos = {m: np.hsplit(f.to_ndarray(format="rgb24"), 2) for m, f in zip(MODES, pair)}
            deltas = [cv2.absdiff(videos["loop"][v], videos["hold"][v]) for v in range(len(VIEWS))]
            diffs.append(dict(frame=i, **{v: round(float(d.mean()), 5) for v, d in zip(VIEWS, deltas)}))
            if i < START:
                continue
            phases = {m: int(control_phase(i+1,m)) for m in MODES}
            p = phases["loop"]
            for v, view in enumerate(VIEWS):
                gen = {m: videos[m][v] for m in MODES}
                images = [panel(f"Loop WSM / frame {p}", maps[v][p]),
                          panel(f"Recorded RGB / same source frame {p}", scenes[v][p]),
                          panel(f"Generated: loop / {i/FPS:.3f} s", road(gen["loop"], v)),
                          panel(f"Generated: hold / WSM {phases['hold']}", road(gen["hold"], v))]
                writers[v].add(np.vstack((np.hstack(images[:2]), np.hstack(images[2:]))))
                if i not in SAMPLES:
                    continue
                for m in MODES:
                    phase = phases[m]
                    boxes = detector.boxes(gen[m], v)
                    observation, tracks[v,m] = observe(boxes, expected[v][phase], tracks[v,m], i)
                    row = dict(frame=i, time_s=round(i/FPS, 4), view=view, ending=m, phase=phase,
                               recorded_detections=reference_counts[v][phase],
                               expected_box=rounded(expected[v][phase]), **observation)
                    samples.append(row)
                    if i == 330:
                        marked = gen[m].copy()
                        qualified = row["best_box"] if row["lead_iou"] >= 0.25 else None
                        for box, color in ((row["expected_box"], (0, 230, 240)),
                                           (row["track_box"], (255, 145, 0)), (qualified, (235, 65, 150))):
                            outline(marked, box, color)
                        save_image(out / f"{view}-{m}-11s.jpg",
                                   panel(f"{view} / {m} / 11.000 s", road(marked, v)))
    if len(diffs) != END:
        raise ValueError(f"Expected {END} paired frames, got {len(diffs)}")
    save_csv(out / "vehicle-samples.csv", samples)
    save_csv(out / "paired-frame-differences.csv", diffs)
    intervals = {name: {view: round(float(np.mean([d[view] for d in diffs[a:b]])), 5) for view in VIEWS}
                 for name, a, b in (("before_chunk", 0, 288), ("chunk_before_wrap", 288, 299),
                                    ("after_wrap", 299, END))}
    project = Path(__file__).resolve().parent
    revision_file = project / "REVISION"
    revision = revision_file.read_text(encoding="utf-8").strip() if revision_file.is_file() else None
    if (project / ".git").exists():
        try:
            revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=project,
                                               text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    result = dict(geometry=geometry, sample_revision=SAMPLE_REV, source_sha256=DIGESTS,
                  cameras=CAMERAS, run_details=details, paired_mean_rgb_difference=intervals,
                  analysis_revision=revision, output_frame_for_last_source=298, output_frame_at_wrap=299,
                  anchor_frame=ANCHOR, samples=samples)
    write_json(out / "comparison.json", result)
    template = Path(__file__).with_name("wsm-report.html.in").read_text(encoding="utf-8")
    data = json.dumps(result, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    (out / "index.html").write_text(template.replace("__COMPARISON_JSON__", data), encoding="utf-8")
    print(out.resolve() / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loop", type=Path, required=True, help="Original SageMaker results")
    parser.add_argument("--hold", type=Path, required=True, help="Matched last-frame-hold results")
    parser.add_argument("--cache", type=Path, default=Path(".sim-auto-cache"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    analyze({"loop": args.loop, "hold": args.hold}, args.cache, args.out)
