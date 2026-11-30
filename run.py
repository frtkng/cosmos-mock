# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["av==16.1.0", "numpy==2.2.6", "opencv-python-headless==4.12.0.88"]
# ///
"""Local fixture, reference calibration and offline evaluation entry points."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from evaluate import audit
from media import Movie, write_json
from mock import generate
from vision import DriveReference, SIZE, decoded, sample_files


def make_controls(cache, folder):
    files = sample_files(cache)
    with Movie(folder / "controls.mp4", SIZE[0] * 2, SIZE[1]) as movie:
        for views in zip(*(decoded(path) for path in files["wsm"]), strict=True):
            movie.add(np.concatenate(views, axis=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["mock", "evaluate", "calibrate"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=3600, choices=range(4, 3601), metavar="4..3600")
    parser.add_argument("--fault", choices=["none", "jump", "disappear", "freeze"], default="none")
    parser.add_argument("--cache", type=Path, default=Path(".sim-auto-cache"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action == "calibrate":
        cv2.setNumThreads(3)
        ref = DriveReference(args.cache)
        data = dict(source="Published real RGB vs. WSM, no model inference", scene="daytime_scene",
                    fps=30, source_frame_indices=list(range(1, 300, 30)),
                    iou_wide_tele=ref.reference_iou, calibrated=ref.calibrated)
        write_json(args.out / "reference-calibration.json", data)
        print(json.dumps(data))
        return 0 if all(ref.calibrated) else 3
    if args.action == "mock":
        if any(args.out.iterdir()):
            parser.error("Choose a new or empty output directory for each generation")
        generate(args.out, args.seconds, args.fault)
    manifest = json.loads((args.out / "run.json").read_text(encoding="utf-8"))
    from assets import RESIDENTIAL
    if manifest.get("scene") == RESIDENTIAL:
        from residential import audit_capture
        result = audit_capture(args.out)
        print(f"{result['verdict']}  {result['frames']} frames  {args.out / 'report.html'}")
        return 0
    if manifest["mode"] == "cosmos":
        make_controls(args.cache, args.out)
    result = audit(args.out, args.cache)
    print(f"{result['verdict']}  {result['frames']} frames  {args.out / 'report.html'}")
    return {"WITHIN_LIMITS": 0, "REVIEW": 2, "INVALID": 3, "INCONCLUSIVE": 3}[result["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
