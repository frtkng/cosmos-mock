import json
import time
import uuid
from fractions import Fraction

import av

FPS = 30


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


class Movie:
    """One presentation timestamp per jointly produced pair of views."""

    def __init__(self, path, width, height):
        self.path = path
        self.temp = path.with_suffix(".partial.mp4")
        self.container = av.open(str(self.temp), "w", options={"movflags": "+faststart"})
        self.stream = self.container.add_stream("libx264", rate=FPS)
        self.stream.width, self.stream.height = width, height
        self.stream.pix_fmt = "yuv420p"
        self.stream.codec_context.thread_count = 2
        self.stream.options = {"preset": "veryfast", "crf": "21", "g": "60"}
        self.count = 0

    def add(self, rgb):
        if rgb.shape != (self.stream.height, self.stream.width, 3) or rgb.dtype.name != "uint8":
            raise ValueError(f"Invalid RGB frame {rgb.shape}, {rgb.dtype}")
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        frame.pts, frame.time_base = self.count, Fraction(1, FPS)
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.count += 1

    def __enter__(self):
        return self

    def __exit__(self, exc, *_):
        try:
            if exc is None:
                for packet in self.stream.encode():
                    self.container.mux(packet)
        finally:
            self.container.close()
        if exc is None:
            self.temp.replace(self.path)


class Trace:
    def __init__(self, folder, mode, seconds, **settings):
        self.folder = folder
        self.started = time.monotonic()
        self.run_id = uuid.uuid4().hex
        self.chunk = self.count = 0
        self.handle = (folder / "chunks.jsonl").open("x", encoding="utf-8", buffering=1)
        self.manifest = dict(mode=mode, session=self.run_id, fps=FPS, seconds=seconds,
                             target_frames=seconds * FPS, **settings)
        write_json(folder / "run.json", self.manifest)

    def record(self, count, **fields):
        row = dict(session=self.run_id, chunk=self.chunk, first=self.count, count=count, **fields)
        self.handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        self.chunk += 1
        self.count += count
        if self.chunk == 1 or self.count // (FPS * 60) != row["first"] // (FPS * 60):
            print(f"Generated {self.count}/{self.manifest['target_frames']} frames", flush=True)

    def finish(self):
        self.handle.close()
        if self.count != self.manifest["target_frames"]:
            raise RuntimeError("Rollout stopped before its target")
        self.manifest.update(frames_written=self.count, chunks=self.chunk,
                             generation_wall_seconds=round(time.monotonic() - self.started, 3))
        write_json(self.folder / "run.json", self.manifest)
