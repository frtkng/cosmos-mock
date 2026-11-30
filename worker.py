"""EC2 userdata invokes this file with Ubuntu's system Python and boto3."""

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import boto3

from assets import ENGINE_REV

ROOT = Path(__file__).resolve().parent
RESULT = ROOT / "result"
CACHE = ROOT / "cache"
BUCKET = os.environ.get("LAB_BUCKET")
PREFIX = "runs/" + os.environ.get("LAB_RUN", "local") + "/"


def run(*args, cwd=ROOT, env=None, check=True):
    return subprocess.run([str(x) for x in args], cwd=cwd, env=env, check=check)


def main():
    s3 = boto3.client("s3")
    mode = os.environ["LAB_MODE"]
    seconds = os.environ["LAB_SECONDS"]
    env = dict(os.environ, PYTHONUNBUFFERED="1", HF_HOME=str(CACHE / "hf"),
               UV_CACHE_DIR=str(CACHE / "uv"), HF_HUB_DISABLE_TELEMETRY="1")

    def status(phase, **extra):
        data = dict(phase=phase, run=os.environ["LAB_RUN"], updated=datetime.now(timezone.utc).isoformat(), **extra)
        print(json.dumps(data), flush=True)
        s3.put_object(Bucket=BUCKET, Key=PREFIX+"status.json", Body=json.dumps(data).encode(),
                      ContentType="application/json")

    def upload_log():
        log = Path("/var/log/sim-auto.log")
        if log.exists():
            s3.upload_file(str(log), BUCKET, PREFIX+"worker.log")

    try:
        status("setup")
        envdir = ROOT / "tools-venv"
        run(sys.executable, "-m", "venv", envdir)
        py = envdir / "bin/python"
        run(py, "-m", "pip", "install", "--disable-pip-version-check", "uv==0.13.5", env=env)
        uv = envdir / "bin/uv"
        python312 = sys.executable if sys.version_info[:2] == (3, 12) else "3.12"
        common = ["--out", RESULT, "--cache", CACHE]
        if mode == "cosmos":
            run("apt-get", "-o", "Acquire::Retries=3", "install", "-y", "-qq", "build-essential",
                "libgl1", "libegl1", "libvulkan1", "libglib2.0-0", "libgomp1", "pkg-config", "cmake",
                "ninja-build", "yasm", "ffmpeg")
            run("nvidia-smi")
            cuda_dirs = [Path("/usr/local/cuda-13.0"), *sorted(Path("/usr/local").glob("cuda-13.*"))]
            toolkit = next(p for p in cuda_dirs if (p / "bin/nvcc").exists())
            env.update(CUDA_HOME=str(toolkit), PATH=f"{toolkit}/bin:" + env["PATH"],
                       LD_LIBRARY_PATH=f"{toolkit}/lib64:" + env.get("LD_LIBRARY_PATH", ""))
            repo = ROOT / "flashdreams"
            run("git", "init", "-q", repo)
            run("git", "fetch", "--depth=1", "https://github.com/NVIDIA/flashdreams.git", ENGINE_REV, cwd=repo)
            run("git", "checkout", "--detach", "FETCH_HEAD", cwd=repo)
            # The upstream lockfile, CUDA wheels and native Python 3.12 travel together.
            run(uv, "sync", "--frozen", "--inexact", "--python", python312,
                "--package", "flashdreams-cosmos3-nano-sim-auto", "--extra", "interactive-drive",
                "--package", "flashdreams", "--group", "cuda13", cwd=repo, env=env)
            status("generating")
            run(repo / ".venv/bin/python", ROOT / "gpu.py", "--seconds", seconds,
                "--wsm-end", os.environ.get("LAB_WSM_END", "loop"),
                "--scene", os.environ.get("LAB_SCENE","daytime"), *common, cwd=repo, env=env)
            # Persist the original footage even if the independent evaluator later fails.
            for name in ("drive.mp4", "chunks.jsonl", "run.json"):
                s3.upload_file(str(RESULT / name), BUCKET, PREFIX + name)
            action = "evaluate"
        else:
            action = "mock"
        status("evaluating" if mode == "cosmos" else "mock")
        result = run(uv, "run", "--python", python312, ROOT / "run.py", action,
                     "--seconds", seconds, *common, env=env, check=False)
        report = RESULT / "report.json"
        if result.returncode not in (0, 2, 3) or not report.is_file():
            raise RuntimeError(f"Evaluation process exited {result.returncode}")
        verdict = json.loads(report.read_text())["verdict"]
        status("uploading", verdict=verdict)
        files = sorted(p.name for p in RESULT.iterdir() if p.is_file())
        for name in files:
            if mode == "cosmos" and name in ("drive.mp4", "chunks.jsonl", "run.json"):
                continue
            s3.upload_file(str(RESULT / name), BUCKET, PREFIX + name)
        upload_log()
        status("complete", verdict=verdict, files=files + ["worker.log"])
    except Exception as exc:
        try:
            upload_log()
        finally:
            status("failed", error=str(exc))
        raise


if __name__ == "__main__":
    main()
