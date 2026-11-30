"""Pinned inputs for the daytime drive. RGB is used for the opening frame and calibration."""

import hashlib
import os
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path

CAMERAS = ("camera_front_wide_120fov", "camera_front_tele_30fov")
MODEL = "nvidia/Cosmos3-Nano-Sim-Auto"
MODEL_REV = "bea7452062866fdd8eebe4c38f305d02baed3699"
SAMPLE_REV = "29c7f8ca0ee0c22b94dfadaae56f3ea8ee46d409"
ENGINE_REV = "018a4ee9e792d45b1b6336ebdc4fc451090640df"
TOKENIZER_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
RESIDENTIAL = "clipgt-residential-iter1500"
RESIDENTIAL_REV = "f43878c19e2a897819ad18d7c7bbd10da7c348ce"
RESIDENTIAL_ZIP_SHA = "e78981609da88c7e6d2c68bb30caacd71fdee21c27e35431f6a77538669568ed"
YOLO_REV = "78c368f74ce73ee28fc7a1be418a598c71b58b52"
SAMPLE_BASE = f"https://huggingface.co/nvidia/Cosmos3-Nano-Transfer-Auto/resolve/{SAMPLE_REV}/assets/sample_data/daytime_scene"
DIGESTS = {
    "rgb": ("31d9e8e6ab5cc04fe8429865d8b9f2fa76063e983668cdff5f612e12d0682d10",
            "2844c40df846e2ecebf1bae6b4c86c0c20b98fbb4cda823b9892bda6d878c107"),
    "wsm": ("82e7e43d1317d38105089a8718552ce64fa745d2ca0a806c51bd636fd5f54a41",
            "936089a7da24e71f740ea24b6b9ad213be76c300e438d387536fa1ce99764210"),
    "captions": ("2ddeba26970caff23deecfbbf096558de102bdee4214376174374cc22c454061",
                 "71bedd42ec0d1f931f1c67a93990799e5d867fe219634f61fba60a222f3db904"),
}
YOLO_HASH = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"


def sha(path):
    with Path(path).open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def fetch(url, destination, digest):
    destination.parent.mkdir(exist_ok=True, parents=True)
    if destination.exists() and sha(destination) == digest:
        return destination
    for attempt in range(3):
        temp = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as out:
                temp = Path(out.name)
                with urllib.request.urlopen(url, timeout=90) as response:
                    shutil.copyfileobj(response, out)
            if sha(temp) != digest:
                raise ValueError(f"SHA-256 mismatch for {destination.name}")
            os.replace(temp, destination)
            return destination
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
        finally:
            if temp:
                temp.unlink(missing_ok=True)


def sample_files(cache):
    files = {}
    for kind, hashes in DIGESTS.items():
        extension = "json" if kind == "captions" else "mp4"
        files[kind] = []
        for camera, digest in zip(CAMERAS, hashes, strict=True):
            name = f"{camera}.{extension}"
            files[kind].append(fetch(f"{SAMPLE_BASE}/{kind}/{name}", cache / f"{kind}-{name}", digest))
    return files


def detector_file(cache):
    url = f"https://huggingface.co/opencv/object_detection_yolox/resolve/{YOLO_REV}/object_detection_yolox_2022nov.onnx"
    return fetch(url, cache / "yolox.onnx", YOLO_HASH)
