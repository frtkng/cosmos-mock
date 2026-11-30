"""Start the selected entry point using an isolated Python environment."""

import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    if not (3, 11) <= sys.version_info[:2] <= (3, 13):
        raise SystemExit("Use Python 3.11 to 3.13. Set SIM_AUTO_PYTHON to its executable on Windows.")
    args = sys.argv[1:]
    if not args:
        print(r"Use .\lab.cmd mock --seconds 12 --out run1  or  .\lab.cmd aws plan cosmos")
        return 0
    root = Path(__file__).resolve().parent
    entries = {
        "aws": "cloud.py",
        "sagemaker": "smjob.py",
        "inspect-wsm": "inspect_wsm.py",
        "compare-drives": "compare_drives.py",
    }
    entry = root / entries.get(args[0], "run.py")
    envdir = root / ".lab-env"
    runner = envdir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not runner.exists():
        subprocess.run([sys.executable, "-m", "venv", "--copies", str(envdir)], check=True)
    metadata = next(line for line in entry.read_text(encoding="utf-8").splitlines()
                    if line.startswith("# dependencies = "))
    packages = json.loads(metadata.split("=", 1)[1])
    subprocess.run([str(runner), "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
                    *packages], check=True)
    return subprocess.run([str(runner), str(entry), *(args[1:] if args[0] in entries else args)]).returncode


if __name__ == "__main__":
    raise SystemExit(main())
