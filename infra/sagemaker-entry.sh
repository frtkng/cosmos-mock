#!/bin/bash
set -Eeuo pipefail
exec > >(tee -a /var/log/sim-auto.log) 2>&1
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
install -d -m 0755 /opt/ml/sim-auto
# apt verifies repository metadata as _apt. Both root and _apt need a writable temp directory.
install -d -m 1777 /tmp /opt/ml/sim-auto-tmp
export TMPDIR=/opt/ml/sim-auto-tmp
df -h /tmp /opt/ml/sim-auto-tmp
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
cd /opt/ml/sim-auto
bundle=/opt/ml/input/data/lab/source.tgz
echo "$LAB_SHA256  $bundle" | sha256sum -c -
tar xzf "$bundle"
apt-get -o Acquire::Retries=3 update -qq
python -c 'import boto3' || python -m pip install boto3
exec python -u worker.py
