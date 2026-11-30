#!/bin/bash
set -Eeuo pipefail
exec > >(tee -a /var/log/sim-auto.log) 2>&1
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
mkdir -p /opt/ml/sim-auto
cd /opt/ml/sim-auto
bundle=/opt/ml/input/data/lab/source.tgz
echo "$LAB_SHA256  $bundle" | sha256sum -c -
tar xzf "$bundle"
apt-get -o Acquire::Retries=3 update -qq
python -c 'import boto3' || python -m pip install boto3
exec python -u worker.py
