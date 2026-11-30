# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = ["boto3[crt]==1.44.13"]
# ///
"""Run the Sim-Auto inference worker once on a SageMaker managed training instance."""

import argparse
import hashlib
import json
import re
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.exceptions import BotoCoreError, ClientError

import cloud


ROLE_STACK = "SimAutoSageMakerRuntime"
DLC_ACCOUNT = "763104351884"
DLC_TAG = "2.9.0-gpu-py312-cu130-ubuntu22.04-sagemaker"
TYPES = ("ml.g7e.4xlarge", "ml.g7e.2xlarge", "ml.g7e.8xlarge", "ml.g7e.12xlarge", "ml.g6e.4xlarge")


def hourly_rate(session, instance):
    filters = {"regionCode": session.region_name, "instanceType": instance + "-Training"}
    products = session.client("pricing", region_name="us-east-1").get_products(
        ServiceCode="AmazonSageMaker", Filters=[{"Type": "TERM_MATCH", "Field": k, "Value": v}
                                              for k, v in filters.items()])
    rates = {float(d["pricePerUnit"]["USD"]) for product in products["PriceList"]
             for term in json.loads(product)["terms"]["OnDemand"].values()
             for d in term["priceDimensions"].values() if d["unit"] == "Hrs"}
    if len(rates) != 1 or min(rates) <= 0:
        raise ValueError(f"No unique on-demand training rate for {instance} in {session.region_name}")
    return rates.pop()


def training_image(session, digest=None):
    if digest and not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError("Expected a sha256 digest for the AWS pytorch-training image")
    image_id = {"imageDigest": digest} if digest else {"imageTag": DLC_TAG}
    image = session.client("ecr").describe_images(registryId=DLC_ACCOUNT, repositoryName="pytorch-training",
                                                imageIds=[image_id])["imageDetails"][0]
    return f"{DLC_ACCOUNT}.dkr.ecr.{session.region_name}.amazonaws.com/pytorch-training@{image['imageDigest']}"


def execution_role(cf, bucket):
    info = cloud.stack(cf, ROLE_STACK)
    if info is None:
        try:
            cf.create_stack(StackName=ROLE_STACK, Tags=cloud.LABEL, Capabilities=["CAPABILITY_IAM"],
                            TemplateBody=(cloud.ROOT / "infra/sagemaker-role.yaml").read_text(encoding="utf-8"),
                            Parameters=[{"ParameterKey": "Bucket", "ParameterValue": bucket}])
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "AlreadyExistsException":
                raise
        info = cloud.stack(cf, ROLE_STACK)
    if not info or cloud.LABEL[0] not in info.get("Tags", []) or not any(
            p["ParameterKey"] == "Bucket" and p["ParameterValue"] == bucket for p in info["Parameters"]):
        raise RuntimeError("The existing runtime stack does not belong to this lab and bucket")
    if info["StackStatus"] == "CREATE_IN_PROGRESS":
        cf.get_waiter("stack_create_complete").wait(StackName=ROLE_STACK, WaiterConfig={"Delay": 4, "MaxAttempts": 120})
        info = cloud.stack(cf, ROLE_STACK)
    if info["StackStatus"] not in ("CREATE_COMPLETE", "UPDATE_COMPLETE"):
        raise RuntimeError(f"SageMaker runtime stack is {info['StackStatus']}")
    return cloud.output(info, "ExecutionRole")


def start(session, config, rates, image):
    cf, s3, sm = (session.client(service) for service in ("cloudformation", "s3", "sagemaker"))
    bucket = cloud.storage(cf, create=True)
    role = execution_role(cf, bucket)
    job = datetime.now(timezone.utc).strftime("sim-auto-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
    prefix = f"inputs/{job}"
    run = f"runs/{job}"
    bundle = cloud.package()
    checksum = hashlib.sha256(bundle).hexdigest()
    s3.put_object(Bucket=bucket, Key=f"{prefix}/source.tgz", Body=bundle)
    entry = (cloud.ROOT / "infra/sagemaker-entry.sh").read_text(encoding="utf-8").encode()
    s3.put_object(Bucket=bucket, Key=f"{prefix}/start.sh", Body=entry)
    resources = {"InstanceCount": 1, "VolumeSizeInGB": config["disk_gib"]}
    if len(rates) == 1:
        resources["InstanceType"] = next(iter(rates))
    else:
        resources["InstancePreferences"] = [{"InstanceType": instance} for instance in rates]
    wsm_end = config.get("wsm_end", "loop")
    request = dict(backend="sagemaker", region=session.region_name, job=job, count=1,
                   image=image, image_tag=None if config.get("image_digest") else DLC_TAG,
                   bundle_sha256=checksum, hourly_usd_by_instance=rates,
                   seconds=config["seconds"], max_minutes=config["max_minutes"], wsm_end=wsm_end,
                   scene=config.get("scene","daytime"))
    s3.put_object(Bucket=bucket, Key=f"{run}/request.json", Body=json.dumps(request).encode())
    print(f"Submitting {job} in {session.region_name}", flush=True)
    sm.create_training_job(
        TrainingJobName=job, RoleArn=role, Tags=cloud.LABEL,
        AlgorithmSpecification={"TrainingImage": image, "TrainingInputMode": "File",
                                "ContainerEntrypoint": ["/bin/bash", "/opt/ml/input/data/lab/start.sh"]},
        ResourceConfig=resources,
        InputDataConfig=[{"ChannelName": "lab", "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix",
                         "S3Uri": f"s3://{bucket}/{prefix}/", "S3DataDistributionType": "FullyReplicated"}}}],
        OutputDataConfig={"S3OutputPath": f"s3://{bucket}/{run}/service-output"},
        StoppingCondition={"MaxRuntimeInSeconds": config["max_minutes"] * 60, "MaxPendingTimeInSeconds": 1800},
        Environment={"LAB_BUCKET": bucket, "LAB_RUN": job, "LAB_MODE": "cosmos", "LAB_SHA256": checksum,
                     "LAB_SECONDS": str(config["seconds"]), "LAB_WSM_END": wsm_end, "LAB_SCENE":request["scene"],
                     "AWS_DEFAULT_REGION": session.region_name})
    return job


def save_service_log(session, job, folder):
    logs = session.client("logs")
    group = "/aws/sagemaker/TrainingJobs"
    temp = folder / "training.log.part"
    try:
        streams = logs.get_paginator("describe_log_streams").paginate(logGroupName=group, logStreamNamePrefix=job + "/")
        with temp.open("w", encoding="utf-8") as out:
            for page in streams:
                for stream in page["logStreams"]:
                    params = dict(logGroupName=group, logStreamName=stream["logStreamName"], startFromHead=True)
                    while True:
                        chunk = logs.get_log_events(**params)
                        for event in chunk["events"]:
                            out.write(event["message"] + "\n")
                        if params.get("nextToken") == chunk["nextForwardToken"]:
                            break
                        params["nextToken"] = chunk["nextForwardToken"]
        if temp.stat().st_size:
            temp.replace(folder / "training.log")
    except (ClientError, BotoCoreError) as exc:
        print(f"CloudWatch log unavailable: {exc}", file=sys.stderr)
    finally:
        temp.unlink(missing_ok=True)


def wait(session, job, root):
    if not re.fullmatch("sim-auto-" + cloud.JOB_PATTERN, job):
        raise ValueError("Expected the training job name printed by the launcher")
    bucket = cloud.storage(session.client("cloudformation"))
    sm, s3 = session.client("sagemaker"), session.client("s3")
    folder = root / job
    folder.mkdir(parents=True, exist_ok=True)
    previous = None
    while True:
        info = sm.describe_training_job(TrainingJobName=job)
        status = cloud.get_status(s3, bucket, job)
        state = (info["TrainingJobStatus"], info["SecondaryStatus"], status["phase"])
        if state != previous:
            print(job, *state, flush=True)
            previous = state
        if state[0] in ("Completed", "Failed", "Stopped"):
            break
        time.sleep(15)
    fields = ("TrainingJobName", "TrainingJobStatus", "FailureReason", "ResourceConfig", "TrainingStartTime", "TrainingEndTime",
              "TrainingTimeInSeconds", "BillableTimeInSeconds", "SecondaryStatusTransitions")
    summary = {k: info[k] for k in fields if k in info}
    (folder / "sagemaker.json").write_text(json.dumps(summary, default=str, indent=2), encoding="utf-8")
    if state[0] != "Completed" or state[2] != "complete":
        save_service_log(session, job, folder)
        for name in ("request.json", "worker.log", "drive.mp4", "run.json", "chunks.jsonl"):
            try:
                s3.download_file(bucket, f"runs/{job}/{name}", str(folder / name))
            except ClientError as exc:
                if exc.response["Error"]["Code"] not in ("404", "NoSuchKey"):
                    raise
        raise RuntimeError(status.get("error") or info.get("FailureReason") or f"Job ended in {state}")
    cloud.download_results(s3, bucket, job, status, folder)
    print(status["verdict"], (folder / "report.html").resolve(), flush=True)
    return {"CAPTURED": 0, "WITHIN_LIMITS": 0, "REVIEW": 2, "INVALID": 3, "INCONCLUSIVE": 3}[status["verdict"]]


def download_comparison(session, job, destination):
    if not re.fullmatch("sim-auto-" + cloud.JOB_PATTERN, job):
        raise ValueError("Expected the continuous training job name from the comparison report")
    bucket = cloud.storage(session.client("cloudformation"))
    s3 = session.client("s3")
    key = f"runs/{job}/continuous-comparison.zip"
    info = s3.head_object(Bucket=bucket, Key=key)
    expected = info["Metadata"].get("sha256", "")
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("The comparison ZIP is missing its SHA-256")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
        partial = Path(temp.name)
    try:
        s3.download_file(bucket, key, str(partial))
        with partial.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != expected or partial.stat().st_size != info["ContentLength"]:
            raise ValueError("The downloaded comparison ZIP failed verification")
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
    print(f"{destination.resolve()}  SHA-256 {actual}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--results", type=Path, default=Path("results"))
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("quote", "run"):
        sub = commands.add_parser(command)
        sub.add_argument("--seconds", type=int, default=12)
        sub.add_argument("--scene", choices=("daytime","residential"), default="daytime")
        sub.add_argument("--wsm-end", choices=("loop", "hold", "continuous"),
                         help="Read the recorded path sequentially, repeat the first 10s, or hold their last frame")
        sub.add_argument("--image-digest", help="Pin the AWS pytorch-training container to a previous run's sha256")
        sub.add_argument("--max-hours", type=float)
        sub.add_argument("--instance", choices=TYPES, default=TYPES[0])
        sub.add_argument("--fallback-instance", action="append", choices=TYPES, default=[],
                         help="Additional type SageMaker may select for the same single-instance job (repeatable)")
    commands.add_parser("wait").add_argument("job")
    download = commands.add_parser("download-comparison", help="Retrieve a previously published private comparison ZIP")
    download.add_argument("job")
    download.add_argument("--out", type=Path, default=Path("Cosmos-Sim-Auto-Continuous-12s.zip"))
    args = parser.parse_args()
    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    if args.command == "wait":
        return wait(session, args.job, args.results)
    if args.command == "download-comparison":
        return download_comparison(session, args.job, args.out)
    config = cloud.plan("cosmos", args.seconds, args.max_hours)
    config["wsm_end"] = args.wsm_end or ("continuous" if args.scene=="residential" else "loop")
    config["scene"] = args.scene
    if config["wsm_end"]=="continuous" and (args.scene!="residential" or args.seconds*30+1>2996):
        parser.error("Continuous playback requires the residential scene and a duration within its 2996 frames")
    config["image_digest"] = args.image_digest
    instances = dict.fromkeys([args.instance, *args.fallback_instance])
    rates = {instance: hourly_rate(session, instance) for instance in instances}
    image = training_image(session, args.image_digest)
    print(f"Training image: {image}", flush=True)
    for instance, rate in rates.items():
        print(f"{args.region} {instance} USD {rate:.4f}/hour", flush=True)
    print(f"One instance for up to {config['max_minutes']} minute(s), up to "
          f"USD {max(rates.values()) * config['max_minutes'] / 60:.2f} compute. Storage and transfer extra.", flush=True)
    if args.command == "quote":
        return 0
    return wait(session, start(session, config, rates, image), args.results)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (BotoCoreError, ClientError, RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
