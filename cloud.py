# /// script
# requires-python = ">=3.10,<3.15"
# dependencies = ["boto3[crt]==1.44.13"]
# ///
"""Provision, follow, download and clean up one experiment on AWS."""

import argparse
import gzip
import hashlib
import io
import json
import re
import sys
import tarfile
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boto3
from botocore.exceptions import BotoCoreError, ClientError

ROOT = Path(__file__).resolve().parent
STORE_STACK = "SimAutoLabArtifacts"
LABEL = [{"Key": "Application", "Value": "CosmosSimAutoLab"}]
JOB_PATTERN = r"[0-9]{8}-[0-9]{6}-[a-f0-9]{8}"
SOURCES = ("assets.py", "evaluate.py", "gpu.py", "media.py", "mock.py", "viewer.html.in", "report.py",
           "run.py", "vision.py", "worker.py", "residential.py")


def package():
    data = io.BytesIO()
    with gzip.GzipFile(fileobj=data, mode="wb", mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w|") as bundle:
            for name in SOURCES:
                content = (ROOT / name).read_bytes()
                info = tarfile.TarInfo(name)
                info.size = len(content)
                bundle.addfile(info, io.BytesIO(content))
    return data.getvalue()


def plan(mode, seconds, max_hours):
    gpu = mode == "cosmos"
    if seconds is None:
        seconds = 12 if gpu else 3600
    hours = max_hours if max_hours is not None else ((8 if seconds > 60 else 2) if gpu else 1)
    if not 4 <= seconds <= 3600 or not 0.25 <= hours <= 24:
        raise ValueError("seconds must be 4..3600 and max-hours must be 0.25..24")
    return {"mode": mode, "seconds": seconds, "frames": seconds * 30, "max_minutes": int(hours * 60),
            "instance_type": "g7e.2xlarge" if gpu else "c7i.large", "disk_gib": 320 if gpu else 16}


def stack(cf, name):
    try:
        return cf.describe_stacks(StackName=name)["Stacks"][0]
    except ClientError as exc:
        if exc.response["Error"]["Code"] == "ValidationError" and "does not exist" in str(exc):
            return None
        raise


def output(info, name):
    return next(o["OutputValue"] for o in info["Outputs"] if o["OutputKey"] == name)


def storage(cf, create=False):
    current = stack(cf, STORE_STACK)
    if current is None and create:
        try:
            cf.create_stack(StackName=STORE_STACK, Tags=LABEL,
                            TemplateBody=(ROOT / "infra/artifacts.yaml").read_text(encoding="utf-8"))
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "AlreadyExistsException":
                raise
        current = stack(cf, STORE_STACK)
    if not current:
        raise RuntimeError(f"Storage stack {STORE_STACK} not found in this region")
    if LABEL[0] not in current.get("Tags", []):
        raise RuntimeError(f"Different application already owns stack {STORE_STACK}")
    if current["StackStatus"] == "CREATE_IN_PROGRESS":
        cf.get_waiter("stack_create_complete").wait(StackName=STORE_STACK, WaiterConfig={"Delay": 4, "MaxAttempts": 120})
        current = stack(cf, STORE_STACK)
    if current["StackStatus"] not in ("CREATE_COMPLETE", "UPDATE_COMPLETE"):
        raise RuntimeError(f"Storage stack is {current['StackStatus']}")
    return output(current, "Bucket")


def placement(ec2, config, requested_az):
    kind = config["instance_type"]
    zones = {r["Location"] for page in ec2.get_paginator("describe_instance_type_offerings").paginate(
        LocationType="availability-zone", Filters=[{"Name": "instance-type", "Values": [kind]}])
        for r in page["InstanceTypeOfferings"]}
    standard = {z["ZoneName"] for z in ec2.describe_availability_zones()["AvailabilityZones"]
                if z["State"] == "available" and z.get("ZoneType", "availability-zone") == "availability-zone"}
    choices = sorted(standard & zones)
    if not choices or requested_az and requested_az != "auto" and requested_az not in choices:
        raise ValueError(f"{kind} unavailable in requested placement. Offered zones: {choices}")
    network = {"PlacementAZ": requested_az or choices[0]}
    if requested_az == "auto":
        subnets = ec2.describe_subnets(Filters=[{"Name": "default-for-az", "Values": ["true"]},
                                              {"Name": "availability-zone", "Values": choices}])["Subnets"]
        if not subnets or not all(s["State"] == "available" and s["MapPublicIpOnLaunch"] for s in subnets):
            raise ValueError("--az auto requires public default subnets in the offered zones")
        network = {"PlacementAZ": "", "DefaultVpcId": subnets[0]["VpcId"]}
    gpu = config["mode"] == "cosmos"
    owner = "amazon" if gpu else "099720109477"
    name = ("Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04) ????????" if gpu else
            "ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-amd64-server-*")
    filters = [{"Name": key, "Values": [value]} for key, value in
               [("name", name), ("architecture", "x86_64"), ("state", "available"), ("root-device-type", "ebs")]]
    images = ec2.describe_images(Owners=[owner], Filters=filters)["Images"]
    if not images:
        raise RuntimeError(f"No matching Ubuntu AMI for {name}")
    ami = max(images, key=lambda x: x["CreationDate"])
    root = ami["RootDeviceName"]
    root_size = next(b["Ebs"]["VolumeSize"] for b in ami["BlockDeviceMappings"] if b["DeviceName"] == root)
    return dict(**network, ImageId=ami["ImageId"], RootDevice=root,
                DiskGiB=max(config["disk_gib"], root_size)), ami["Name"]


def price_hint(session, region, config):
    try:
        client = session.client("pricing", region_name="us-east-1")
        fields = dict(instanceType=config["instance_type"], regionCode=region, operatingSystem="Linux",
                      tenancy="Shared", preInstalledSw="NA", capacitystatus="Used", operation="RunInstances")
        items = client.get_products(ServiceCode="AmazonEC2", MaxResults=10,
                                    Filters=[dict(Type="TERM_MATCH", Field=k, Value=v) for k, v in fields.items()])
        for item in items["PriceList"]:
            product = json.loads(item)
            for term in product["terms"]["OnDemand"].values():
                for dimension in term["priceDimensions"].values():
                    if dimension["unit"] == "Hrs":
                        rate = float(dimension["pricePerUnit"]["USD"])
                        if rate > 0:
                            return (f"EC2 Linux USD {rate:.4f}/h. For {config['max_minutes']} minutes "
                                    f"USD {rate*config['max_minutes']/60:.2f} for compute. EBS, IPv4, S3 and transfer extra.")
    except (ClientError, BotoCoreError):
        pass
    return "Regional EC2 price unavailable. Billing also includes EBS, public IPv4, S3 and transfers."


def get_status(s3, bucket, job):
    try:
        obj = s3.get_object(Bucket=bucket, Key=f"runs/{job}/status.json")
        return json.load(obj["Body"])
    except ClientError as exc:
        if exc.response["Error"]["Code"] in {"NoSuchKey", "404", "NotFound"}:
            return {"phase": "booting"}
        raise


def owned_stack(cf, job):
    if not re.fullmatch(JOB_PATTERN, job):
        raise ValueError("Expected a run ID printed by this launcher")
    info = stack(cf, "SimAutoJob-" + job)
    if info and LABEL[0] not in info.get("Tags", []):
        raise ValueError("The specified stack belongs to another application")
    return info


def clean(cf, job):
    info = owned_stack(cf, job)
    if info:
        cf.delete_stack(StackName=info["StackId"])
        cf.get_waiter("stack_delete_complete").wait(StackName=info["StackId"], WaiterConfig={"Delay": 8, "MaxAttempts": 180})
        print("Deleted job stack", flush=True)


def download_results(s3, bucket, job, status, folder):
    for name in [*status["files"], "request.json"]:
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+", name) or name in {".", ".."}:
            raise ValueError("Unexpected artifact filename")
        part = folder / (name + ".part")
        s3.download_file(bucket, f"runs/{job}/{name}", str(part))
        part.replace(folder / name)


def wait(session, region, bucket, job, result_root):
    cf, s3, ec2 = [session.client(service, region_name=region) for service in ("cloudformation", "s3", "ec2")]
    info = owned_stack(cf, job)
    folder = result_root / job
    folder.mkdir(parents=True, exist_ok=True)
    previous = None
    while True:
        status = get_status(s3, bucket, job)
        phase = status["phase"]
        if phase != previous:
            print(f"{job}  {phase}", flush=True)
            previous = phase
        if phase == "complete":
            download_results(s3, bucket, job, status, folder)
            clean(cf, job)
            print(f"{status['verdict']}  {(folder / 'report.html').resolve()}", flush=True)
            return {"WITHIN_LIMITS": 0, "REVIEW": 2, "INVALID": 3, "INCONCLUSIVE": 3}[status["verdict"]]
        failure = status.get("error") if phase == "failed" else None
        if not info:
            failure = failure or "Job stack is absent before a complete report was published."
        elif "ROLLBACK" in info["StackStatus"] or info["StackStatus"].endswith("FAILED"):
            problems = cf.describe_stack_events(StackName=info["StackId"])["StackEvents"]
            failure = next((e.get("ResourceStatusReason") for e in problems if e["ResourceStatus"].endswith("FAILED")),
                           info["StackStatus"])
        elif info.get("Outputs"):
            iid = output(info, "InstanceId")
            try:
                instance = ec2.describe_instances(InstanceIds=[iid])["Reservations"][0]["Instances"][0]
                stopped = instance["State"]["Name"] in {"shutting-down", "terminated", "stopped", "stopping"}
            except ClientError as exc:
                if exc.response["Error"]["Code"] != "InvalidInstanceID.NotFound":
                    raise
                stopped = True
            if stopped and not failure:
                if get_status(s3, bucket, job)["phase"] == "complete":
                    continue
                failure = f"Worker {iid} stopped before publishing its report. Check bootstrap or deadline."
            if failure:
                try:
                    console = ec2.get_console_output(InstanceId=iid, Latest=True).get("Output", "")
                    (folder / "console.log").write_text(console, encoding="utf-8")
                except ClientError:
                    pass
        if failure:
            try:
                s3.download_file(bucket, f"runs/{job}/worker.log", str(folder / "worker.log"))
            except ClientError:
                pass
            clean(cf, job)
            raise RuntimeError(f"{failure}  Artifacts: s3://{bucket}/runs/{job}/")
        time.sleep(15)
        info = owned_stack(cf, job)


def launch(session, region, args, config):
    ec2, cf, s3 = [session.client(s, region_name=region) for s in ("ec2", "cloudformation", "s3")]
    location, ami_name = placement(ec2, config, args.az)
    print(json.dumps({**config, **location, "ami": ami_name, "region": region}, indent=2), flush=True)
    print(price_hint(session, region, config), flush=True)
    bucket = storage(cf, create=True)
    code = package()
    key = "packages/" + hashlib.sha256(code).hexdigest() + ".tgz"
    s3.put_object(Bucket=bucket, Key=key, Body=code)
    now = datetime.now(timezone.utc)
    job = now.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
    deadline = now + timedelta(minutes=config["max_minutes"])
    params = dict(**location, AssetKey=key, ArtifactBucket=bucket, RunId=job, Mode=config["mode"],
                  Seconds=config["seconds"], InstanceType=config["instance_type"], MaxMinutes=config["max_minutes"],
                  Deadline=deadline.strftime("%Y-%m-%dT%H:%M:%S"))
    s3.put_object(Bucket=bucket, Key=f"runs/{job}/request.json", Body=json.dumps(params).encode())
    cf.create_stack(StackName="SimAutoJob-"+job, TemplateBody=(ROOT/"infra/job.yaml").read_text(encoding="utf-8"),
                    Parameters=[dict(ParameterKey=k, ParameterValue=str(v)) for k, v in params.items()],
                    Tags=LABEL, Capabilities=["CAPABILITY_IAM"], OnFailure="ROLLBACK",
                    ClientRequestToken=job)
    print(f"Run {job} in {region}. Resume with: cloud.py --region {region} wait {job}", flush=True)
    if args.detach:
        return 0
    return wait(session, region, bucket, job, args.results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", help="AWS CLI/SSO profile (default is SDK credential chain)")
    parser.add_argument("--region", help="Defaults to SDK configuration or us-east-1")
    parser.add_argument("--results", type=Path, default=Path("results"))
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "quote", "run"):
        sub = commands.add_parser(command)
        sub.add_argument("mode", choices=["mock", "cosmos"])
        sub.add_argument("--seconds", type=int)
        sub.add_argument("--max-hours", type=float)
        if command in ("quote", "run"):
            sub.add_argument("--az", help="Choose an offered zone, or 'auto' to let EC2 place the worker in the default VPC")
        if command == "run":
            sub.add_argument("--detach", action="store_true", help="Return the run ID without waiting")
    for command in ("wait", "clean"):
        commands.add_parser(command).add_argument("job")
    args = parser.parse_args()
    if args.command in {"run", "plan", "quote"}:
        config = plan(args.mode, args.seconds, args.max_hours)
        if args.command == "plan":
            print(json.dumps(config, indent=2))
            return 0
    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    region = session.region_name or "us-east-1"
    session.client("sts", region_name=region).get_caller_identity()
    if args.command == "quote":
        location, ami = placement(session.client("ec2", region_name=region), config, args.az)
        print(json.dumps({**config, **location, "ami": ami, "region": region}, indent=2))
        print(price_hint(session, region, config))
        return 0
    if args.command == "run":
        return launch(session, region, args, config)
    cf = session.client("cloudformation", region_name=region)
    if args.command == "clean":
        clean(cf, args.job)
        return 0
    return wait(session, region, storage(cf), args.job, args.results)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Monitoring interrupted. Use the printed run ID to resume or clean up.", file=sys.stderr)
        raise SystemExit(130)
    except (BotoCoreError, ClientError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
