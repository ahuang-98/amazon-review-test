"""Optional recovery when none of the lab's existing tables cover all four categories.

Fetch each public Kaggle file separately. A private temporary directory holds
one download at a time. No Kaggle credentials or public S3 ACLs are used.
"""
import argparse
import os
import re
import shutil
import tempfile
from contextlib import ExitStack
from datetime import date
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen
from uuid import uuid4
from zipfile import BadZipFile, ZipFile, is_zipfile

import boto3
from boto3.exceptions import S3UploadFailedError
from boto3.s3.transfer import TransferConfig
from botocore.exceptions import BotoCoreError, ClientError

DATASET = "cynthiarempel/amazon-us-customer-reviews-dataset"
CATEGORIES = ("Apparel", "Beauty", "Electronics", "Sports")
HEADER = (
    "marketplace customer_id review_id product_id product_parent product_title "
    "product_category star_rating helpful_votes total_votes vine verified_purchase "
    "review_headline review_body review_date"
).split()
MIB = 1024**2
MIN_TSV, MAX_FILE, DISK_RESERVE = 128 * MIB, 4096 * MIB, 512 * MIB


def download(path: Path) -> None:
    """Reject login pages, oversized responses and unexpectedly short transfers."""
    url = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET}/{path.name}"
    limit = min(MAX_FILE, shutil.disk_usage(path.parent).free - DISK_RESERVE)
    if limit < MIN_TSV:
        raise ValueError("Insufficient space under data/. Free up space or upload manually.")
    with urlopen(url, timeout=120) as response:
        length = int(response.headers.get("Content-Length", 0))
        if length > limit:
            raise ValueError("Download exceeds available space or the 4 GiB per-file cap.")
        with path.open("xb") as out:
            while chunk := response.read(MIB):
                if out.tell() == 0 and not chunk.startswith((b"PK\x03\x04", b"marketplace\t",
                                                             b"\xef\xbb\xbfmarketplace\t")):
                    raise ValueError("Kaggle did not return a TSV or ZIP. Check access in a browser.")
                if out.tell() + len(chunk) > limit:
                    raise ValueError("Download hit the disk or file-size limit.")
                out.write(chunk)
            if not out.tell() or (length and out.tell() != length):
                raise ValueError("Empty or incomplete Kaggle response.")


def check_tsv(stream, category: str) -> None:
    """Sanity-check the header and first data record against Lecture 11."""
    header = stream.readline(4096).decode("utf-8-sig").rstrip("\r\n").split("\t")
    if header != HEADER:
        raise ValueError("Unexpected Amazon TSV column order or header.")
    values = stream.readline(MIB).rstrip(b"\r\n").split(b"\t")
    if len(values) != len(HEADER) or values[0] != b"US" or values[6] != category.encode():
        raise ValueError(f"Expected a 15-column US {category} review.")
    day = values[-1].strip().decode("ascii")
    if values[7] not in b"1 2 3 4 5".split() or date.fromisoformat(day).isoformat() != day:
        raise ValueError("Unexpected star or date format in first review.")
    stream.seek(0)


class Reader:
    """Give boto3 a sequential stream so it won't seek to the end of a large ZIP."""
    def __init__(self, stream):
        self.read = stream.read


def upload(s3, bucket: str, prefix: str, path: Path, category: str) -> None:
    with ExitStack() as stack:
        if is_zipfile(path):
            archive = stack.enter_context(ZipFile(path))
            if archive.namelist() != [path.name]:
                raise ValueError(f"Expected a single-file ZIP containing {path.name}.")
            size = archive.getinfo(path.name).file_size
            source = stack.enter_context(archive.open(path.name))
        else:
            size = path.stat().st_size
            source = stack.enter_context(path.open("rb"))
        if not MIN_TSV <= size <= MAX_FILE:
            raise ValueError("Unexpected TSV size. Expected 128 MiB to 4 GiB per category.")
        check_tsv(source, category)
        print(f"Uploading {category} ({size / MIB:,.0f} MiB)...", flush=True)
        key = prefix + path.name
        s3.upload_fileobj(Reader(source), bucket, key,
                          Config=TransferConfig(use_threads=False, preferred_transfer_client="classic"))
        if s3.head_object(Bucket=bucket, Key=key)["ContentLength"] != size:
            raise ValueError(f"Uploaded size mismatch for {category}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", required=True, help="Name of an existing private lab bucket")
    parser.add_argument("--region", default=os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
                        or "us-east-1")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", args.bucket):
        parser.error("Enter only the bucket name, without s3:// or a folder.")
    prefix = f"mle-v2/raw-{uuid4().hex}/"
    uri = f"s3://{args.bucket}/{prefix}"
    try:
        session = boto3.Session(region_name=args.region)
        owner = session.client("sts").get_caller_identity()["Account"]
        s3 = session.client("s3")
        s3.head_bucket(Bucket=args.bucket, ExpectedBucketOwner=owner)
        Path("data").mkdir(exist_ok=True)
        print(f"New destination: {uri}", flush=True)
        for category in CATEGORIES:
            with tempfile.TemporaryDirectory(dir="data") as tmp:
                path = Path(tmp) / f"amazon_reviews_us_{category}_v1_00.tsv"
                print(f"Downloading {path.name}...", flush=True)
                download(path)
                upload(s3, args.bucket, prefix, path, category)
    except (OSError, ValueError, HTTPException, BadZipFile, BotoCoreError, ClientError,
            RuntimeError, EOFError, S3UploadFailedError) as exc:
        parser.exit(1, f"Stopped: {exc}\nDo not query the incomplete prefix {uri}\n"
                    f"Manual alternative: open https://www.kaggle.com/datasets/{DATASET}\n"
                    "Download the Apparel, Beauty, Electronics and Sports v1_00 files, unzip "
                    "them and upload just the four TSVs to a fresh private S3 folder. "
                    "Use that folder's S3 URI with --raw-prefix.\n")
    print(f"All four TSVs verified. Use --raw-prefix {uri}")


if __name__ == "__main__":
    main()
