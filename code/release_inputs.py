"""Download the dated inputs for a local housing-yield release."""

import csv
import json
import os
import re
import shutil
import subprocess
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen
from zipfile import ZipFile


LAND_REGISTRY = "https://use-land-property-data.service.gov.uk/api/v1"
PRICE_PAID = "https://price-paid-data.publicdata.landregistry.gov.uk/pp-complete.csv"
BOE = "https://www.bankofengland.co.uk/-/media/boe/files/statistics/yield-curves"
LEASE_FILE = re.compile(r"LEASES_FULL_(\d{4})_(0[1-9]|1[0-2])\.(csv|zip)", re.IGNORECASE)
USER_AGENT = "ystar-dynamics release updater"


def lease_month(filename):
    match = LEASE_FILE.fullmatch(filename)
    return date(int(match[1]), int(match[2]), 1) if match else None


def registry_key():
    key = os.environ.get("HMLR_API_KEY", "").strip()
    if key:
        return key
    if shutil.which("security"):
        result = subprocess.run(
            ["security", "find-generic-password", "-s", "ystar-hmlr-api", "-w"],
            capture_output=True, text=True, check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    raise ValueError("Set HMLR_API_KEY or add the licensed API key to Keychain as ystar-hmlr-api")


def registry_json(path, key):
    request = Request(
        f"{LAND_REGISTRY}/{path}", headers={"Accept": "application/json", "User-Agent": USER_AGENT},
    )
    # urllib will omit this header if the API redirects the request.
    request.add_unredirected_header("Authorization", key)
    try:
        with urlopen(request, timeout=45) as response:
            payload = json.load(response)
    except HTTPError as error:
        error.close()
        raise ValueError(f"HMLR API returned HTTP {error.code} for {path}. Check API access and licence.") from None
    except (URLError, TimeoutError) as error:
        raise ValueError(f"Could not reach the HMLR API for {path}: {type(error).__name__}") from None
    if payload.get("success") is not True or "result" not in payload:
        raise ValueError(f"HMLR did not return a successful result for {path}")
    return payload["result"]


def latest_lease(key):
    datasets = registry_json("datasets", key)
    matches = [item["name"] for item in datasets if item["title"].strip().casefold() == "registered leases"]
    if len(matches) != 1:
        raise ValueError("The HMLR API catalogue did not identify one Registered Leases dataset")
    dataset = quote(matches[0], safe="")
    resources = registry_json(f"datasets/{dataset}", key)["resources"]
    full_files = [item["file_name"] for item in resources if lease_month(item["file_name"])]
    if not full_files:
        raise ValueError("The Registered Leases catalogue has no complete snapshot")
    filename = max(full_files, key=lease_month)
    return dataset, filename, lease_month(filename)


def download(url, target, label):
    if urlsplit(url).scheme != "https":
        raise ValueError(f"Expected a secure download URL for {label}")
    try:
        request = Request(url, headers={"Accept-Encoding": "identity", "User-Agent": USER_AGENT})
        with urlopen(request, timeout=120) as response, target.open("wb") as output:
            if urlsplit(response.geturl()).scheme != "https":
                raise ValueError(f"The download for {label} redirected to an insecure URL")
            size = response.headers.get("Content-Length")
            shutil.copyfileobj(response, output, length=1024 * 1024)
    except HTTPError as error:
        error.close()
        raise ValueError(f"{label} download returned HTTP {error.code}") from None
    except (URLError, TimeoutError) as error:
        raise ValueError(f"{label} download failed: {type(error).__name__}") from None
    actual = target.stat().st_size
    if not actual or (size is not None and actual != int(size)):
        raise ValueError(f"Incomplete download for {label}")


def validate_lease(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.reader(source)
        columns = {field.strip().casefold() for field in next(rows, [])}
        if "change indicator" in columns or not {"associated property description id", "term"} <= columns:
            raise ValueError(f"Expected a full Registered Leases CSV in {path.name}")
        if not next(rows, []):
            raise ValueError(f"No Registered Leases records in {path.name}")


def fetch_lease(key, dataset, filename, target):
    if target.is_file():
        validate_lease(target)
        return
    with TemporaryDirectory(prefix=".leases-", dir=target.parent) as work:
        archive = Path(work) / filename
        resource = registry_json(f"datasets/{dataset}/{quote(filename, safe='')}", key)
        download(resource["download_url"], archive, filename)
        candidate = Path(work) / target.name
        if archive.suffix.casefold() == ".zip":
            with ZipFile(archive) as zipped:
                members = [
                    member for member in zipped.namelist()
                    if Path(member).name.casefold() == target.name.casefold()
                ]
                if len(members) != 1:
                    raise ValueError(f"Expected one {target.name} in {filename}")
                with zipped.open(members[0]) as source, candidate.open("wb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
        else:
            candidate = archive
        validate_lease(candidate)
        candidate.replace(target)


def fetch_price_paid(target):
    with TemporaryDirectory(prefix=".price-", dir=target.parent) as work:
        candidate = target if target.is_file() else Path(work) / target.name
        if candidate != target:
            download(PRICE_PAID, candidate, "HM Land Registry Price Paid Data")
        with candidate.open(encoding="utf-8-sig", newline="") as source:
            record = next(csv.reader(source), [])
            if len(record) != 16 or not record[1].isdigit():
                raise ValueError("The Price Paid Data download does not match the expected CSV schema")
            date.fromisoformat(record[2][:10])
        if candidate != target:
            candidate.replace(target)


def fetch_boe(release):
    parent = release / "raw" / "boe"
    if (parent / "glcnominalmonthedata").is_dir() and (parent / "glcrealmonthedata").is_dir():
        return
    with TemporaryDirectory(prefix=".boe-", dir=parent.parent) as work:
        staged = Path(work) / "boe"
        for curve in ("nominal", "real"):
            stem = f"glc{curve}monthedata"
            folder = staged / stem
            folder.mkdir(parents=True)
            archive = Path(work) / f"{stem}.zip"
            download(f"{BOE}/{archive.name}", archive, f"Bank of England {curve} month-end curves")
            with ZipFile(archive) as zipped:
                for member in zipped.namelist():
                    name = Path(member).name
                    if name.startswith("GLC ") and name.endswith(".xlsx"):
                        with zipped.open(member) as source, (folder / name).open("wb") as output:
                            shutil.copyfileobj(source, output, length=1024 * 1024)
            if not any(folder.iterdir()):
                raise ValueError(f"The Bank of England {curve} archive contained no workbooks")
        parent.mkdir(exist_ok=True)
        for folder in staged.iterdir():
            target = parent / folder.name
            if not target.exists():
                folder.replace(target)
