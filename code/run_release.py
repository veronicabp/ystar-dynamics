"""Download the latest UK inputs, run the research update, and optionally publish."""

import argparse
import csv
import fcntl
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from release_inputs import fetch_boe, fetch_lease, fetch_price_paid, latest_lease, lease_month, registry_key


CODE = Path(__file__).resolve().parent
DATA_ROOT = CODE.parent / "data" / "ystar-data" / "data"
WEBSITE = CODE.parents[1] / "ystar-website"
PREVIOUS_FILES = (
    "working/lease_data.p", "working/merged_hmlr.p",
    "clean/experiments.p", "clean/ystar_monthly_estimates.dta",
)
RELEASE_FILES = (
    "clean/ystar_monthly_estimates.dta", "clean/ystar_estimates.dta",
    "figures/ystar_timeseries.png", "figures/realtime_updates_with_forward_monthly.png",
)
SITE_SOURCES = (
    "build.py", "update_site.py", "templates/index.html", "docs/.nojekyll", "docs/assets/style.css",
)
SITE_OPTIONAL = ("README.md", "docs/assets/images/README.txt")
SITE_OUTPUTS = ("data/estimates.csv", "docs/index.html")
CHART_FILES = tuple(
    f"docs/assets/images/{stem}{extension}"
    for stem in ("housing_yield", "forward_rate")
    for extension in (".png", ".svg", ".webp", ".jpg", ".jpeg")
)


def snapshot_month(folder):
    months = [
        lease_month(path.name) for path in (folder / "raw" / "hmlr").glob("LEASES_FULL_*.csv")
        if lease_month(path.name)
    ]
    return max(months, default=None)


def find_previous(data_root, month):
    complete = []
    for folder in [data_root / "original", *data_root.glob("update_*")]:
        price = folder / "working"
        if not ((price / "price_data.p").is_file() or (price / "price_data_leaseholds.p").is_file()):
            continue
        if not all((folder / name).is_file() for name in PREVIOUS_FILES):
            continue
        snapshot = snapshot_month(folder)
        if snapshot is not None:
            complete.append((snapshot, folder))
    if any(snapshot > month for snapshot, _ in complete):
        raise ValueError("The latest available HMLR snapshot is older than a completed local release")
    previous = max(((snapshot, folder) for snapshot, folder in complete if snapshot < month), default=None)
    if previous is None:
        raise ValueError("No completed research release with an older full lease snapshot was found")
    return previous[1]


def run_research(data_root, key, dataset, filename, month, previous):
    release = data_root / f"update_{month:%Y_%m}"
    completed = release / ".research-complete"
    if not completed.exists():
        hmlr = release / "raw" / "hmlr"
        hmlr.mkdir(parents=True, exist_ok=True)
        fetch_lease(key, dataset, filename, hmlr / f"LEASES_FULL_{month:%Y_%m}.csv")
        fetch_price_paid(hmlr / "pp-complete.csv")
        fetch_boe(release)
        subprocess.run(
            [
                sys.executable, "-B", "-u", str(CODE / "update.py"),
                "--update-dir", str(release), "--original-dir", str(data_root / "original"),
                "--previous-dir", str(previous), "--refresh-rates",
            ],
            cwd=CODE, check=True,
        )
    if not all((release / name).is_file() and (release / name).stat().st_size for name in RELEASE_FILES):
        raise ValueError(f"Expected both estimates and both figures in {release}")
    completed.touch(exist_ok=True)
    return release


def git(repo, *args, capture=False, check=True):
    env = os.environ.copy()
    env.pop("HMLR_API_KEY", None)
    env["GIT_TERMINAL_PROMPT"] = "0"
    return subprocess.run(
        ["git", "-C", str(repo), *args], text=True, capture_output=capture, check=check,
        env=env,
    )


def website_settings(website):
    remote = git(website, "remote", "get-url", "--push", "origin", capture=True).stdout.strip()
    if not re.fullmatch(r"(?:https://github\.com/|git@github\.com:)[\w.-]+/[\w.-]+", remote):
        raise ValueError("The website origin must be a GitHub URL without embedded credentials")
    identity = []
    for name in ("user.name", "user.email"):
        result = git(website, "config", "--get", name, capture=True, check=False)
        if not result.stdout.strip():
            raise ValueError(f"Configure Git {name} in the website checkout before publishing")
        identity.extend(("-c", f"{name}={result.stdout.strip()}"))
    return remote, identity


def publish_site(release, month, website, remote, identity):
    with TemporaryDirectory(prefix="ystar-publish-") as work:
        work = Path(work)
        staged = work / "website"
        git(work, "clone", "--quiet", "--no-tags", "--", remote, str(staged))
        existing = git(staged, "rev-parse", "--verify", "--quiet", "HEAD", capture=True, check=False)
        if existing.returncode == 0:
            git(staged, "checkout", "--quiet", "main")
            source_files = ()
        else:
            git(staged, "symbolic-ref", "HEAD", "refs/heads/main")
            source_files = (*SITE_SOURCES, *(name for name in SITE_OPTIONAL if (website / name).is_file()))
            for name in source_files:
                target = staged / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(website / name, target)

        env = os.environ.copy()
        env.pop("HMLR_API_KEY", None)
        subprocess.run(
            [sys.executable, "-B", str(staged / "update_site.py"), "--update-dir", str(release)],
            cwd=staged, check=True, env=env,
        )
        with (staged / "data" / "estimates.csv").open(encoding="utf-8", newline="") as file:
            rows = csv.reader(file)
            if next(rows, []) != ["month", "yield_pct", "se_pct"] or len(next(rows, [])) != 3:
                raise ValueError("The website CSV must contain monthly aggregate estimates")
        charts = [name for name in CHART_FILES if name.endswith(".png")]
        for name in charts:
            with (staged / name).open("rb") as file:
                if file.read(8) != b"\x89PNG\r\n\x1a\n":
                    raise ValueError(f"Expected a PNG image at {name}")

        tracked = git(staged, "ls-files", "-z", capture=True).stdout.split("\0")
        changed_charts = [name for name in CHART_FILES if name in tracked or (staged / name).is_file()]
        git(staged, "add", "-A", "--", *source_files, *SITE_OUTPUTS, *changed_charts)
        if git(staged, "diff", "--cached", "--quiet", check=False).returncode == 0:
            print("The website already has these results.", flush=True)
            return
        git(staged, *identity, "commit", "--quiet", "-m", f"Publish housing-yield release {month:%Y-%m}")
        git(staged, "push", "origin", "HEAD:refs/heads/main")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--website", type=Path, default=WEBSITE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--publish", action="store_true", help="Build and push the public website to origin/main")
    mode.add_argument("--check", action="store_true", help="Check the licensed catalogue and previous release only")
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    website = args.website.resolve()
    try:
        if not (data_root / "original").is_dir():
            raise ValueError(f"Original research data are missing under {data_root}")
        with (data_root / ".ystar-release.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            key = registry_key()
            dataset, filename, month = latest_lease(key)
            previous = find_previous(data_root, month)
            print(f"HMLR snapshot {month:%Y-%m}; previous research release {previous}", flush=True)
            if not args.check:
                if args.publish:
                    remote, identity = website_settings(website)
                release = run_research(data_root, key, dataset, filename, month, previous)
                print(f"Research release complete: {release}", flush=True)
                if args.publish:
                    publish_site(release, month, website, remote, identity)
    except BlockingIOError:
        print("Another Y-star release is in progress.", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, BadZipFile, subprocess.CalledProcessError) as error:
        print(f"Y-star release failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
