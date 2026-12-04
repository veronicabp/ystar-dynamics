import io
import json
import sys
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import release_inputs
import run_release


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.month = date(2026, 11, 1)

    def test_catalogue_selects_latest_full_snapshot(self):
        catalogue = [{"name": "registered-leases", "title": "Registered Leases"}]
        resources = {
            "resources": [{"file_name": name} for name in (
                "LEASES_COU_2026_12.zip", "LEASES_FULL_2026_09.zip", "LEASES_FULL_2026_11.zip",
            )],
        }
        with patch.object(release_inputs, "registry_json", side_effect=[catalogue, resources]) as api:
            self.assertEqual(
                release_inputs.latest_lease("fixture"), ("registered-leases", "LEASES_FULL_2026_11.zip", self.month),
            )
            self.assertEqual(api.call_args.args, ("datasets/registered-leases", "fixture"))

        body = io.BytesIO(json.dumps({"success": True, "result": catalogue}).encode())
        with patch.object(release_inputs, "urlopen", return_value=body) as request:
            self.assertEqual(release_inputs.registry_json("datasets", "fixture"), catalogue)
            self.assertEqual(request.call_args.args[0].unredirected_hdrs["Authorization"], "fixture")

    def test_lease_download_rejects_change_file_and_cleans_staging(self):
        target = self.root / "LEASES_FULL_2026_11.csv"
        header = "Associated Property Description ID,Term"

        def write_zip(url, output, label):
            with ZipFile(output, "w") as zipped:
                zipped.writestr(f"nested/{target.name}", text)

        with patch.object(release_inputs, "download", side_effect=write_zip), patch.object(
            release_inputs, "registry_json", return_value={"download_url": "https://example.invalid/leases"},
        ):
            text = header + ",Change Indicator\n1,99 years,A\n"
            with self.assertRaisesRegex(ValueError, "full Registered Leases"):
                release_inputs.fetch_lease("fixture", "leases", target.with_suffix(".zip").name, target)
            self.assertEqual(list(self.root.iterdir()), [])

            text = header + "\n1,99 years\n"
            release_inputs.fetch_lease("fixture", "leases", target.with_suffix(".zip").name, target)
            self.assertEqual(target.read_text(), text)
            self.assertEqual(list(self.root.iterdir()), [target])

    def test_previous_ignores_incomplete_release(self):
        previous = self.root / "update_27_02_26"
        relative = ["raw/hmlr/LEASES_FULL_2026_02.csv", "working/price_data.p", *run_release.PREVIOUS_FILES]
        for name in relative:
            path = previous / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture")
        incomplete = self.root / "update_partial" / "raw" / "hmlr"
        incomplete.mkdir(parents=True)
        (incomplete / "LEASES_FULL_2026_10.csv").touch()
        self.assertEqual(run_release.find_previous(self.root, self.month), previous)

    def test_completed_research_is_reused_after_a_push_failure(self):
        release = self.root / "update_2026_11"

        def produce_release(*args, **kwargs):
            for name in run_release.RELEASE_FILES:
                path = release / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture")

        args = (self.root, "fixture", "leases", "LEASES_FULL_2026_11.zip", self.month, self.root / "previous")
        with patch.object(run_release, "fetch_lease") as fetch, patch.object(
            run_release, "fetch_price_paid",
        ), patch.object(run_release, "fetch_boe"), patch.object(
            run_release.subprocess, "run", side_effect=produce_release,
        ) as process:
            self.assertEqual(run_release.run_research(*args), release)
            self.assertEqual(run_release.run_research(*args), release)
            fetch.assert_called_once()
            process.assert_called_once()

    def test_publication_bootstraps_empty_remote_and_is_idempotent(self):
        remote = self.root / "remote.git"
        run_release.git(self.root, "init", "--quiet", "--bare", "--initial-branch=main", str(remote))
        website = self.root / "source"
        release = self.root / "release"
        release.mkdir()
        for name in run_release.SITE_SOURCES:
            target = website / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch()
        (website / "update_site.py").write_text(
            """from pathlib import Path
import os
assert "HMLR_API_KEY" not in os.environ
Path("data").mkdir(exist_ok=True)
Path("data/estimates.csv").write_text("month,yield_pct,se_pct\\n2026-06,2.9,0.1\\n")
Path("docs/index.html").write_text("<html>public release</html>")
Path("private.txt").write_text("excluded")
images = Path("docs/assets/images")
images.mkdir(exist_ok=True)
for file in ("housing_yield.png", "forward_rate.png"):
    (images / file).write_bytes(b"\\x89PNG\\r\\n\\x1a\\nfixture")
"""
        )
        identity = ("-c", "user.name=Test", "-c", "user.email=fixture@example.invalid")
        with patch.dict("os.environ", {"HMLR_API_KEY": "fixture"}):
            run_release.publish_site(release, self.month, website, str(remote), identity)
            run_release.publish_site(release, self.month, website, str(remote), identity)
        files = run_release.git(remote, "ls-tree", "-r", "--name-only", "main", capture=True).stdout.splitlines()
        self.assertIn("docs/assets/images/housing_yield.png", files)
        self.assertIn("data/estimates.csv", files)
        self.assertNotIn("private.txt", files)
        self.assertEqual(run_release.git(remote, "rev-list", "--count", "main", capture=True).stdout.strip(), "1")
