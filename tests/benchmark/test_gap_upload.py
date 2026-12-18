# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for local gap bundle hashing and summary writing."""

import hashlib
import json
from pathlib import Path

import pytest

from benchmark.gap_upload import (
    BUNDLE_HASH_EXCLUDES,
    sha256_file,
    sha256_tree,
    write_gap_summary,
)


def test_sha256_file_hashes_bytes(tmp_path: Path) -> None:
    path = tmp_path / "report.md"
    path.write_text("aggregate report\n", encoding="utf-8")

    assert (
        sha256_file(path) == hashlib.sha256(b"aggregate report\n").hexdigest()
    )


def test_sha256_tree_is_stable_and_excludes_summary(tmp_path: Path) -> None:
    (tmp_path / "report.json").write_text("{}\n", encoding="utf-8")
    nested = tmp_path / "runs" / "feature" / "rep-0"
    nested.mkdir(parents=True)
    (nested / "catalog_matches.json").write_text("[]\n", encoding="utf-8")
    tree_hash = sha256_tree(tmp_path, exclude=BUNDLE_HASH_EXCLUDES)

    (tmp_path / "gap-summary.json").write_text("{}\n", encoding="utf-8")
    assert sha256_tree(tmp_path, exclude=BUNDLE_HASH_EXCLUDES) == tree_hash
    assert sha256_tree(tmp_path) != tree_hash

    (nested / "catalog_matches.json").write_text("[1]\n", encoding="utf-8")
    assert sha256_tree(tmp_path, exclude=BUNDLE_HASH_EXCLUDES) != tree_hash


def test_sha256_tree_rejects_symlinks(tmp_path: Path) -> None:
    (tmp_path / "real.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "link.json").symlink_to(tmp_path / "real.json")

    with pytest.raises(ValueError, match="symlink in bundle"):
        sha256_tree(tmp_path)


def test_write_gap_summary_records_bundle_contract(tmp_path: Path) -> None:
    report_md = tmp_path / "report.md"
    report_md.write_text("# Gap Analysis Report\n", encoding="utf-8")
    report_json = tmp_path / "report.json"
    report_json.write_text("{}\n", encoding="utf-8")
    tree_hash = sha256_tree(tmp_path, exclude=BUNDLE_HASH_EXCLUDES)

    summary_path = write_gap_summary(
        tmp_path,
        status="pass",
        worst_gap_recall=1.0,
        aggregate_gap_recall=1.0,
        mechanical_failures=0,
        judge_failures=0,
        wpt_pin="wpt-pin",
        commit="repo-commit",
        build_id="build-123",
        catalog_sha256s={"feature": "catalog-hash"},
    )

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data == {
        "status": "pass",
        "worst_gap_recall": 1.0,
        "aggregate_gap_recall": 1.0,
        "mechanical_failures": 0,
        "judge_failures": 0,
        "wpt_pin": "wpt-pin",
        "commit": "repo-commit",
        "build_id": "build-123",
        "report_sha256": sha256_file(report_md),
        "report_json_sha256": sha256_file(report_json),
        "bundle_sha256": tree_hash,
        "catalog_sha256s": {"feature": "catalog-hash"},
    }
    assert data["bundle_sha256"] == sha256_tree(
        tmp_path, exclude=BUNDLE_HASH_EXCLUDES
    )

    serialized = summary_path.read_text(encoding="utf-8")
    for sentinel in [
        "behavior-id",
        "anchor-id",
        "term",
        "catalog_matches.json",
        "judge_verdicts.json",
        "gs://",
        "https://",
    ]:
        assert sentinel not in serialized
