# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Local bundle hashing and summary writing for the gap benchmark.

The private bundle is uploaded separately; this module has no cloud dependency.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

BUNDLE_HASH_EXCLUDES = frozenset({"gap-summary.json"})


def sha256_file(path: Path) -> str:
    """Hash one file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_tree(root: Path, *, exclude: Iterable[str] = ()) -> str:
    """Hash a bundle deterministically from relative paths and file hashes.

    The summary is excluded so the bundle hash stays stable after the summary
    is written into the same directory.
    """
    excluded = set(exclude)
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"symlink in bundle: {path}")
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if relative in excluded:
            continue
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def write_gap_summary(
    out_dir: Path,
    *,
    status: str,
    worst_gap_recall: float,
    aggregate_gap_recall: float,
    mechanical_failures: int,
    judge_failures: int,
    wpt_pin: str,
    commit: str | None,
    build_id: str | None,
    catalog_sha256s: Mapping[str, str | None],
) -> Path:
    """Write the private summary consumed by the bundle uploader."""
    payload: dict[str, Any] = {
        "status": status,
        "worst_gap_recall": worst_gap_recall,
        "aggregate_gap_recall": aggregate_gap_recall,
        "mechanical_failures": mechanical_failures,
        "judge_failures": judge_failures,
        "wpt_pin": wpt_pin,
        "commit": commit,
        "build_id": build_id,
        "report_sha256": sha256_file(out_dir / "report.md"),
        "report_json_sha256": sha256_file(out_dir / "report.json"),
        "bundle_sha256": sha256_tree(out_dir, exclude=BUNDLE_HASH_EXCLUDES),
        "catalog_sha256s": dict(catalog_sha256s),
    }
    summary_path = out_dir / "gap-summary.json"
    summary_path.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return summary_path
