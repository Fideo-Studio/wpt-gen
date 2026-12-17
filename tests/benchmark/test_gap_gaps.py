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

"""Tests for the gap register."""

from pathlib import Path

from benchmark.gap_catalog import load_catalog
from benchmark.gap_gaps import (
    AUDIT_COVERAGE_NOTE,
    GAP_REASONS,
    build_gaps_markdown,
    gap_rows,
)

_CATALOG_DIR = (
    Path(__file__).resolve().parents[2] / "benchmarks" / "gap" / "catalogs"
)


def test_gap_rows_cover_every_catalog_gap() -> None:
    for path in sorted(_CATALOG_DIR.glob("*.yaml")):
        catalog = load_catalog(path)
        gaps = [b for b in catalog.behaviors if b.status == "gap"]
        rows = gap_rows(catalog)
        assert [row["behavior_id"] for row in rows] == [
            b.behavior_id for b in gaps
        ]
        for row in rows:
            assert (
                row["why_gap"]
                == GAP_REASONS[(catalog.feature, row["behavior_id"])]
            )


def test_display_flow_root_audit_coverage_notes() -> None:
    catalog = load_catalog(_CATALOG_DIR / "display-flow-root.yaml")
    rows = {row["behavior_id"]: row for row in gap_rows(catalog)}

    for behavior_id in [
        "blockified-keeps-flow-root",
        "blockified-inline-flow-root",
        "blockified-run-in-flow-root",
        "inlinified-block",
    ]:
        assert rows[behavior_id]["audit_coverage_note"] == AUDIT_COVERAGE_NOTE

    assert "audit_coverage_note" not in rows["empty-no-collapse-through"]


def test_gap_rows_record_match_state() -> None:
    catalog = load_catalog(_CATALOG_DIR / "audiolistener.yaml")
    rows = gap_rows(catalog, {"setorientation-sets-params"})
    by_id = {row["behavior_id"]: row for row in rows}

    assert by_id["setorientation-sets-params"]["matched"] is True
    assert by_id["parallel-forward-up"]["matched"] is False


def test_build_gaps_markdown_lists_all_gaps() -> None:
    markdown = build_gaps_markdown(_CATALOG_DIR)

    assert "# Gap register" in markdown
    assert "## audiolistener" in markdown
    assert "## display-flow-root" in markdown
    assert "## request-animation-frame-workers" in markdown
    for feature, behavior_id in GAP_REASONS:
        assert f"`{behavior_id}`" in markdown
        assert feature in markdown
