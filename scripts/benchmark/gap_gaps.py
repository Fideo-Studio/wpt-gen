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

"""Gap register records for the gap-analysis benchmark."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from benchmark.gap_catalog import Catalog, load_catalog

AUDIT_COVERAGE_NOTE = (
    "Audit-coverage note: the audit does not currently surface an [UNCOVERED] "
    "requirement for this blockification/inlinification behavior, so no "
    "suggestion can match it yet. It still counts in recall."
)

_AUDIT_COVERAGE_GAPS = {
    ("display-flow-root", "blockified-keeps-flow-root"),
    ("display-flow-root", "blockified-inline-flow-root"),
    ("display-flow-root", "blockified-run-in-flow-root"),
    ("display-flow-root", "inlinified-block"),
}

# Short reasons for why each catalog gap behavior is not covered by WPT.
# This is a reviewed register, not a scoring signal.
GAP_REASONS: dict[tuple[str, str], str] = {
    ("audiolistener", "setorientation-throws-during-curve"): (
        "No WPT covers NotSupportedError when setOrientation() is called while "
        "a value curve is active on a forward or up AudioParam."
    ),
    ("audiolistener", "setposition-throws-during-curve"): (
        "No WPT covers NotSupportedError when setPosition() is called while a "
        "value curve is active on positionX, positionY, or positionZ."
    ),
    ("audiolistener", "setorientation-sets-params"): (
        "No WPT verifies that setOrientation(x, y, z, xUp, yUp, zUp) sets all "
        "six forward and up AudioParam values."
    ),
    ("audiolistener", "parallel-forward-up"): (
        "No WPT covers the azimuth/elevation result when the listener's forward "
        "and up vectors are linearly dependent."
    ),
    ("display-flow-root", "blockified-keeps-flow-root"): (
        "No WPT exercises a blockified flow-root (flex/grid item, absolutely "
        "positioned, or floated) keeping flow-root as its inner display type."
    ),
    ("display-flow-root", "blockified-inline-flow-root"): (
        "No WPT exercises a blockified inline flow-root (inline-block) "
        "becoming block flow-root."
    ),
    ("display-flow-root", "blockified-run-in-flow-root"): (
        "No WPT exercises a blockified run-in flow-root becoming block flow-root."
    ),
    ("display-flow-root", "inlinified-block"): (
        "No WPT exercises an inlinified block box (a block inside ruby) "
        "becoming inline flow-root."
    ),
    ("display-flow-root", "empty-no-collapse-through"): (
        "No WPT covers margin collapsing through an empty display:flow-root box."
    ),
    ("display-flow-root", "outer-margins-collapse"): (
        "No WPT covers that a flow-root's outer margins still collapse with an "
        "adjacent sibling's margins, or with its parent's when first/last child."
    ),
    ("display-flow-root", "height-ignores-other-bfc-floats"): (
        "No WPT verifies that flow-root auto height ignores floats inside a "
        "nested formatting context descendant."
    ),
    ("display-flow-root", "height-ignores-abspos-children"): (
        "No WPT verifies that absolutely positioned children do not contribute "
        "to a flow-root's auto height."
    ),
    ("display-flow-root", "height-relpos-without-offset"): (
        "No WPT verifies that relatively positioned children contribute to a "
        "flow-root's auto height without their offsets."
    ),
    ("display-flow-root", "clear-across-boundary"): (
        "No WPT verifies that clear ignores floats across a flow-root "
        "formatting-context boundary."
    ),
    ("request-animation-frame-workers", "supported-nested-worker"): (
        "No WPT covers requestAnimationFrame in a nested dedicated worker "
        "created by a document-created worker."
    ),
    ("request-animation-frame-workers", "unsupported-request-throws"): (
        "No WPT covers requestAnimationFrame throwing NotSupportedError in a "
        "dedicated worker created by a SharedWorker."
    ),
    ("request-animation-frame-workers", "unsupported-cancel-throws"): (
        "No WPT covers cancelAnimationFrame throwing NotSupportedError in a "
        "dedicated worker created by a SharedWorker."
    ),
    ("request-animation-frame-workers", "per-worker-state"): (
        "No WPT covers independent callback/handle state across workers and the "
        "document."
    ),
    ("request-animation-frame-workers", "first-handle-is-one"): (
        "No WPT covers that the first requestAnimationFrame() handle in a newly "
        "created dedicated worker is 1."
    ),
    ("request-animation-frame-workers", "handle-increments-by-one"): (
        "No WPT covers monotonic requestAnimationFrame() handle increments in "
        "dedicated workers."
    ),
    ("request-animation-frame-workers", "async-not-sync"): (
        "No WPT covers that requestAnimationFrame() returns before its callback "
        "runs in dedicated workers."
    ),
    ("request-animation-frame-workers", "registration-order"): (
        "No WPT covers same-frame animation callback invocation order in "
        "dedicated workers."
    ),
    ("request-animation-frame-workers", "same-frame-timestamp"): (
        "No WPT covers that callbacks in the same animation frame receive the "
        "same timestamp in dedicated workers."
    ),
    ("request-animation-frame-workers", "cancel-pending"): (
        "No WPT covers cancelAnimationFrame() preventing a pending callback in "
        "dedicated workers."
    ),
    ("request-animation-frame-workers", "cancel-unknown-handle-noop"): (
        "No WPT covers cancelAnimationFrame() no-op behavior for unknown or "
        "already-used handles in dedicated workers."
    ),
    ("request-animation-frame-workers", "cancel-same-frame"): (
        "No WPT covers same-frame cancellation preventing callback invocation "
        "in dedicated workers."
    ),
    ("request-animation-frame-workers", "exception-reported"): (
        "No WPT covers exception reporting from animation frame callbacks in "
        "dedicated workers."
    ),
    ("request-animation-frame-workers", "subsequent-after-exception"): (
        "No WPT covers other same-frame callbacks running after one callback "
        "throws in dedicated workers."
    ),
}


@dataclass(frozen=True)
class GapRecord:
    """One catalog gap behavior and the reason it is tracked as a gap."""

    feature: str
    behavior_id: str
    behavior: str
    anchors: list[str]
    tests: list[str]
    why_gap: str
    audit_coverage_note: str | None = None
    matched: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready record without None-only noise."""
        data = asdict(self)
        if self.audit_coverage_note is None:
            del data["audit_coverage_note"]
        if self.matched is None:
            del data["matched"]
        return data


def gap_reason(feature: str, behavior_id: str) -> str:
    """Return the reviewed reason for a gap behavior."""
    try:
        return GAP_REASONS[(feature, behavior_id)]
    except KeyError:
        return (
            "No reviewed reason recorded for this synthetic or unregistered gap "
            "behavior."
        )


def audit_coverage_note(feature: str, behavior_id: str) -> str | None:
    """Return the audit-coverage note for known audit-surface misses."""
    if (feature, behavior_id) in _AUDIT_COVERAGE_GAPS:
        return AUDIT_COVERAGE_NOTE
    return None


def gap_records(
    catalog: Catalog, matched_gap_ids: set[str] | None = None
) -> list[GapRecord]:
    """Build gap records for every gap behavior in a catalog."""
    records: list[GapRecord] = []
    for behavior in catalog.behaviors:
        if behavior.status != "gap":
            continue
        matched = None
        if matched_gap_ids is not None:
            matched = behavior.behavior_id in matched_gap_ids
        records.append(
            GapRecord(
                feature=catalog.feature,
                behavior_id=behavior.behavior_id,
                behavior=behavior.behavior,
                anchors=list(behavior.anchors),
                tests=list(behavior.tests),
                why_gap=gap_reason(catalog.feature, behavior.behavior_id),
                audit_coverage_note=audit_coverage_note(
                    catalog.feature, behavior.behavior_id
                ),
                matched=matched,
            )
        )
    return records


def gap_rows(
    catalog: Catalog, matched_gap_ids: set[str] | None = None
) -> list[dict[str, Any]]:
    """Return JSON-ready gap rows for one catalog."""
    return [
        record.to_dict() for record in gap_records(catalog, matched_gap_ids)
    ]


def _spec_context(record: GapRecord) -> str:
    anchors = ", ".join(f"`{anchor}`" for anchor in record.anchors) or "(none)"
    tests = ", ".join(f"`{test}`" for test in record.tests) or "(none)"
    return f"anchors: {anchors}; tests: {tests}"


def render_gaps_markdown(catalogs: list[Catalog]) -> str:
    """Render the gap register for the provided catalogs."""
    lines = [
        "# Gap register",
        "",
        "Every `status: gap` behavior is listed here with a reason. Reasons are",
        "tracked for review and do not affect scoring. Every gap counts in",
        "recall and none are skipped.",
        "",
    ]
    for catalog in catalogs:
        records = gap_records(catalog)
        lines.extend(
            [
                f"## {catalog.feature}",
                "",
                f"Gap behaviors: {len(records)}",
                "",
                "| Behavior ID | Behavior | Why gap | Spec anchors / tests context |",
                "| --- | --- | --- | --- |",
            ]
        )
        for record in records:
            reason = record.why_gap
            if record.audit_coverage_note:
                reason = f"{reason} {record.audit_coverage_note}"
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{record.behavior_id}`",
                        record.behavior.replace("|", "\\|"),
                        reason.replace("|", "\\|"),
                        _spec_context(record).replace("|", "\\|"),
                    ]
                )
                + " |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def load_catalogs(catalog_dir: Path) -> list[Catalog]:
    """Load gap catalogs from a directory in stable filename order."""
    return [
        load_catalog(path)
        for path in sorted(catalog_dir.glob("*.yaml"))
        if path.is_file()
    ]


def build_gaps_markdown(catalog_dir: Path) -> str:
    """Build the gap register markdown from catalog files."""
    return render_gaps_markdown(load_catalogs(catalog_dir))
