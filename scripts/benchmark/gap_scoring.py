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
"""Mechanical checks and flip-rate scoring for the gap-analysis suite.

An errored run is never an empty result. Each repeat must retain its
provenance, requirement rows, suggestions, and a spec URL per requirement.
Flip rates are report-only.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmark.gap_payload import GapPayload

UNMAPPED_SUGGESTIONS_KEY = "__unmapped__"

MECHANICAL_CHECKS = (
    "errored_run_is_error",
    "wpt_checkout_head_equals_pin_and_clean",
    "every_requirement_has_id_and_status",
    "one_suggestion_per_uncovered",
    "every_requirement_has_spec_url",
    "catalog_matches_checkout",
)


@dataclass(frozen=True)
class GapScoreSummary:
    verdict_flip_rate: float | None = None  # report only
    mechanical_failures: int | None = None  # gates CI
    model: str = ""
    provider: str = ""


@dataclass(frozen=True)
class GapQualityThresholds:
    """CI pass/fail bounds. None disables a check."""

    min_gap_recall: float | None = None
    max_mechanical_issues: int = 0


@dataclass(frozen=True)
class RepeatGapCounts:
    """Gap match counts per repeat and in every repeat."""

    per_repeat: tuple[int | None, ...]  # None marks an errored repeat
    every_repeat: int
    total: int


class GapHarnessError(RuntimeError):
    """Raised when a gap run fails a mechanical check."""


def assert_run_not_errored(run_dir: Path) -> None:
    """Reject runs that failed instead of producing structured output."""
    error_file = run_dir / "error.json"
    if error_file.exists():
        data: Any = json.loads(error_file.read_text(encoding="utf-8"))
        if data.get("failed") or data.get("error"):
            raise GapHarnessError("errored_run_is_error")
    suggestions = run_dir / "test_suggestions.json"
    if (
        not suggestions.exists()
        or not suggestions.read_text(encoding="utf-8").strip()
    ):
        raise GapHarnessError(
            "errored_run_is_error: missing test_suggestions.json"
        )


def assert_run_is_pinned(
    run_dir: Path, pin: str, canary: str | None = None
) -> None:
    """Validate the WPT pin, clean state, and run canary of a run."""
    checkout_file = run_dir / "wpt_checkout.json"
    data: Any = json.loads(checkout_file.read_text(encoding="utf-8"))
    checkout: Any = data.get("checkout", data)
    head = checkout.get("head", checkout.get("HEAD"))
    dirty = checkout.get("dirty", False)
    if head != pin or dirty:
        raise GapHarnessError("wpt_checkout_head_equals_pin_and_clean")
    if canary is None:
        return
    meta_file = run_dir / "meta.json"
    if not meta_file.exists():
        raise GapHarnessError("meta.json missing")
    meta: Any = json.loads(meta_file.read_text(encoding="utf-8"))
    if meta.get("canary") != canary:
        raise GapHarnessError("run canary does not match manifest")


def _requirement_label(index: int, req_id: str) -> str:
    """Name a requirement by id, falling back to its 1-based row position."""
    return req_id or f"requirement {index}"


def mechanical_issues(payload: GapPayload, input_ids: set[str]) -> list[str]:
    issues: list[str] = []
    counts = Counter(row.id for row in payload["rows"])
    suggestions = payload["suggestions_by_requirement"]
    issues += [
        f"{_requirement_label(index, row.id)} has no id"
        for index, row in enumerate(payload["rows"], start=1)
        if not row.id
    ]
    issues += [
        f"{_requirement_label(index, row.id)} has no status"
        for index, row in enumerate(payload["rows"], start=1)
        if not row.status
    ]
    issues += [
        f"{rid} appears {n} times"
        for rid, n in counts.items()
        if rid and n != 1
    ]
    issues += [
        f"unmapped test suggestion: {description}"
        for description in suggestions.get(UNMAPPED_SUGGESTIONS_KEY, [])
    ]
    issues += [
        f"suggestion for unknown requirement {rid}"
        for rid in suggestions
        if rid != UNMAPPED_SUGGESTIONS_KEY and rid not in input_ids
    ]
    issues += [
        f"{rid} has {len(descriptions)} suggestions"
        for rid, descriptions in suggestions.items()
        if rid in input_ids and len(descriptions) > 1
    ]
    issues += [
        f"no suggestion for {row.id}"
        for row in payload["rows"]
        if row.id in input_ids
        and row.status == "UNCOVERED"
        and not suggestions.get(row.id)
    ]
    issues += [
        f"{rid} has no spec_url"
        for rid, url in payload["spec_urls_by_requirement"].items()
        if not url
    ]
    return issues


def score_verdict_flip_rate(
    payloads: dict[str, GapPayload], input_ids: set[str]
) -> float:
    """Fraction of input requirement IDs whose verdict changes by repeat."""
    verdicts_by_id: dict[str, set[str]] = {
        req_id: set() for req_id in input_ids
    }
    for payload in payloads.values():
        seen: set[str] = set()
        for row in payload["rows"]:
            if row.id in verdicts_by_id:
                verdicts_by_id[row.id].add(row.status)
                seen.add(row.id)
        for req_id in input_ids - seen:
            verdicts_by_id[req_id].add("ABSENT")
    if not verdicts_by_id:
        return 0.0
    flipped = sum(len(verdicts) > 1 for verdicts in verdicts_by_id.values())
    return flipped / len(verdicts_by_id)


def check_run_mechanics(
    run_dir: Path,
    payload: GapPayload,
    input_ids: set[str],
    pin: str,
    canary: str | None = None,
) -> list[str]:
    """Run all five mechanical checks for one (entry, repeat) directory.

    Returns one string per failed check. An empty result means the repeat is
    mechanically sound; callers must count the failures and fail the exit code.
    """
    issues: list[str] = []
    try:
        assert_run_not_errored(run_dir)
    except GapHarnessError as exc:
        issues.append(str(exc))
    try:
        assert_run_is_pinned(run_dir, pin, canary)
    except GapHarnessError as exc:
        issues.append(str(exc))

    issues.extend(mechanical_issues(payload, input_ids))
    return issues


def summarize_flip_rates(
    repeats_by_entry: dict[str, dict[str, GapPayload]],
    frozen_ids_by_entry: dict[str, set[str]],
) -> dict[str, Any]:
    """Compute report-only verdict flip rates per entry."""
    by_entry = {
        entry_id: score_verdict_flip_rate(
            repeat_payloads, frozen_ids_by_entry.get(entry_id, set())
        )
        for entry_id, repeat_payloads in repeats_by_entry.items()
    }
    overall = sum(by_entry.values()) / len(by_entry) if by_entry else None
    return {
        "overall": overall,
        "by_entry": by_entry,
        "report_only": True,
    }


def resolve_run_model_provider(run_dirs: list[Path]) -> tuple[str, str]:
    """Extract (model, provider) from run metadata; flag mixed runs explicitly."""
    models: set[str] = set()
    providers: set[str] = set()
    for run_dir in run_dirs:
        meta_path = run_dir / "meta.json"
        if not meta_path.exists():
            continue
        try:
            meta: Any = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if meta.get("model"):
            models.add(str(meta["model"]))
        if meta.get("provider"):
            providers.add(str(meta["provider"]))

    def _collapse(values: set[str]) -> str:
        if not values:
            return ""
        if len(values) == 1:
            return next(iter(values))
        return "MIXED: " + ", ".join(sorted(values))

    return _collapse(models), _collapse(providers)


def _recall(matched: int, total: int) -> float:
    """Return recall as matched/total, or 1.0 when there is nothing to score."""
    if total == 0:
        return 1.0
    return matched / total


def summarize_gap_recalls(
    gap_recalls: Mapping[str, tuple[int, int]],
) -> dict[str, float]:
    """Return worst-entry and aggregate recall for the selected entries."""
    matched = sum(matched for matched, _ in gap_recalls.values())
    total = sum(total for _, total in gap_recalls.values())
    worst = min(
        (_recall(matched, total) for matched, total in gap_recalls.values()),
        default=1.0,
    )
    return {"worst": worst, "aggregate": _recall(matched, total)}


def summarize_repeat_gaps(
    gap_ids_by_repeat: Mapping[str, set[str] | None],
    total: int,
) -> RepeatGapCounts:
    """Count gap behaviors matched per repeat and matched in every repeat.

    Errored repeats remain in the counts as ``None`` and force ``every_repeat``
    to zero instead of being dropped from the intersection.
    """
    counts: list[int | None] = []
    sets: list[set[str]] = []
    for ids in gap_ids_by_repeat.values():
        if ids is None:
            counts.append(None)
        else:
            counts.append(len(ids))
            sets.append(ids)
    every = (
        len(set.intersection(*sets)) if len(sets) == len(counts) and sets else 0
    )
    return RepeatGapCounts(tuple(counts), every, total)


def check_gap_quality_gates(
    *,
    mechanical_failures: int,
    gap_recalls: dict[str, tuple[int, int]],
    thresholds: GapQualityThresholds,
    repeat_gaps: Mapping[str, RepeatGapCounts] | None = None,
) -> list[str]:
    """Return one message per breached threshold (empty = all pass)."""
    failures: list[str] = []
    if mechanical_failures > thresholds.max_mechanical_issues:
        failures.append(
            "mechanical failures "
            f"{mechanical_failures} > {thresholds.max_mechanical_issues}"
        )

    if thresholds.min_gap_recall is not None:
        total_matched = 0
        total_count = 0
        for entry_id, (matched, total) in sorted(gap_recalls.items()):
            total_matched += matched
            total_count += total
            got = _recall(matched, total)
            if got < thresholds.min_gap_recall:
                failures.append(
                    f"gap recall for {entry_id} {got:.4g} "
                    f"({matched}/{total}) < {thresholds.min_gap_recall}"
                )
            counts = (repeat_gaps or {}).get(entry_id)
            if counts is not None and counts.per_repeat:
                lowest = min(
                    0 if count is None else count for count in counts.per_repeat
                )
                worst_repeat = _recall(lowest, counts.total)
                if worst_repeat < thresholds.min_gap_recall:
                    failures.append(
                        f"lowest repeat gap recall for {entry_id} "
                        f"{worst_repeat:.4g} ({lowest}/{counts.total}) "
                        f"< {thresholds.min_gap_recall}"
                    )
        aggregate = _recall(total_matched, total_count)
        if aggregate < thresholds.min_gap_recall:
            failures.append(
                f"aggregate gap recall {aggregate:.4g} "
                f"({total_matched}/{total_count}) < {thresholds.min_gap_recall}"
            )
    return failures
