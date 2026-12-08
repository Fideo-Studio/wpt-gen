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

"""Tests for the gap benchmark mechanical checks."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from benchmark.gap_payload import GapPayload
from benchmark.gap_score_report import write_score
from benchmark.gap_scoring import (
    GapHarnessError,
    GapScoreSummary,
    assert_run_is_pinned,
    assert_run_not_errored,
    mechanical_issues,
    score_verdict_flip_rate,
)
from wptgen.config import Config
from wptgen.models import WorkflowError
from wptgen.phases.report_render import RequirementAudit
from wptgen.phases.utils import generate_safe

PIN = "ead4350d59e92c6b14484d910da87bc3096635b3"
CANARY = "test-canary-guid"
FEATURE = "capture-stream-canvas"


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _write_synthetic_run_dir(tmp_path: Path) -> Path:
    run_dir = tmp_path / "runs" / "gap" / "seed-x" / "rep-0"
    run_dir.mkdir(parents=True, exist_ok=True)

    _write_json(
        run_dir / "requirements.json",
        {
            "requirements_xml": "<requirements/>",
            "requirements": [
                {
                    "id": "R1",
                    "category": "C",
                    "description": "first requirement",
                    "spec_quote": "quote one",
                    "spec_url": "https://example.test/spec#c",
                    "anchors": ["c"],
                    "status": "uncovered",
                    "tests": [],
                },
                {
                    "id": "R2",
                    "category": "C",
                    "description": "second requirement",
                    "spec_quote": "quote two",
                    "spec_url": "https://example.test/spec#c",
                    "anchors": ["c"],
                    "status": "covered",
                    "tests": ["test.html"],
                },
            ],
        },
    )
    _write_json(
        run_dir / "test_suggestions.json",
        {
            "suggestions": [
                {
                    "requirement_id": "R1",
                    "category": "C",
                    "description": "add one test",
                    "spec_quote": "quote one",
                    "spec_url": "https://example.test/spec#c",
                    "anchors": ["c"],
                    "related_tests": ["test.html"],
                    "target_directory": "tests/",
                }
            ]
        },
    )
    _write_json(
        run_dir / "wpt_checkout.json",
        {
            "path": "/cache/manifest.json",
            "created_at": "2026-11-25T00:00:00+00:00",
            "checkout": {"root": "/wpt", "head": PIN, "dirty": False},
        },
    )
    _write_json(
        run_dir / "meta.json",
        {"feature": FEATURE, "canary": CANARY, "wpt_pin": PIN},
    )
    return run_dir


def _load_inputs(run_dir: Path) -> tuple[GapPayload, set[str]]:
    requirements: Any = json.loads(
        (run_dir / "requirements.json").read_text(encoding="utf-8")
    )["requirements"]
    suggestions: Any = json.loads(
        (run_dir / "test_suggestions.json").read_text(encoding="utf-8")
    )["suggestions"]

    rows = [
        RequirementAudit(
            id=requirement["id"],
            category=requirement.get("category", ""),
            text=requirement.get("description", ""),
            status=requirement["status"].upper(),
            tests=requirement.get("tests", []),
        )
        for requirement in requirements
        if requirement.get("id") and requirement.get("status")
    ]
    suggestions_by_requirement: dict[str, list[str]] = {}
    batch_paths: set[str] = set()
    for requirement in requirements:
        batch_paths.update(requirement.get("tests") or [])
    for suggestion in suggestions:
        suggestions_by_requirement.setdefault(
            suggestion["requirement_id"], []
        ).append(suggestion["description"])
        batch_paths.update(suggestion.get("related_tests") or [])
        if suggestion.get("target_directory"):
            batch_paths.add(suggestion["target_directory"])

    payload: GapPayload = {
        "rows": rows,
        "suggestions_by_requirement": suggestions_by_requirement,
        "batch_paths": batch_paths,
        "spec_quotes": [
            requirement["spec_quote"]
            for requirement in requirements
            if requirement.get("spec_quote")
        ],
        "spec_quotes_by_requirement": {
            requirement["id"]: requirement["spec_quote"]
            for requirement in requirements
            if requirement.get("id") and requirement.get("spec_quote")
        },
        "spec_urls_by_requirement": {
            requirement["id"]: requirement["spec_url"]
            for requirement in requirements
            if requirement.get("id") and requirement.get("spec_url")
        },
    }
    return payload, {requirement["id"] for requirement in requirements}


def _issues(run_dir: Path) -> list[str]:
    payload, input_ids = _load_inputs(run_dir)
    return mechanical_issues(payload, input_ids)


def _row(
    req_id: str, status: str, tests: list[str] | None = None
) -> RequirementAudit:
    return RequirementAudit(
        id=req_id,
        category="C",
        text=f"text for {req_id}",
        status=status,
        tests=tests or [],
    )


def _scoring_payload(rows: list[RequirementAudit]) -> GapPayload:
    return {
        "rows": rows,
        "suggestions_by_requirement": {},
        "batch_paths": {"test.html", "withheld.html"},
        "spec_quotes": [],
        "spec_quotes_by_requirement": {},
        "spec_urls_by_requirement": {},
    }


def test_clean_synthetic_run_has_no_mechanical_issues(tmp_path: Path) -> None:
    assert _issues(_write_synthetic_run_dir(tmp_path)) == []


def test_assert_run_not_errored_accepts_valid_run(tmp_path: Path) -> None:
    assert_run_not_errored(_write_synthetic_run_dir(tmp_path))


def test_assert_run_not_errored_rejects_error_marker(tmp_path: Path) -> None:
    run_dir = _write_synthetic_run_dir(tmp_path)
    _write_json(run_dir / "error.json", {"failed": True, "error": "boom"})

    with pytest.raises(GapHarnessError, match="errored_run_is_error"):
        assert_run_not_errored(run_dir)


@pytest.mark.asyncio
async def test_generate_safe_raises_on_failure(
    mock_config: Config, mock_ui: MagicMock, mock_llm: MagicMock
) -> None:
    mock_llm.generate_content.side_effect = RuntimeError("boom")

    with pytest.raises(WorkflowError, match="coverage audit failed: boom"):
        await generate_safe(
            "prompt", "coverage audit", mock_llm, mock_ui, mock_config
        )

    mock_ui.error.assert_called_once()


def test_assert_run_is_pinned_valid_and_invalid(tmp_path: Path) -> None:
    run_dir = _write_synthetic_run_dir(tmp_path)
    assert_run_is_pinned(run_dir, PIN, CANARY)

    checkout_path = run_dir / "wpt_checkout.json"
    checkout: Any = json.loads(checkout_path.read_text(encoding="utf-8"))
    checkout["checkout"]["head"] = "wrong-pin"
    _write_json(checkout_path, checkout)
    with pytest.raises(
        GapHarnessError, match="wpt_checkout_head_equals_pin_and_clean"
    ):
        assert_run_is_pinned(run_dir, PIN, CANARY)

    checkout["checkout"]["head"] = PIN
    checkout["checkout"]["dirty"] = True
    _write_json(checkout_path, checkout)
    with pytest.raises(
        GapHarnessError, match="wpt_checkout_head_equals_pin_and_clean"
    ):
        assert_run_is_pinned(run_dir, PIN, CANARY)

    checkout["checkout"]["dirty"] = False
    _write_json(checkout_path, checkout)
    _write_json(run_dir / "meta.json", {"canary": "wrong-canary"})
    with pytest.raises(GapHarnessError, match="run canary"):
        assert_run_is_pinned(run_dir, PIN, CANARY)

    (run_dir / "meta.json").unlink()
    with pytest.raises(GapHarnessError, match="meta.json missing"):
        assert_run_is_pinned(run_dir, PIN, CANARY)


def test_mechanical_issues_flags_missing_requirement_id(
    tmp_path: Path,
) -> None:
    run_dir = _write_synthetic_run_dir(tmp_path)
    requirements_path = run_dir / "requirements.json"
    data: Any = json.loads(requirements_path.read_text(encoding="utf-8"))
    data["requirements"][1].pop("status")
    _write_json(requirements_path, data)

    assert "input R2 missing from requirement rows" in _issues(run_dir)


def test_mechanical_issues_flags_duplicate_requirement_id(
    tmp_path: Path,
) -> None:
    run_dir = _write_synthetic_run_dir(tmp_path)
    requirements_path = run_dir / "requirements.json"
    data: Any = json.loads(requirements_path.read_text(encoding="utf-8"))
    data["requirements"][1]["id"] = "R1"
    _write_json(requirements_path, data)

    assert "R1 appears 2 times" in _issues(run_dir)


def test_mechanical_issues_flags_missing_suggestion(tmp_path: Path) -> None:
    run_dir = _write_synthetic_run_dir(tmp_path)
    _write_json(run_dir / "test_suggestions.json", {"suggestions": []})

    assert "no suggestion for R1" in _issues(run_dir)


def test_mechanical_issues_flags_empty_batch(tmp_path: Path) -> None:
    run_dir = _write_synthetic_run_dir(tmp_path)
    requirements_path = run_dir / "requirements.json"
    data: Any = json.loads(requirements_path.read_text(encoding="utf-8"))
    data["requirements"][1]["tests"] = []
    _write_json(requirements_path, data)
    _write_json(
        run_dir / "test_suggestions.json",
        {
            "suggestions": [
                {
                    "requirement_id": "R1",
                    "description": "add one test",
                    "related_tests": [],
                    "target_directory": None,
                }
            ]
        },
    )

    assert "injected test batch is empty" in _issues(run_dir)


def test_mechanical_issues_flags_quote_without_spec_url(
    tmp_path: Path,
) -> None:
    run_dir = _write_synthetic_run_dir(tmp_path)
    requirements_path = run_dir / "requirements.json"
    data: Any = json.loads(requirements_path.read_text(encoding="utf-8"))
    data["requirements"][1]["spec_url"] = None
    _write_json(requirements_path, data)

    assert "spec_quote has no spec_url: R2" in _issues(run_dir)


def test_summary_records_model_and_provider(tmp_path: Path) -> None:
    summary = GapScoreSummary(
        verdict_flip_rate=0.0,
        mechanical_failures=0,
        model="test-model",
        provider="test-provider",
    )

    write_score(tmp_path / "score", summary)

    data: Any = json.loads(
        (tmp_path / "score" / "score.json").read_text(encoding="utf-8")
    )
    assert data["model"] == "test-model"
    assert data["provider"] == "test-provider"


def test_verdict_flip_rate_is_keyed_on_input_requirement_id() -> None:
    payloads = {
        "rep-0": _scoring_payload(
            [
                _row("R1", "COVERED"),
                _row("R2", "UNCOVERED"),
                _row("R3", "COVERED"),
            ]
        ),
        "rep-1": _scoring_payload(
            [
                _row("R1", "UNCOVERED"),
                _row("R2", "UNCOVERED"),
                _row("R3", "UNCOVERED"),
            ]
        ),
    }

    assert score_verdict_flip_rate(payloads, {"R1", "R2"}) == 0.5


def test_verdict_flip_rate_counts_absent_requirement_as_flip() -> None:
    payloads = {
        "rep-0": _scoring_payload([_row("R1", "COVERED")]),
        "rep-1": _scoring_payload([]),
    }

    assert score_verdict_flip_rate(payloads, {"R1"}) == 1.0


def test_verdict_flip_rate_without_requirements_is_zero() -> None:
    assert score_verdict_flip_rate({}, set()) == 0.0
