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

"""Tests for judge-only gap matching."""

import json
from pathlib import Path

import pytest
import yaml

from benchmark.gap_catalog import load_catalog
from benchmark.gap_judge import (
    judge_behavior_matches,
    matched_judge_behavior_ids,
)
from benchmark.gap_matcher import SuggestionRecord, match_catalog, score_catalog


def _catalog(tmp_path: Path) -> object:
    path = tmp_path / "audiolistener.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "feature": "audiolistener",
                "canary": "guid",
                "wpt_upstream_commit": "pin",
                "spec_urls": ["https://example.test/#spec"],
                "behaviors": [
                    {
                        "id": "interface-members-exist",
                        "behavior": "the AudioListener interface exposes its nine params and two methods with their Web IDL types",
                        "status": "covered",
                        "tests": ["webaudio/idlharness.https.window.js"],
                        "match": "judge",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return load_catalog(path)


def test_judge_only_behavior_unmatched_without_verdict(tmp_path: Path) -> None:
    catalog = _catalog(tmp_path)
    suggestions = [
        SuggestionRecord(
            "R1", "tests setOrientation", ["dom-audiolistener-setorientation"]
        )
    ]

    matches = match_catalog(catalog, suggestions)  # type: ignore[arg-type]
    score = score_catalog(catalog, matches)  # type: ignore[arg-type]

    assert score.covered.behaviors_matched == 0
    assert score.covered.behaviors_total == 1


def test_judge_positive_verdict_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = _catalog(tmp_path)
    suggestions = [
        SuggestionRecord(
            "R1",
            "idlharness validates AudioListener members and method signatures",
            [],
        )
    ]

    async def fake_judge_once(**kwargs):  # type: ignore[no-untyped-def]
        return {
            "matched": True,
            "evidence": "covers interface",
            "reason": "ok",
            "confidence": "high",
        }

    monkeypatch.setattr("benchmark.gap_judge._judge_once", fake_judge_once)

    verdicts, failures = judge_behavior_matches(
        catalog=catalog,  # type: ignore[arg-type]
        suggestions=suggestions,
        spec_quotes_by_requirement={},
        config=object(),  # type: ignore[arg-type]
        model="test-model",
        wpt_pin="pin",
        catalog_content_sha256="hash",
        canary="canary",
        cache_path=tmp_path / "cache.json",
    )
    score = score_catalog(catalog, [], judge_matches=matched_judge_behavior_ids(verdicts))  # type: ignore[arg-type]

    assert failures == 0
    assert len(verdicts) == 1
    assert verdicts[0].matched is True
    assert score.covered.behaviors_matched == 1
    assert (tmp_path / "cache.json").exists()


def test_judge_cache_hit_does_not_call_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = _catalog(tmp_path)
    suggestions = [
        SuggestionRecord("R1", "idlharness validates AudioListener members", [])
    ]
    calls = {"n": 0}

    async def fake_judge_once(**kwargs):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        return {
            "matched": True,
            "evidence": "e",
            "reason": "r",
            "confidence": "high",
        }

    monkeypatch.setattr("benchmark.gap_judge._judge_once", fake_judge_once)
    cache = tmp_path / "cache.json"
    kwargs = {
        "catalog": catalog,  # type: ignore[arg-type]
        "suggestions": suggestions,
        "spec_quotes_by_requirement": {},
        "config": object(),  # type: ignore[arg-type]
        "model": "test-model",
        "wpt_pin": "pin",
        "catalog_content_sha256": "hash",
        "canary": "canary",
        "cache_path": cache,
    }
    judge_behavior_matches(**kwargs)  # type: ignore[arg-type]
    judge_behavior_matches(**kwargs)  # type: ignore[arg-type]

    assert calls["n"] == 1
    payload = json.loads(cache.read_text(encoding="utf-8"))
    assert len(payload["verdicts"]) == 1


def test_judge_cache_miss_on_key_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = _catalog(tmp_path)
    suggestions = [
        SuggestionRecord("R1", "idlharness validates AudioListener members", [])
    ]
    calls = {"n": 0}

    async def fake_judge_once(**kwargs):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        return {
            "matched": True,
            "evidence": "e",
            "reason": "r",
            "confidence": "high",
        }

    monkeypatch.setattr("benchmark.gap_judge._judge_once", fake_judge_once)
    cache = tmp_path / "cache.json"
    common = {
        "catalog": catalog,  # type: ignore[arg-type]
        "suggestions": suggestions,
        "spec_quotes_by_requirement": {},
        "config": object(),  # type: ignore[arg-type]
        "model": "test-model",
        "wpt_pin": "pin",
        "catalog_content_sha256": "hash",
        "canary": "canary",
        "cache_path": cache,
    }
    judge_behavior_matches(**common)  # type: ignore[arg-type]
    judge_behavior_matches(**{**common, "model": "other-model"})  # type: ignore[arg-type]

    assert calls["n"] == 2


def test_judge_failure_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = _catalog(tmp_path)
    suggestions = [
        SuggestionRecord("R1", "idlharness validates AudioListener members", [])
    ]

    async def fake_judge_once(**kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("boom")

    monkeypatch.setattr("benchmark.gap_judge._judge_once", fake_judge_once)

    verdicts, failures = judge_behavior_matches(
        catalog=catalog,  # type: ignore[arg-type]
        suggestions=suggestions,
        spec_quotes_by_requirement={},
        config=object(),  # type: ignore[arg-type]
        model="test-model",
        wpt_pin="pin",
        catalog_content_sha256="hash",
        canary="canary",
        cache_path=tmp_path / "cache.json",
    )

    assert verdicts == []
    assert failures == 1
