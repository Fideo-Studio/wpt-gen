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

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from benchmark import gap_judge
from benchmark.gap_catalog import Catalog, load_catalog
from benchmark.gap_judge import (
    judge_behavior_matches,
    matched_judge_behavior_ids,
)
from benchmark.gap_matcher import SuggestionRecord, match_catalog, score_catalog
from wptgen.config import Config


def _catalog(tmp_path: Path) -> Catalog:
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


def _config() -> Config:
    return Config(
        provider="gemini",
        default_model="test-model",
        api_key=None,
        categories={},
        phase_model_mapping={},
    )


def _patch_judge(
    monkeypatch: pytest.MonkeyPatch,
    *,
    result: dict[str, Any] | None = None,
    error: Exception | None = None,
) -> dict[str, int]:
    calls = {"n": 0}

    async def fake_judge_once(**kwargs: Any) -> dict[str, Any]:
        calls["n"] += 1
        if error is not None:
            raise error
        return result or {
            "matched": True,
            "evidence": "e",
            "reason": "r",
            "confidence": "high",
        }

    monkeypatch.setattr("benchmark.gap_judge._judge_once", fake_judge_once)
    return calls


def _judge_kwargs(
    catalog: Catalog,
    suggestions: list[SuggestionRecord],
    cache_path: Path,
    *,
    config: Config | None = None,
    model: str = "test-model",
) -> dict[str, Any]:
    return {
        "catalog": catalog,
        "suggestions": suggestions,
        "spec_quotes_by_requirement": {},
        "config": config or _config(),
        "model": model,
        "wpt_pin": "pin",
        "catalog_content_sha256": "hash",
        "canary": "canary",
        "cache_path": cache_path,
    }


def test_judge_only_behavior_unmatched_without_verdict(tmp_path: Path) -> None:
    catalog = _catalog(tmp_path)
    suggestions = [
        SuggestionRecord(
            "R1", "tests setOrientation", ["dom-audiolistener-setorientation"]
        )
    ]

    matches = match_catalog(catalog, suggestions)
    score = score_catalog(catalog, matches)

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
    _patch_judge(monkeypatch)

    verdicts, failures = judge_behavior_matches(
        **_judge_kwargs(catalog, suggestions, tmp_path / "cache.json")
    )
    score = score_catalog(
        catalog,
        [],
        judge_matches=matched_judge_behavior_ids(verdicts),
        judge_reviewed=len(verdicts),
    )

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
    calls = _patch_judge(monkeypatch)
    cache = tmp_path / "cache.json"
    kwargs = _judge_kwargs(catalog, suggestions, cache)

    judge_behavior_matches(**kwargs)
    judge_behavior_matches(**kwargs)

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
    calls = _patch_judge(monkeypatch)
    common = _judge_kwargs(catalog, suggestions, tmp_path / "cache.json")

    judge_behavior_matches(**common)
    judge_behavior_matches(**{**common, "model": "other-model"})

    assert calls["n"] == 2


def test_prompt_version_tracks_rendered_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = gap_judge._prompt
    baseline = gap_judge.prompt_version()

    def changed_prompt(**kwargs: Any) -> str:
        return original(**kwargs) + "\nchanged"

    monkeypatch.setattr(gap_judge, "_prompt", changed_prompt)

    assert gap_judge.prompt_version() != baseline


def test_judge_cache_miss_on_prompt_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = _catalog(tmp_path)
    suggestions = [
        SuggestionRecord("R1", "idlharness validates AudioListener members", [])
    ]
    calls = _patch_judge(monkeypatch)
    versions = iter(["gap-judge-old", "gap-judge-new"])
    monkeypatch.setattr(gap_judge, "prompt_version", lambda: next(versions))
    kwargs = _judge_kwargs(catalog, suggestions, tmp_path / "cache.json")

    judge_behavior_matches(**kwargs)
    judge_behavior_matches(**kwargs)

    assert calls["n"] == 2


def test_judge_failure_is_reported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    catalog = _catalog(tmp_path)
    suggestions = [
        SuggestionRecord("R1", "idlharness validates AudioListener members", [])
    ]
    _patch_judge(monkeypatch, error=RuntimeError("boom"))

    verdicts, failures = judge_behavior_matches(
        **_judge_kwargs(catalog, suggestions, tmp_path / "cache.json")
    )

    assert verdicts == []
    assert failures == 1
    err = capsys.readouterr().err
    assert "judge failed for interface-members-exist" in err
    assert "boom" in err


def test_judge_once_uses_passed_lightweight_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config()
    seen: dict[str, str] = {}
    tool: dict[str, Any] = {}

    def fake_setup(loaded: Config, model: str) -> str:
        seen["setup_model"] = model
        return model

    class FakeFunctionTool:
        def __init__(self, func: Any) -> None:
            tool["func"] = func

    class FakeAgent:
        def __init__(self, **kwargs: Any) -> None:
            seen["agent_model"] = str(kwargs["model"])

    class FakeSessionService:
        async def create_session(self, **kwargs: Any) -> Any:
            return SimpleNamespace(id="session")

        async def delete_session(self, **kwargs: Any) -> None:
            return None

    class FakeRunner:
        def __init__(self, **kwargs: Any) -> None:
            return None

        async def run_async(self, **kwargs: Any) -> Any:
            tool["func"](True, "evidence", "reason", "high")
            if False:
                yield None

        async def close(self) -> None:
            return None

    monkeypatch.setattr(gap_judge, "setup_adk_environment", fake_setup)
    monkeypatch.setattr(
        gap_judge, "qualify_adk_model", lambda loaded, model: f"q/{model}"
    )
    monkeypatch.setattr(
        gap_judge, "create_adk_model", lambda loaded, model: model
    )
    monkeypatch.setattr(gap_judge, "FunctionTool", FakeFunctionTool)
    monkeypatch.setattr(gap_judge, "Agent", FakeAgent)
    monkeypatch.setattr(gap_judge, "InMemorySessionService", FakeSessionService)
    monkeypatch.setattr(gap_judge, "Runner", FakeRunner)

    result = asyncio.run(
        gap_judge._judge_once(
            config=config,
            model="gemini-light",
            behavior=_catalog(tmp_path).behaviors[0],
            suggestion=SuggestionRecord("R1", "a suggestion", []),
            spec_quote="quote",
        )
    )

    assert result["matched"] is True
    assert seen["setup_model"] == "gemini-light"
    assert seen["agent_model"] == "q/gemini-light"
