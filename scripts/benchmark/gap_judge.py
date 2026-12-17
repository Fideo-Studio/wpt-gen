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

"""Judge verdicts for catalog behaviors that need semantic review."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from google.adk.agents import Agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools.function_tool import FunctionTool
from google.genai import types

from benchmark.gap_catalog import Behavior, Catalog
from benchmark.gap_matcher import SuggestionRecord
from wptgen.agents.provider import create_adk_model, setup_adk_environment
from wptgen.config import Config
from wptgen.models import WorkflowPhase

PROMPT_VERSION = "gap-judge-v1"


@dataclass(frozen=True)
class JudgeVerdict:
    """One judge decision for a behavior/suggestion pair."""

    behavior_id: str
    suggestion_id: str
    matched: bool
    evidence: str
    reason: str
    confidence: str
    judge_model: str
    prompt_version: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready verdict."""
        return asdict(self)


def _suggestion_id(suggestion: SuggestionRecord) -> str:
    """Return a stable candidate id for a suggestion."""
    digest = hashlib.sha256(
        f"{suggestion.requirement_id}\n{suggestion.description}".encode()
    ).hexdigest()[:16]
    if suggestion.requirement_id:
        return f"{suggestion.requirement_id}:{digest}"
    return digest


def suggestion_hash(suggestion: SuggestionRecord) -> str:
    """Hash the suggestion content used for cache keys."""
    return hashlib.sha256(
        json.dumps(
            {
                "requirement_id": suggestion.requirement_id,
                "description": suggestion.description,
                "anchors": suggestion.anchors,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def cache_key(
    *,
    catalog_content_sha256: str,
    wpt_pin: str,
    behavior_id: str,
    suggestion_hash_value: str,
    model: str,
    prompt_version: str,
    canary: str,
) -> str:
    """Build a content-addressed cache key for one judge decision."""
    payload = {
        "catalog_content_sha256": catalog_content_sha256,
        "wpt_pin": wpt_pin,
        "behavior_id": behavior_id,
        "suggestion_hash": suggestion_hash_value,
        "model": model,
        "prompt_version": prompt_version,
        "canary": canary,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _load_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    verdicts = data.get("verdicts")
    if not isinstance(verdicts, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for key, value in verdicts.items():
        if isinstance(key, str) and isinstance(value, dict):
            out[key] = value
    return out


def _write_cache(path: Path, verdicts: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"verdicts": verdicts}, indent=2) + "\n", encoding="utf-8"
    )


def _candidate_suggestions(
    behavior: Behavior, suggestions: list[SuggestionRecord]
) -> list[SuggestionRecord]:
    del behavior
    # Judge-only behaviors have no anchors/terms, so all suggestions are
    # candidates. The judge decides whether a suggestion covers the behavior.
    return suggestions


def _spec_quote_for(
    suggestion: SuggestionRecord, spec_quotes_by_requirement: dict[str, str]
) -> str:
    return spec_quotes_by_requirement.get(suggestion.requirement_id, "")


def _prompt(
    *,
    behavior: Behavior,
    suggestion: SuggestionRecord,
    spec_quote: str,
) -> str:
    anchors = ", ".join(suggestion.anchors) or "(none)"
    quote = spec_quote or "(none)"
    return "\n".join(
        [
            "Decide whether this test suggestion covers the catalog behavior.",
            "",
            "Answer with the report_judgment tool only.",
            "Set matched=true only when the suggestion clearly tests the behavior.",
            "If the suggestion is only related, too vague, or covers a different case, set matched=false.",
            "",
            f"Behavior ID: {behavior.behavior_id}",
            f"Behavior: {behavior.behavior}",
            f"Suggestion ID: {_suggestion_id(suggestion)}",
            f"Suggestion: {suggestion.description}",
            f"Suggestion anchors: {anchors}",
            f"Spec quote: {quote}",
        ]
    )


async def _judge_once(
    *,
    config: Config,
    model: str,
    behavior: Behavior,
    suggestion: SuggestionRecord,
    spec_quote: str,
) -> dict[str, Any]:
    model_string = setup_adk_environment(
        config, config.get_model_for_phase(WorkflowPhase.CONFORMANCE_EVALUATION)
    )
    if not model_string:
        model_string = model
    if config.provider.lower() == "anthropic" and not model_string.startswith(
        "anthropic/"
    ):
        model_string = f"anthropic/{model_string}"
    elif config.provider.lower() == "openai" and not model_string.startswith(
        "openai/"
    ):
        model_string = f"openai/{model_string}"

    reported: list[dict[str, Any]] = []

    def report_judgment(
        matched: bool,
        evidence: str = "",
        reason: str = "",
        confidence: str = "medium",
    ) -> dict[str, Any]:
        """Report whether the suggestion covers the behavior."""
        reported.append(
            {
                "matched": bool(matched),
                "evidence": str(evidence),
                "reason": str(reason),
                "confidence": str(confidence),
            }
        )
        return {"status": "ok"}

    agent = Agent(
        name="gap_judge",
        model=create_adk_model(config, model_string),
        instruction=(
            "You judge whether a WPT test suggestion covers a specific "
            "catalog behavior. Use report_judgment exactly once."
        ),
        tools=[FunctionTool(func=report_judgment)],
    )
    session_service = InMemorySessionService()
    session = await session_service.create_session(
        app_name="wpt-gen-gap-judge",
        user_id="cli_user",
        session_id=f"gap-judge-{re.sub(r'[^A-Za-z0-9_-]+', '-', behavior.behavior_id)}",
    )
    runner = Runner(
        agent=agent,
        app_name="wpt-gen-gap-judge",
        session_service=session_service,
    )
    prompt = _prompt(
        behavior=behavior, suggestion=suggestion, spec_quote=spec_quote
    )
    content = types.Content(role="user", parts=[types.Part(text=prompt)])
    try:
        async for _ in runner.run_async(
            session_id=session.id, user_id="cli_user", new_message=content
        ):
            pass
    finally:
        await runner.close()
        await session_service.delete_session(
            app_name="wpt-gen-gap-judge",
            user_id="cli_user",
            session_id=session.id,
        )
    if not reported:
        raise RuntimeError("judge did not report a verdict")
    return reported[-1]


def judge_behavior_matches(
    *,
    catalog: Catalog,
    suggestions: list[SuggestionRecord],
    spec_quotes_by_requirement: dict[str, str],
    config: Config,
    model: str,
    wpt_pin: str,
    catalog_content_sha256: str,
    canary: str,
    cache_path: Path | None = None,
) -> tuple[list[JudgeVerdict], int]:
    """Return verdicts and the number of judge failures."""
    judge_behaviors = [b for b in catalog.behaviors if b.judge_only]
    if not judge_behaviors:
        return [], 0

    verdicts_by_key: dict[str, dict[str, Any]] = {}
    if cache_path is not None:
        verdicts_by_key.update(_load_cache(cache_path))

    verdicts: list[JudgeVerdict] = []
    failures = 0
    for behavior in judge_behaviors:
        for suggestion in _candidate_suggestions(behavior, suggestions):
            sid = _suggestion_id(suggestion)
            key = cache_key(
                catalog_content_sha256=catalog_content_sha256,
                wpt_pin=wpt_pin,
                behavior_id=behavior.behavior_id,
                suggestion_hash_value=suggestion_hash(suggestion),
                model=model,
                prompt_version=PROMPT_VERSION,
                canary=canary,
            )
            cached = verdicts_by_key.get(key)
            if cached is not None:
                verdicts.append(
                    JudgeVerdict(
                        behavior_id=str(cached["behavior_id"]),
                        suggestion_id=str(cached["suggestion_id"]),
                        matched=bool(cached["matched"]),
                        evidence=str(cached.get("evidence", "")),
                        reason=str(cached.get("reason", "")),
                        confidence=str(cached.get("confidence", "")),
                        judge_model=str(cached.get("judge_model", model)),
                        prompt_version=str(
                            cached.get("prompt_version", PROMPT_VERSION)
                        ),
                    )
                )
                continue
            try:
                raw = asyncio.run(
                    _judge_once(
                        config=config,
                        model=model,
                        behavior=behavior,
                        suggestion=suggestion,
                        spec_quote=_spec_quote_for(
                            suggestion, spec_quotes_by_requirement
                        ),
                    )
                )
            except Exception:
                failures += 1
                continue
            verdict = JudgeVerdict(
                behavior_id=behavior.behavior_id,
                suggestion_id=sid,
                matched=bool(raw.get("matched", False)),
                evidence=str(raw.get("evidence", "")),
                reason=str(raw.get("reason", "")),
                confidence=str(raw.get("confidence", "")),
                judge_model=model,
                prompt_version=PROMPT_VERSION,
            )
            verdicts.append(verdict)
            verdicts_by_key[key] = verdict.to_dict()
            if cache_path is not None:
                _write_cache(cache_path, verdicts_by_key)
    return verdicts, failures


def matched_judge_behavior_ids(verdicts: list[JudgeVerdict]) -> set[str]:
    """Return behavior IDs with at least one positive verdict."""
    return {verdict.behavior_id for verdict in verdicts if verdict.matched}


def write_judge_verdicts(run_dir: Path, verdicts: list[JudgeVerdict]) -> Path:
    """Write private judge verdicts for one repeat."""
    path = run_dir / "judge_verdicts.json"
    payload = {"verdicts": [verdict.to_dict() for verdict in verdicts]}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
