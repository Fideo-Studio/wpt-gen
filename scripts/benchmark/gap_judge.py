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
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from google.adk.agents import Agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools.function_tool import FunctionTool
from google.genai import types
from jinja2 import Environment, FileSystemLoader

from benchmark.gap_catalog import Behavior, Catalog
from benchmark.gap_matcher import SuggestionRecord
from wptgen.agents.provider import (
    create_adk_model,
    qualify_adk_model,
    setup_adk_environment,
)
from wptgen.config import TEMPLATE_DIR, Config
from wptgen.models import WorkflowPhase

_jinja_env = Environment(loader=FileSystemLoader(TEMPLATE_DIR))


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


def _spec_quote_for(
    suggestion: SuggestionRecord, spec_quotes_by_requirement: dict[str, str]
) -> str:
    return spec_quotes_by_requirement.get(suggestion.requirement_id, "")


def _system_instruction() -> str:
    return _jinja_env.get_template("gap_judge_system.jinja").render()


def _prompt(
    *,
    behavior: Behavior,
    suggestion: SuggestionRecord,
    spec_quote: str,
) -> str:
    anchors = ", ".join(suggestion.anchors) or "(none)"
    quote = spec_quote or "(none)"
    return _jinja_env.get_template("gap_judge.jinja").render(
        behavior=behavior,
        suggestion_id=_suggestion_id(suggestion),
        suggestion=suggestion,
        anchors=anchors,
        quote=quote,
    )


def prompt_version() -> str:
    """Derive the cache version from the rendered judge prompts."""
    prompt = _prompt(
        behavior=Behavior(
            behavior_id="prompt-version",
            behavior="prompt-version behavior",
            status="gap",
            judge_only=True,
        ),
        suggestion=SuggestionRecord(
            requirement_id="prompt-version",
            description="prompt-version suggestion",
            anchors=[],
        ),
        spec_quote="",
    )
    digest = hashlib.sha256(
        f"{_system_instruction()}\0{prompt}".encode()
    ).hexdigest()
    return f"gap-judge-{digest[:12]}"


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
    model_string = qualify_adk_model(config, model_string)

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
        instruction=_system_instruction(),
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

    version = prompt_version()
    verdicts_by_key: dict[str, dict[str, Any]] = {}
    if cache_path is not None:
        verdicts_by_key.update(_load_cache(cache_path))

    verdicts: list[JudgeVerdict] = []
    failures = 0
    # Keep this sequential: the judge-only matrix is small, and each verdict
    # rewrites the whole private cache file.
    for behavior in judge_behaviors:
        for suggestion in suggestions:
            sid = _suggestion_id(suggestion)
            key = cache_key(
                catalog_content_sha256=catalog_content_sha256,
                wpt_pin=wpt_pin,
                behavior_id=behavior.behavior_id,
                suggestion_hash_value=suggestion_hash(suggestion),
                model=model,
                prompt_version=version,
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
                            cached.get("prompt_version", version)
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
            except Exception as exc:
                failures += 1
                sys.stderr.write(
                    f"[warn] judge failed for {behavior.behavior_id} ({sid}): "
                    f"{exc}\n"
                )
                continue
            verdict = JudgeVerdict(
                behavior_id=behavior.behavior_id,
                suggestion_id=sid,
                matched=bool(raw.get("matched", False)),
                evidence=str(raw.get("evidence", "")),
                reason=str(raw.get("reason", "")),
                confidence=str(raw.get("confidence", "")),
                judge_model=model,
                prompt_version=version,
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
