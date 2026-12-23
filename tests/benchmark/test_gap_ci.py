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

"""Tests for the gap suite's Cloud Build shape."""

from pathlib import Path
from typing import Any, cast

import yaml

CLOUDBUILD_PATH = Path(__file__).resolve().parents[2] / "cloudbuild.yaml"
CONFIG: dict[str, Any] = cast(
    dict[str, Any], yaml.safe_load(CLOUDBUILD_PATH.read_text(encoding="utf-8"))
)


def _step(step_id: str) -> dict[str, Any]:
    steps = cast(list[dict[str, Any]], CONFIG["steps"])
    return next(step for step in steps if step["id"] == step_id)


def _script(step_id: str) -> str:
    args = cast(list[str], _step(step_id)["args"])
    assert args[0] == "-c"
    return args[1]


def test_gap_substitutions_are_wired() -> None:
    substitutions = cast(dict[str, str], CONFIG["substitutions"])

    assert "_SUITE" not in substitutions
    assert substitutions["_MANIFEST"] == "benchmarks/manifest.yaml"
    assert substitutions["_GAP_MANIFEST"] == "benchmarks/gap/manifest.yaml"
    assert substitutions["_CATALOG_DIR"] == "benchmarks/gap/catalogs"
    assert substitutions["_GAP_SELECT"] == "--feature-set dev"
    assert substitutions["_GAP_REPEATS"] == "3"
    assert substitutions["_GAP_JOBS"] == "4"
    assert substitutions["_GAP_MIN_RECALL"] == ""
    assert substitutions["_GAP_MAX_MECHANICAL"] == "0"
    assert substitutions["_ARTIFACT_BUCKET"] == ""
    assert substitutions["_PR_NUMBER"] == ""
    assert substitutions["_WPT_PIN"] == ""


def test_no_literal_wpt_pin_default() -> None:
    substitutions = cast(dict[str, str], CONFIG["substitutions"])

    assert not any(
        len(value) == 40 and all(char in "0123456789abcdef" for char in value)
        for value in substitutions.values()
    )


def test_read_wpt_pin_uses_configured_manifest() -> None:
    script = _script("read-wpt-pin")

    assert '"${_MANIFEST}"' in script
    assert '"${_GAP_MANIFEST}"' in script
    assert '"$${gap_pin}" != "$${eval_pin}"' in script
    assert "WPT pin drift" in script
    assert "wpt_upstream_commit" in script
    assert "/workspace/wpt-pin" in script
    assert "/workspace/wpt-pin" in _script("clone-wpt")


def test_gap_step_skips_pin_override_and_records_success() -> None:
    script = _script("run-gap-benchmark")

    assert 'if [ -n "${_WPT_PIN}" ]' in script
    assert script.index('if [ -n "${_WPT_PIN}" ]') < script.index(
        "scripts/benchmark/gap_runner.py"
    )
    assert 'echo "0" > /workspace/gap-status' in script


def test_evaluator_and_gap_steps_run_on_every_build() -> None:
    eval_script = _script("run-benchmark")
    gap_script = _script("run-gap-benchmark")

    assert "_SUITE" not in eval_script
    assert "_SUITE" not in gap_script
    assert "scripts/benchmark/run_benchmark.py" in eval_script
    assert "scripts/benchmark/gap_runner.py" in gap_script
    # Gap runs after evaluator because both mutate /workspace/wpt; the
    # evaluator still exits 0 on failure so the gap suite still runs.
    assert _step("run-benchmark")["waitFor"] == ["clone-wpt"]
    assert _step("run-gap-benchmark")["waitFor"] == ["run-benchmark"]
    assert "/workspace/evaluator-status" in eval_script
    assert "/workspace/gap-status" in gap_script


def test_final_step_fails_build_when_either_suite_fails() -> None:
    step = _step("check-benchmark-status")
    script = _script("check-benchmark-status")

    assert step["waitFor"] == ["run-benchmark", "run-gap-benchmark"]
    assert "/workspace/$${name}-status" in script
    assert "for name in evaluator gap" in script
    assert 'exit "$${status}"' in script


def test_gap_step_wires_flags_and_private_upload_before_exit() -> None:
    script = _script("run-gap-benchmark")

    for needle in (
        "scripts/benchmark/gap_runner.py",
        '--manifest "${_GAP_MANIFEST}"',
        '--catalog-dir "${_CATALOG_DIR}"',
        "--out /workspace/bench-runs/gap",
        '--repeats "${_GAP_REPEATS}"',
        '--jobs "${_GAP_JOBS}"',
        'if [ -n "${_GAP_MIN_RECALL}" ]',
        '--min-gap-recall "${_GAP_MIN_RECALL}"',
        "--max-mechanical-issues",
        '--report-bucket "${_ARTIFACT_BUCKET}"',
    ):
        assert needle in script
    assert script.index("--report-bucket") < script.index(
        'echo "$${bench_status}" > /workspace/gap-status'
    )


def test_gap_pr_comment_uses_aggregate_report_only() -> None:
    script = _script("run-gap-benchmark")

    assert "gap_report=/workspace/bench-runs/gap/report.md" in script
    assert '--body-file "$${gap_report}"' in script
    assert "find bench-runs" not in script
    assert "gap-summary.json" not in script
    assert "catalog_matches.json" not in script
    assert "judge_verdicts.json" not in script


def test_gap_step_keeps_evaluator_build_plumbing() -> None:
    gap_step = _step("run-gap-benchmark")

    assert gap_step["name"] == "python:3.13-slim"
    assert "GOOGLE_GENAI_USE_VERTEXAI=true" in gap_step["env"]
    assert "BUILD_ID=$BUILD_ID" in gap_step["env"]
    assert "PR_NUMBER=$_PR_NUMBER" in gap_step["env"]
    assert gap_step["secretEnv"] == ["GH_TOKEN"]
    assert CONFIG["timeout"] == "14400s"
    assert CONFIG["options"]["machineType"] == "E2_HIGHCPU_32"
    assert CONFIG["options"]["logging"] == "CLOUD_LOGGING_ONLY"


def test_no_public_report_surface_configuration() -> None:
    lines = [
        line
        for line in CLOUDBUILD_PATH.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    ]
    text = "\n".join(lines).lower()

    for needle in ("cdn", "x-robots-tag", "robots.txt", "ai.txt", "gs://"):
        assert needle not in text
