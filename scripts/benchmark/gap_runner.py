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

"""CI-only gap-analysis suite runner.

Runs a black-box requirements extraction and coverage audit for each manifest
entry, scores the current gap analysis, and writes ``report.json``,
``report.md``, ``score.json``, and ``gap-summary.json``. No generated tests are
produced or scored on this path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent.parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from benchmark.gap_catalog import (  # noqa: E402
    Catalog,
    load_catalog,
    validate_catalog_against_checkout,
)
from benchmark.gap_manifest import (  # noqa: E402
    GapEntry,
    GapManifestError,
    load_gap_manifest,
    select_gap_entries,
)
from benchmark.gap_judge import (  # noqa: E402
    judge_behavior_matches,
    matched_judge_behavior_ids,
    write_judge_verdicts,
)
from benchmark.gap_matcher import (  # noqa: E402
    CatalogScore,
    SuggestionRecord,
    aggregate_catalog_scores,
    load_suggestions,
    match_catalog,
    score_catalog,
    write_catalog_matches,
)
from benchmark.gap_payload import GapPayload  # noqa: E402
from benchmark.gap_preflight import (  # noqa: E402
    _git_output,
    run_gap_preflight,
)
from benchmark.gap_score_report import (  # noqa: E402
    build_report_markdown,
    catalog_section,
    provenance_section,
    write_score,
)
from benchmark.gap_scoring import (  # noqa: E402
    MECHANICAL_CHECKS,
    UNMAPPED_SUGGESTIONS_KEY,
    GapHarnessError,
    GapQualityThresholds,
    GapScoreSummary,
    check_gap_quality_gates,
    check_run_mechanics,
    resolve_run_model_provider,
    summarize_flip_rates,
    summarize_gap_recalls,
)
from benchmark.gap_upload import (  # noqa: E402
    create_gcs_upload_backend,
    parse_report_bucket,
    upload_bundle,
    write_gap_summary,
)
from benchmark.manifest import ManifestError  # noqa: E402
from wptgen.config import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    Config,
    load_config,
)
from wptgen.models import WorkflowPhase  # noqa: E402
from wptgen.phases.report_render import RequirementAudit  # noqa: E402

REPORT_BUCKET_ENV_VARS = ("GAP_REPORT_BUCKET", "REPORT_BUCKET")
REPORT_PR_ENV_VARS = ("GAP_PR_NUMBER", "PR_NUMBER")

MAX_RETRIES = 3
BASE_BACKOFF_SECONDS = 5.0
# One full suggestions-only run per dev pilot feature
AUDIT_TIMEOUT_SECONDS = 600

_REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class JudgeRepeatResult:
    matched_behavior_ids: set[str]
    reviewed: int
    failures: int


def catalog_sha256(path: Path) -> str:
    """Hash a catalog's bytes for provenance, independent of its contents."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _catalog_display_path(path: Path) -> str:
    """Show repo-relative catalog paths when possible, otherwise absolute."""
    try:
        return path.resolve().relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def repo_commit(repo_root: Path = _REPO_ROOT) -> str | None:
    """Return the repo HEAD commit used in run/report provenance."""
    try:
        return _git_output(repo_root, "rev-parse", "HEAD").strip() or None
    except GapHarnessError:
        return None


def assert_no_generation(run_dir: Path) -> None:
    """Reject generated-test artifacts in a CI-only gap run dir."""
    generated = run_dir / "generated_tests.json"
    nested = run_dir / "generated_tests" / "generated_tests.json"
    html_files = sorted(run_dir.glob("*.html")) + sorted(
        (run_dir / "generated_tests").glob("*.html")
    )
    if generated.exists() or nested.exists() or html_files:
        raise GapHarnessError(
            f"generate-guard: generated-test artifacts in {run_dir}"
        )


def gap_cli_args(
    entry: GapEntry,
    web_features_commit: str,
    rep_dir: Path,
    wpt_dir: Path,
    config: Path | None = None,
    provider: str | None = None,
) -> list[str]:
    """Build the black-box coverage-audit command for one repeat.

    The entry's pinned spec URLs and the pinned web-features commit are what
    wpt-gen reads, so every repeat sees the inputs preflight checked.
    """
    cmd = [
        "wpt-gen",
        "generate",
        entry.id,
        "--wpt-dir",
        str(wpt_dir),
        "--suggestions-only",
        "--state-dir",
        str(rep_dir),
        "--no-cache",
        "--yes-tokens",
        "-u",
        ",".join(spec.url for spec in entry.spec_urls),
        "--web-features-ref",
        web_features_commit,
    ]
    if config is not None:
        cmd.extend(["--config", str(config)])
    if provider:
        cmd.extend(["--provider", provider])
    return cmd


def _git_status(wpt_dir: Path) -> str:
    """Return the pinned checkout's porcelain status."""
    result = subprocess.run(
        ["git", "-C", str(wpt_dir), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ},
    )
    return result.stdout


def _record_error(rep_dir: Path, message: str) -> None:
    """Record a loud failure so the mechanical checks cannot miss it."""
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "error.json").write_text(
        json.dumps({"failed": True, "error": message}, indent=2) + "\n",
        encoding="utf-8",
    )


def _is_retryable_failure(completed: subprocess.CompletedProcess[str]) -> bool:
    """Identify transient rate limits without retrying exhausted billing."""
    combined = f"{completed.stdout or ''}\n{completed.stderr or ''}"
    lowered = combined.lower()
    if "402" in combined or "prepayment credits are depleted" in lowered:
        return False
    return any(
        term in combined
        for term in ("429", "RESOURCE_EXHAUSTED", "ResourceExhausted", "503")
    )


def _clear_directory(path: Path) -> None:
    """Remove the contents of a repeat directory without removing the dir."""
    for child in path.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()


def _prepare_repeat_dir(rep_dir: Path) -> None:
    """Require an absent or empty repeat dir, then create it when needed."""
    if rep_dir.exists():
        if not rep_dir.is_dir():
            raise GapHarnessError(f"repeat path is not a directory: {rep_dir}")
        if any(rep_dir.iterdir()):
            raise GapHarnessError(
                f"repeat directory already exists and is not empty: {rep_dir}"
            )
        return
    rep_dir.mkdir(parents=True)


def _load_gap_config(config: Path | None, provider: str | None) -> Config:
    """Load the config for metadata and judge-only scoring, without a key."""
    return load_config(
        config_path=(
            str(config) if config is not None else DEFAULT_CONFIG_PATH
        ),
        provider_override=provider,
        require_api_key=False,
    )


def resolve_run_config_model_provider(
    config: Path | None,
    provider: str | None,
) -> tuple[str, str]:
    """Resolve the provider and coverage-audit model wpt-gen will use.

    Mirrors ``wpt-gen``'s own loading: ``--config`` when given, otherwise the
    default config path, then provider/category/phase precedence through
    ``Config.get_model_for_phase``. The API key is not required here because
    this only records run metadata.
    """
    loaded = _load_gap_config(config, provider)
    model = (
        loaded.get_model_for_phase(WorkflowPhase.COVERAGE_AUDIT)
        or loaded.default_model
    )
    return model, loaded.provider


def resolve_judge_config_model(
    config: Path | None,
    provider: str | None,
) -> tuple[Config, str]:
    """Resolve the config and model used for judge-only behaviors."""
    loaded = _load_gap_config(config, provider)
    model = (
        loaded.get_model_for_phase(WorkflowPhase.CONFORMANCE_EVALUATION)
        or loaded.default_model
    )
    return loaded, model


def judge_repeat(
    *,
    rep_dir: Path,
    catalog: Catalog,
    suggestions: list[SuggestionRecord],
    spec_quotes_by_requirement: dict[str, str],
    config: Config,
    model: str,
    wpt_pin: str,
    catalog_content_sha256: str,
    canary: str,
    cache_path: Path,
) -> JudgeRepeatResult:
    """Judge one repeat's suggestions and write its private verdicts."""
    verdicts, failures = judge_behavior_matches(
        catalog=catalog,
        suggestions=suggestions,
        spec_quotes_by_requirement=spec_quotes_by_requirement,
        config=config,
        model=model,
        wpt_pin=wpt_pin,
        catalog_content_sha256=catalog_content_sha256,
        canary=canary,
        cache_path=cache_path,
    )
    write_judge_verdicts(rep_dir, verdicts)
    return JudgeRepeatResult(
        matched_behavior_ids=matched_judge_behavior_ids(verdicts),
        reviewed=len(verdicts),
        failures=failures,
    )


def run_gap_audit(
    entry: GapEntry,
    rep_dir: Path,
    wpt_dir: Path,
    *,
    pin: str,
    canary: str,
    web_features_commit: str,
    config: Path | None = None,
    provider: str | None = None,
    catalog_path: str,
    catalog_sha256: str,
    repo_commit: str | None,
) -> None:
    """Run one black-box coverage audit in a fresh state directory."""
    try:
        git_before = _git_status(wpt_dir)
        _prepare_repeat_dir(rep_dir)
        assert_no_generation(rep_dir)
        model, resolved_provider = resolve_run_config_model_provider(
            config, provider
        )

        cmd = gap_cli_args(
            entry,
            web_features_commit,
            rep_dir,
            wpt_dir,
            config=config,
            provider=provider,
        )
        completed: subprocess.CompletedProcess[str] | None = None
        for attempt in range(MAX_RETRIES):
            if attempt:
                _clear_directory(rep_dir)
            completed = subprocess.run(  # noqa: S603 - fixed argv, no shell
                cmd,
                check=False,
                capture_output=True,
                text=True,
                timeout=AUDIT_TIMEOUT_SECONDS,
                env={**os.environ},
            )
            if completed.returncode == 0:
                break
            if _is_retryable_failure(completed) and attempt < MAX_RETRIES - 1:
                time.sleep(
                    random.uniform(0, BASE_BACKOFF_SECONDS * (2**attempt))
                )
                continue
            break

        assert completed is not None
        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
        if completed.returncode != 0:
            detail = (stderr or stdout).strip()
            _record_error(
                rep_dir,
                f"wpt-gen exited {completed.returncode}: {detail}",
            )
            return
        assert_no_generation(rep_dir)
        (rep_dir / "meta.json").write_text(
            json.dumps(
                {
                    "entry": entry.id,
                    "feature": entry.id,
                    "canary": canary,
                    "wpt_pin": pin,
                    "provider": resolved_provider,
                    "model": model,
                    "provenance": {
                        "repo_commit": repo_commit,
                        "wpt_pin": pin,
                        "web_features_commit": web_features_commit,
                        "catalog": {
                            "path": catalog_path,
                            "sha256": catalog_sha256,
                        },
                    },
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        if _git_status(wpt_dir) != git_before:
            _record_error(rep_dir, "WPT checkout changed during coverage audit")
    except (
        GapHarnessError,
        subprocess.SubprocessError,
        OSError,
        ValueError,
    ) as exc:
        _record_error(rep_dir, str(exc))


def _read_object(path: Path, label: str) -> dict[str, Any]:
    """Read a structured JSON object, failing loudly on a missing or bad file."""
    if not path.exists():
        raise GapHarnessError(f"missing {label}: {path}")
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise GapHarnessError(f"invalid {label}: {path}") from exc
    if not isinstance(data, dict):
        raise GapHarnessError(f"unsupported {label} shape: {path}")
    return data


def _structured_list(
    data: dict[str, Any], key: str, path: Path
) -> list[dict[str, Any]]:
    """Return a list of objects from one structured artifact field."""
    items = data.get(key)
    if not isinstance(items, list) or not all(
        isinstance(item, dict) for item in items
    ):
        raise GapHarnessError(f"missing {key}[] in {path}")
    return items


def _requirement_rows(
    requirements: list[dict[str, Any]],
) -> list[RequirementAudit]:
    """Build one audit row per requirement, preserving blank ids and statuses.

    Mechanical checks inspect these rows, so a requirement with a blank id or
    missing status must stay observable instead of being dropped here.
    """
    rows: list[RequirementAudit] = []
    for requirement in requirements:
        req_id = str(requirement.get("id") or "")
        status = str(requirement.get("status") or "").upper()
        rows.append(
            RequirementAudit(
                id=req_id,
                category=str(requirement.get("category") or ""),
                text=str(requirement.get("description") or ""),
                status=status,
                tests=[
                    str(test) for test in requirement.get("tests") or [] if test
                ],
            )
        )
    return rows


def _suggestions_by_requirement(
    suggestions: list[dict[str, Any]],
) -> dict[str, list[str]]:
    """Group each structured suggestion's description by requirement ID."""
    grouped: dict[str, list[str]] = {}
    for suggestion in suggestions:
        requirement_id = str(suggestion.get("requirement_id") or "")
        description = str(suggestion.get("description") or "")
        key = requirement_id or UNMAPPED_SUGGESTIONS_KEY
        grouped.setdefault(key, []).append(description)
    return grouped


def load_repeat_inputs(run_dir: Path) -> tuple[GapPayload, set[str]]:
    """Build the scorer inputs from one run's structured artifacts.

    Reads only ``requirements.json`` and ``test_suggestions.json``; the audit
    worksheet, suggestion XML, and resume state are not consulted.
    """
    requirements_path = run_dir / "requirements.json"
    suggestions_path = run_dir / "test_suggestions.json"
    requirements = _structured_list(
        _read_object(requirements_path, "requirements.json"),
        "requirements",
        requirements_path,
    )
    suggestions = _structured_list(
        _read_object(suggestions_path, "test_suggestions.json"),
        "suggestions",
        suggestions_path,
    )

    input_ids = {
        str(requirement["id"])
        for requirement in requirements
        if requirement.get("id")
    }
    quotes = [
        str(requirement["spec_quote"])
        for requirement in requirements
        if requirement.get("spec_quote")
    ]
    quotes_by_id = {
        str(requirement["id"]): str(requirement["spec_quote"])
        for requirement in requirements
        if requirement.get("id") and requirement.get("spec_quote")
    }
    spec_urls_by_id = {
        str(requirement["id"]): str(requirement.get("spec_url") or "")
        for requirement in requirements
        if requirement.get("id")
    }

    payload: GapPayload = {
        "rows": _requirement_rows(requirements),
        "suggestions_by_requirement": _suggestions_by_requirement(suggestions),
        "spec_quotes": quotes,
        "spec_quotes_by_requirement": quotes_by_id,
        "spec_urls_by_requirement": spec_urls_by_id,
    }
    return payload, input_ids


def discover_gap_runs(
    out: Path, entries: list[GapEntry]
) -> tuple[list[GapEntry], int]:
    """Narrow ``--score-only`` entries to the run dirs present on disk."""
    present: list[GapEntry] = []
    found = 0
    for entry in entries:
        entry_dir = out / "runs" / entry.id
        if not entry_dir.is_dir():
            continue
        indices = [
            int(path.name[len("rep-") :])
            for path in entry_dir.glob("rep-*")
            if path.is_dir() and path.name[len("rep-") :].isdigit()
        ]
        if not indices:
            continue
        present.append(entry)
        found = max(found, max(indices) + 1)
    return present, found


def resolve_report_bucket(
    cli_value: str | None, environ: Mapping[str, str] | None = None
) -> str | None:
    """Resolve the private report bucket from the CLI or environment."""
    if cli_value:
        return cli_value
    env = os.environ if environ is None else environ
    for name in REPORT_BUCKET_ENV_VARS:
        value = env.get(name)
        if value:
            return value
    return None


def resolve_report_pr(environ: Mapping[str, str] | None = None) -> str | None:
    """Resolve the PR number recorded in private upload metadata."""
    env = os.environ if environ is None else environ
    for name in REPORT_PR_ENV_VARS:
        value = env.get(name)
        if value:
            return value
    return None


def _build_parser() -> argparse.ArgumentParser:
    """Build the gap-suite CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--wpt-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--feature-set",
        choices=("smoke", "dev"),
        default="dev",
        help="Named feature set from the manifest to run.",
    )
    parser.add_argument(
        "--catalog-dir",
        type=Path,
        required=True,
        help="Directory holding each selected entry's answer-key catalog.",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional wpt-gen.yml passed through to each audit run.",
    )
    parser.add_argument(
        "--provider",
        default=None,
        help=(
            "Provider override passed to wpt-gen; the resolved provider is "
            "recorded in run metadata."
        ),
    )
    parser.add_argument(
        "--min-gap-recall",
        type=float,
        default=None,
        help="Fail when worst-entry or aggregate gap recall is below this.",
    )
    parser.add_argument(
        "--max-mechanical-issues",
        type=int,
        default=0,
        help="Fail when mechanical failures exceed this count.",
    )
    parser.add_argument(
        "--min-judged-recall",
        type=float,
        default=None,
        help="Fail when judged-behavior recall is below this.",
    )
    parser.add_argument(
        "--judge-cache",
        type=Path,
        default=None,
        help="Optional local cache directory for private judge verdicts.",
    )
    parser.add_argument(
        "--report-bucket",
        default=None,
        help=(
            "Private GCS bucket for full run bundles; overrides "
            "GAP_REPORT_BUCKET and REPORT_BUCKET. Local runs stay on disk."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the gap suite and write its score and reports."""
    args = _build_parser().parse_args(argv)
    if args.repeats < 1:
        raise GapHarnessError("--repeats must be at least 1")
    if args.jobs < 1:
        raise GapHarnessError("--jobs must be at least 1")

    report_bucket = resolve_report_bucket(args.report_bucket)
    build_id = os.environ.get("BUILD_ID")
    if report_bucket:
        parse_report_bucket(report_bucket)
        if not build_id:
            raise GapHarnessError("bucket upload requires BUILD_ID")

    manifest = load_gap_manifest(args.manifest)
    pin = manifest.wpt_upstream_commit
    canary = manifest.canary
    web_features_commit = manifest.web_features_commit
    commit = repo_commit()
    if report_bucket and not commit:
        raise GapHarnessError("bucket upload requires a repo commit")
    selected = select_gap_entries(manifest, args.feature_set)
    repeats = args.repeats
    if args.score_only:
        selected, repeats = discover_gap_runs(args.out, selected)
        if not selected or repeats == 0:
            raise GapHarnessError("--score-only found no run directories")
    else:
        run_gap_preflight(manifest, selected, args.wpt_dir)

    mechanical_failures = 0
    catalogs: dict[str, Catalog] = {}
    catalog_problems: dict[str, list[str]] = {}
    catalog_paths: dict[str, str] = {}
    catalog_hashes: dict[str, str | None] = {}
    for entry in selected:
        catalog_file = entry.catalog_path(args.catalog_dir)
        catalog_paths[entry.id] = _catalog_display_path(catalog_file)
        try:
            catalog_hashes[entry.id] = catalog_sha256(catalog_file)
        except OSError:
            catalog_hashes[entry.id] = None
        try:
            catalog = load_catalog(catalog_file)
        except ManifestError as exc:
            catalog_problems[entry.id] = [str(exc)]
            mechanical_failures += 1
            sys.stderr.write(
                f"[warn] {entry.id}: catalog validation failed (1 problem)\n"
            )
            continue
        problems = validate_catalog_against_checkout(catalog, args.wpt_dir, pin)
        catalogs[entry.id] = catalog
        catalog_problems[entry.id] = problems
        if problems:
            mechanical_failures += 1
            sys.stderr.write(
                f"[warn] {entry.id}: catalog validation failed "
                f"({len(problems)} problem(s))\n"
            )

    tasks = [
        (entry, rep, args.out / "runs" / entry.id / f"rep-{rep}")
        for entry in selected
        for rep in range(repeats)
    ]
    if not args.score_only:
        for _, _, rep_dir in tasks:
            _prepare_repeat_dir(rep_dir)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = [
                pool.submit(
                    run_gap_audit,
                    entry,
                    rep_dir,
                    args.wpt_dir,
                    pin=pin,
                    canary=canary,
                    web_features_commit=web_features_commit,
                    config=args.config,
                    provider=args.provider,
                    catalog_path=catalog_paths[entry.id],
                    catalog_sha256=catalog_hashes[entry.id] or "",
                    repo_commit=commit,
                )
                for entry, _, rep_dir in tasks
            ]
            for future in as_completed(futures):
                future.result()

    judge_config, judge_model = resolve_judge_config_model(
        args.config, args.provider
    )
    judge_cache_dir = args.judge_cache or (args.out / "judge-cache")
    repeats_by_entry: dict[str, dict[str, GapPayload]] = {}
    frozen_ids_by_entry: dict[str, set[str]] = {}
    catalog_scores: dict[str, list[CatalogScore]] = {}
    catalog_artifacts: dict[str, list[Path]] = {}
    for entry, rep, rep_dir in tasks:
        try:
            payload, input_ids = load_repeat_inputs(rep_dir)
        except (GapHarnessError, OSError, json.JSONDecodeError) as exc:
            mechanical_failures += 1
            sys.stderr.write(f"[warn] {entry.id} rep-{rep}: {exc}\n")
            continue
        frozen_ids_by_entry[entry.id] = input_ids
        repeats_by_entry.setdefault(entry.id, {})[f"rep-{rep}"] = payload
        mechanical_failures += len(
            check_run_mechanics(rep_dir, payload, input_ids, pin, canary)
        )

        entry_catalog = catalogs.get(entry.id)
        if entry_catalog is None:
            continue
        try:
            suggestions = load_suggestions(rep_dir)
            matches = match_catalog(entry_catalog, suggestions)
            problems = catalog_problems.get(entry.id, [])
            judge_matches: set[str] = set()
            judge_reviewed = 0
            judge_failures = 0
            if any(behavior.judge_only for behavior in entry_catalog.behaviors):
                judge_result = judge_repeat(
                    rep_dir=rep_dir,
                    catalog=entry_catalog,
                    suggestions=suggestions,
                    spec_quotes_by_requirement=payload[
                        "spec_quotes_by_requirement"
                    ],
                    config=judge_config,
                    model=judge_model,
                    wpt_pin=pin,
                    catalog_content_sha256=catalog_hashes.get(entry.id) or "",
                    canary=canary,
                    cache_path=judge_cache_dir / f"{entry.id}.json",
                )
                judge_matches = judge_result.matched_behavior_ids
                judge_reviewed = judge_result.reviewed
                judge_failures = judge_result.failures
                mechanical_failures += judge_failures
            score = score_catalog(
                entry_catalog,
                matches,
                problems,
                judge_matches=judge_matches,
                judge_reviewed=judge_reviewed,
            )
            score.judge_failures = judge_failures
            artifact = write_catalog_matches(
                rep_dir, entry_catalog, matches, problems
            )
            catalog_artifacts.setdefault(entry.id, []).append(artifact)
            catalog_scores.setdefault(entry.id, []).append(score)
        except (GapHarnessError, OSError) as exc:
            mechanical_failures += 1
            sys.stderr.write(f"[warn] {entry.id} rep-{rep}: {exc}\n")

    catalog_results: dict[str, CatalogScore] = {}
    for entry in selected:
        entry_catalog = catalogs.get(entry.id)
        if entry_catalog is None:
            continue
        result = aggregate_catalog_scores(
            entry_catalog, catalog_scores.get(entry.id, [])
        )
        result.validation_problems = list(catalog_problems.get(entry.id, []))
        catalog_results[entry.id] = result

    model, provider = resolve_run_model_provider(
        [rep_dir for _, _, rep_dir in tasks]
    )
    flip_report = summarize_flip_rates(repeats_by_entry, frozen_ids_by_entry)
    summary = GapScoreSummary(
        verdict_flip_rate=flip_report["overall"],
        mechanical_failures=mechanical_failures,
        model=model,
        provider=provider,
    )
    thresholds = GapQualityThresholds(
        min_gap_recall=args.min_gap_recall,
        max_mechanical_issues=args.max_mechanical_issues,
        min_judged_recall=args.min_judged_recall,
    )
    gap_recalls = {
        entry.id: (
            catalog_results[entry.id].gap.matched,
            catalog_results[entry.id].gap.total,
        )
        for entry in selected
        if entry.id in catalog_results
    }
    # Gate on judge-only behaviors; judge_reviewed counts reviewed pairs.
    judged_recalls = {
        entry.id: (
            catalog_results[entry.id].judge_matched,
            len(catalog_results[entry.id].judge_only),
        )
        for entry in selected
        if entry.id in catalog_results
    }
    gate_failures = check_gap_quality_gates(
        mechanical_failures=mechanical_failures,
        gap_recalls=gap_recalls,
        judged_recalls=judged_recalls,
        thresholds=thresholds,
    )
    report_json: dict[str, Any] = {
        "summary": asdict(summary),
        "flip_rates": flip_report,
        "provenance": provenance_section(
            repo_commit=commit,
            wpt_pin=pin,
            web_features_commit=web_features_commit,
            catalog_paths=catalog_paths,
            catalog_hashes=catalog_hashes,
        ),
        "wpt_pin": pin,
        "manifest": str(args.manifest),
        "repeats": repeats,
        "mechanical_checks": list(MECHANICAL_CHECKS),
        "quality_gates": {
            "thresholds": asdict(thresholds),
            "failures": gate_failures,
        },
        "entries": [
            {
                "id": entry.id,
                "flip_rate": flip_report["by_entry"].get(entry.id),
                "catalog": catalog_section(
                    args.out,
                    catalog_results.get(entry.id),
                    catalog_problems.get(entry.id, []),
                    catalog_artifacts.get(entry.id, []),
                ),
            }
            for entry in selected
        ],
    }

    write_score(args.out, summary)
    (args.out / "report.json").write_text(
        json.dumps(report_json, indent=2) + "\n", encoding="utf-8"
    )
    report_md = build_report_markdown(report_json)
    (args.out / "report.md").write_text(report_md, encoding="utf-8")

    recalls = summarize_gap_recalls(gap_recalls)
    status = "fail" if gate_failures else "pass"
    write_gap_summary(
        args.out,
        status=status,
        worst_gap_recall=recalls["worst"],
        aggregate_gap_recall=recalls["aggregate"],
        mechanical_failures=mechanical_failures,
        judge_failures=sum(
            result.judge_failures for result in catalog_results.values()
        ),
        wpt_pin=pin,
        commit=commit,
        build_id=build_id,
        catalog_sha256s=catalog_hashes,
    )

    if report_bucket:
        if build_id is None or commit is None:
            raise GapHarnessError(
                "bucket upload requires BUILD_ID and a repo commit"
            )
        upload_bundle(
            bundle_dir=args.out,
            backend=create_gcs_upload_backend(report_bucket),
            commit=commit,
            build_id=build_id,
            wpt_pin=pin,
            status=status,
            pr=resolve_report_pr(),
        )

    for failure in gate_failures:
        sys.stderr.write(f"[gate] {failure}\n")
    return 1 if gate_failures else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (GapHarnessError, GapManifestError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        raise SystemExit(1) from exc
