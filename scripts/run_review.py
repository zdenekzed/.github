"""Two-tier AI PR reviewer wrapper on top of doitintl/antigravity-code-review.

Runs the four contract audit passes on Gemini 4 Hydrogen
(default: gemini-4-hydrogen, thinking_level=LOW) and delegates the final
DEFECT vs INTENDED ruling to Gemini 4 Neon (default: gemini-4-neon,
thinking_level=HIGH). Tracks per-stage token usage and prices each stage
against its own published Vertex AI rate table.

Lossless cost optimizations (ADR-0003):
- Incremental re-review on synchronize: embeds a hidden reviewed-SHA marker in
  complete reviews and reviews only PR files modified since the last complete
  review (falling back to full PR review on force-push, incomplete prior run,
  compare overflow, or explicit /review).
- Structured evidence handoff: audit passes quote verbatim path:line guards for
  verified-clean items so the high-thinking judge focuses tool calls on
  suspects, unquoted claims, and cross-file checks without re-reading proven
  clean guards.
- Per-session UsageCollector isolation + transient judge retry to prevent
  undercounted passes and wasted re-runs after single 5xx/timeout blips.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import tempfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from antigravity_code_review.collect_usage import UsageCollector
from antigravity_code_review.collector import format_file_line
from antigravity_code_review.config import (
    CONTRACT_PASSES,
    JUDGE_INSTRUCTIONS,
    LOCATION,
    PASS_INSTRUCTIONS,
    REVIEW_TOOLS,
)
from antigravity_code_review.cost import PricedSession, TurnUsage, price_session
from antigravity_code_review.evalharness.runs import RunOutcome, classify
from antigravity_code_review.github import (
    GitHubError,
    _api,
    get_pull_request,
    list_changed_files,
    post_review,
)
from antigravity_code_review.guards import is_fork
from antigravity_code_review.rates import RATES, Rate, ServiceTier
from antigravity_code_review.report import cost_artifact, cost_line, review_body
from antigravity_code_review.review import is_trivial, parse_findings
from antigravity_code_review.tools import make_view_diff, view_file
from google.antigravity import Agent, LocalAgentConfig, types

DEFAULT_PASS_MODEL = "gemini-4-hydrogen"
DEFAULT_JUDGE_MODEL = "gemini-4-neon"
DEFAULT_PASS_THINKING = "LOW"
DEFAULT_JUDGE_THINKING = "HIGH"

VERTEX_PRICING_SOURCE = "https://cloud.google.com/vertex-ai/generative-ai/pricing"
RATES_VERIFIED_ON = "2026-11-24"
_INTRO_ENDS = date(2026, 12, 31)

REVIEWED_SHA_MARKER_RE = re.compile(r"<!--\s*agy-reviewed-sha:\s*([0-9a-f]{7,40})\s*-->")
BOT_LOGINS = frozenset({"github-actions[bot]", "github-actions"})
GITHUB_COMPARE_FILE_LIMIT = 300
TRANSIENT_ERROR_MARKERS = (
    "504",
    "503",
    "502",
    "429",
    "upstream request timeout",
    "timed out",
    "deadline exceeded",
    "connection reset",
    "temporarily unavailable",
)

# Structured evidence handoff addenda: preserve 100% recall while avoiding
# redundant file re-reads on clean, verbatim-quoted guards.
PASS_EVIDENCE_ADDENDUM = """

STRUCTURED EVIDENCE HANDOFF (for the downstream judge):
Organise your report into two sections:
1. `## SUSPECTS` — every potential defect, unhandled path, asymmetry, missing
   guard, or behaviour that looks "probably intended" without an explicit guard
   in code. Include file, line, and exact mechanism.
2. `## VERIFIED CLEAN` — files/items you checked and confirmed are handled. For
   EVERY item here, cite `path:start-end` AND quote the exact 1-3 lines of the
   guard, validation, constraint, or test you read that proves it is safe. If
   you did not read and quote a concrete guard, place the item under
   `## SUSPECTS` instead.
"""

JUDGE_EVIDENCE_ADDENDUM = """

VERIFICATION EFFICIENCY (preserve 100% recall, avoid redundant reads):
- For EVERY item in `## SUSPECTS`, and for ANY claim in `## VERIFIED CLEAN`
  that lacks a verbatim `path:line` code quote or looks incomplete,
  contradictory, or "probably fine": you MUST open the files and verify with
  tools before ruling. Never guess.
- For items in `## VERIFIED CLEAN` that already include a verbatim `path:line`
  code quote directly proving the guard exists and covers the case, do NOT
  re-open the file solely to re-read those same lines. Focus your tool calls on
  suspects, unquoted claims, and cross-file interactions.
"""

EVIDENCE_PASS_INSTRUCTIONS = PASS_INSTRUCTIONS + PASS_EVIDENCE_ADDENDUM
EVIDENCE_JUDGE_INSTRUCTIONS = JUDGE_INSTRUCTIONS + JUDGE_EVIDENCE_ADDENDUM


@dataclass
class StageStats:
    """Aggregated usage across one or more independent Agent conversations."""

    turns: list[TurnUsage]
    tool_calls: int = 0
    compactions: int = 0

    def absorb(self, collector: UsageCollector) -> None:
        self.turns.extend(collector.turns)
        self.tool_calls += collector.tool_calls
        self.compactions += collector.compactions


@dataclass(frozen=True)
class ReviewScope:
    """Resolved file scope for a full or incremental PR review."""

    mode: str  # "full" | "incremental" | "skip"
    files: list[dict[str, Any]]
    total_pr_files: int
    head_sha: str
    base_sha: str | None = None
    skip_reason: str | None = None


def _rate(inp: float, cached: float, out: float, until: date | None) -> Rate:
    return Rate(
        input_per_m=inp,
        cached_input_per_m=cached,
        output_per_m=out,
        effective_until=until,
        source=VERTEX_PRICING_SOURCE,
        verified_on=RATES_VERIFIED_ON,
    )


# Published Vertex AI global endpoint rates extending upstream's table.
ALL_RATES: dict[str, dict[ServiceTier, list[Rate]]] = {
    **RATES,
    "gemini-3.8-flash": {
        ServiceTier.STANDARD: [
            _rate(0.75, 0.075, 3.75, _INTRO_ENDS),
            _rate(1.50, 0.15, 7.50, None),
        ],
        ServiceTier.PRIORITY: [
            _rate(1.35, 0.135, 6.75, _INTRO_ENDS),
            _rate(2.70, 0.27, 13.50, None),
        ],
        ServiceTier.FLEX: [
            _rate(0.375, 0.0375, 1.875, _INTRO_ENDS),
            _rate(0.75, 0.075, 3.75, None),
        ],
    },
    "gemini-4-hydrogen": {
        # Published Vertex AI global endpoint rates (5% implicit cache read: $0.075/1M).
        ServiceTier.STANDARD: [
            _rate(1.50, 0.075, 7.50, None),
        ],
        ServiceTier.FLEX: [
            _rate(0.75, 0.0375, 3.75, None),
        ],
    },
    "gemini-4-neon": {
        # Published Vertex AI global endpoint paid rates (GA Nov 2026).
        ServiceTier.STANDARD: [
            _rate(3.00, 0.30, 15.00, None),
        ],
        ServiceTier.FLEX: [
            _rate(1.50, 0.15, 7.50, None),
        ],
    },
    "gemini-3.1-pro-preview": {
        # Standard <=200k prompt context rates on Vertex AI global endpoint.
        ServiceTier.STANDARD: [
            _rate(2.00, 0.20, 12.00, None),
        ],
        ServiceTier.FLEX: [
            _rate(1.00, 0.10, 6.00, None),
        ],
    },
}


def parse_thinking_level(raw: str | None) -> types.ThinkingLevel | None:
    """Parse an optional ThinkingLevel name (case-insensitive)."""
    if raw is None or not raw.strip() or raw.strip().lower() == "none":
        return None
    key = raw.strip().upper()
    try:
        return types.ThinkingLevel[key]
    except KeyError as exc:
        valid = ", ".join(m.name for m in types.ThinkingLevel)
        raise ValueError(f"Invalid thinking level {raw!r}; expected one of: {valid}") from exc


def parse_bool_env(raw: str | None, *, default: bool = False) -> bool:
    """Parse common boolean environment variable values."""
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def format_reviewed_sha_marker(sha: str) -> str:
    """Return the hidden HTML marker embedded in complete review bodies."""
    return f"<!-- agy-reviewed-sha: {sha} -->"


def extract_reviewed_sha(body: str | None) -> str | None:
    """Extract the reviewed commit SHA marker from a bot review body."""
    if not body:
        return None
    match = REVIEWED_SHA_MARKER_RE.search(body)
    return match.group(1) if match else None


def list_pull_request_reviews(repo: str, number: int) -> list[dict[str, Any]]:
    """Fetch all reviews on a pull request (paginated)."""
    reviews: list[dict[str, Any]] = []
    page = 1
    while True:
        batch = _api(f"repos/{repo}/pulls/{number}/reviews?per_page=100&page={page}")
        if not batch:
            break
        reviews.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    return reviews


def find_last_reviewed_sha(reviews: Sequence[dict[str, Any]]) -> str | None:
    """Return the commit SHA from the newest complete bot review, if any."""
    for rev in reversed(reviews):
        if rev.get("state") == "PENDING":
            continue
        login = (rev.get("user") or {}).get("login") or ""
        if login not in BOT_LOGINS:
            continue
        sha = extract_reviewed_sha(rev.get("body"))
        if sha:
            return sha
    return None


def compare_commits(repo: str, base_sha: str, head_sha: str) -> dict[str, Any]:
    """Compare two commits via the GitHub REST API."""
    return _api(f"repos/{repo}/compare/{base_sha}...{head_sha}")


def resolve_review_scope(
    *,
    repo: str,
    number: int,
    head_sha: str,
    all_files: list[dict[str, Any]],
    incremental: bool = True,
    force_full: bool = False,
    reviews: Sequence[dict[str, Any]] | None = None,
) -> ReviewScope:
    """Decide whether to skip, run an incremental delta review, or review the full PR.

    Safety invariants (0% quality loss):
    - `force_full=True` (e.g. `/review` comment) always runs a full PR review.
    - Missing marker, incomplete prior review (which omits the marker),
      force-push/rebase (`status != 'ahead'`), compare API error, or >=300
      compare files always fall back to a full PR review.
    - Delta files are intersected with the PR's changed-file set so unrelated
      base-branch merges are excluded without losing any PR edits.
    """
    total = len(all_files)
    if force_full or not incremental or not head_sha:
        return ReviewScope(mode="full", files=all_files, total_pr_files=total, head_sha=head_sha)

    try:
        pr_reviews = (
            list(reviews) if reviews is not None else list_pull_request_reviews(repo, number)
        )
    except GitHubError as exc:
        print(f"[scope] failed to list prior reviews ({exc}); falling back to full PR review")
        return ReviewScope(mode="full", files=all_files, total_pr_files=total, head_sha=head_sha)

    last_sha = find_last_reviewed_sha(pr_reviews)
    if not last_sha:
        return ReviewScope(mode="full", files=all_files, total_pr_files=total, head_sha=head_sha)

    if last_sha == head_sha:
        return ReviewScope(
            mode="skip",
            files=[],
            total_pr_files=total,
            head_sha=head_sha,
            base_sha=last_sha,
            skip_reason=f"commit {head_sha[:7]} already completely reviewed (comment /review to re-run)",
        )

    try:
        comp = compare_commits(repo, last_sha, head_sha)
    except GitHubError as exc:
        print(f"[scope] compare {last_sha[:7]}...{head_sha[:7]} failed ({exc}); falling back to full PR review")
        return ReviewScope(mode="full", files=all_files, total_pr_files=total, head_sha=head_sha)

    status = comp.get("status")
    if status == "identical":
        return ReviewScope(
            mode="skip",
            files=[],
            total_pr_files=total,
            head_sha=head_sha,
            base_sha=last_sha,
            skip_reason=f"tree identical to reviewed commit {last_sha[:7]}",
        )

    comp_files = comp.get("files") or []
    if status != "ahead" or len(comp_files) >= GITHUB_COMPARE_FILE_LIMIT:
        print(
            f"[scope] compare status={status!r} files={len(comp_files)}; "
            "falling back to full PR review"
        )
        return ReviewScope(mode="full", files=all_files, total_pr_files=total, head_sha=head_sha)

    pr_by_name = {f["filename"]: f for f in all_files if f.get("filename")}
    delta_files: list[dict[str, Any]] = []
    for cf in comp_files:
        fname = cf.get("filename")
        if fname not in pr_by_name:
            continue
        # Preserve the incremental patch; if GitHub omitted it on compare, fall back to PR patch.
        merged = dict(cf)
        if not merged.get("patch") and pr_by_name[fname].get("patch"):
            merged["patch"] = pr_by_name[fname]["patch"]
        delta_files.append(merged)

    reviewable = [f for f in delta_files if f.get("patch")]
    if not reviewable:
        return ReviewScope(
            mode="skip",
            files=[],
            total_pr_files=total,
            head_sha=head_sha,
            base_sha=last_sha,
            skip_reason=f"no reviewable PR file changes since reviewed commit {last_sha[:7]}",
        )

    return ReviewScope(
        mode="incremental",
        files=delta_files,
        total_pr_files=total,
        head_sha=head_sha,
        base_sha=last_sha,
    )


def is_transient_error(exc: BaseException) -> bool:
    """Return True when an exception looks like a retryable transient API/network blip."""
    msg = f"{type(exc).__name__}: {exc}".lower()
    if "max tokens" in msg or "budget" in msg or "invalid_argument" in msg:
        return False
    return any(marker in msg for marker in TRANSIENT_ERROR_MARKERS)


def build_agent_config(
    *,
    project: str,
    location: str,
    workspace: str,
    model_name: str,
    instructions: str,
    patches: dict[str, str],
    hooks: list[Any],
    thinking_level: types.ThinkingLevel | None = None,
    max_output_tokens: int = 30_000,
) -> LocalAgentConfig:
    """Build a read-only LocalAgentConfig targeting a specific Vertex model and thinking level."""
    options = (
        types.GeminiModelOptions(thinking_level=thinking_level)
        if thinking_level is not None
        else None
    )
    model = types.ModelTarget(
        name=model_name,
        endpoint=types.VertexEndpoint(
            project=project,
            location=location,
            options=options,
        ),
    )

    return LocalAgentConfig(
        vertex=True,
        project=project,
        location=location,
        model=model,
        system_instructions=instructions,
        tools=[view_file, make_view_diff(patches)],
        hooks=hooks,
        capabilities=types.CapabilitiesConfig(
            enabled_tools=list(REVIEW_TOOLS),
            enable_subagents=False,
            agent_behavior=types.AgentBehavior.AUTONOMOUS,
            compaction_threshold=300_000,
        ),
        workspaces=[workspace],
        app_data_dir=tempfile.mkdtemp(prefix="agy-review-", dir=tempfile.gettempdir()),
        budget_config=types.BudgetConfig(
            max_input_tokens=900_000,
            max_output_tokens=max_output_tokens,
            max_tool_calls=80,
        ),
        retry_config=types.RetryConfig(
            model_output_retry=types.ModelOutputRetryConfig(max_retries=2)
        ),
    )


def merge_sessions(*sessions: PricedSession) -> PricedSession:
    """Combine multiple PricedSession totals while preserving unknown-cost propagation."""
    active = [s for s in sessions if s.turns > 0]
    if not active:
        return PricedSession(
            turns=0,
            tokens_prompt=0,
            tokens_cached=0,
            tokens_candidates=0,
            tokens_thoughts=0,
            tokens_total=0,
            cost_usd=0.0,
            rate_applied=None,
            service_tiers={},
        )

    unknown = any(s.cost_usd is None for s in active)
    total_cost = None if unknown else sum(s.cost_usd or 0.0 for s in active)

    labels: list[str] = []
    tiers: Counter[str] = Counter()
    for s in active:
        if s.rate_applied:
            for part in s.rate_applied.split(","):
                cleaned = part.strip()
                if cleaned and cleaned not in labels:
                    labels.append(cleaned)
        tiers.update(s.service_tiers)

    return PricedSession(
        turns=sum(s.turns for s in active),
        tokens_prompt=sum(s.tokens_prompt for s in active),
        tokens_cached=sum(s.tokens_cached for s in active),
        tokens_candidates=sum(s.tokens_candidates for s in active),
        tokens_thoughts=sum(s.tokens_thoughts for s in active),
        tokens_total=sum(s.tokens_total for s in active),
        cost_usd=total_cost,
        rate_applied=", ".join(sorted(labels)) or None,
        service_tiers=dict(tiers),
    )


def format_model_label(
    pass_model: str,
    pass_thinking: types.ThinkingLevel | None,
    judge_model: str,
    judge_thinking: types.ThinkingLevel | None,
) -> str:
    """Format a compact model description for the PR review table."""
    p_lvl = f" ({pass_thinking.name.lower()})" if pass_thinking else ""
    j_lvl = f" ({judge_thinking.name.lower()})" if judge_thinking else ""
    if pass_model == judge_model and pass_thinking == judge_thinking:
        return f"{pass_model}{p_lvl}"
    return f"{pass_model}{p_lvl} + judge: {judge_model}{j_lvl}"


async def _run_turn(cfg: LocalAgentConfig, prompt: str, collector: UsageCollector) -> tuple[str, Any]:
    async with Agent(cfg) as agent:
        collector.bind(agent.conversation)
        try:
            response = await agent.chat(prompt)
            text = (await response.text()).strip()
            return text, response.stop_reason
        finally:
            try:
                collector.record_cumulative(agent.conversation.total_usage)
            except Exception as exc:  # noqa: BLE001 - never mask the primary turn error
                print(f"[usage] failed to record final usage snapshot: {exc}", file=sys.stderr)


async def run_two_tier_passes(
    *,
    project: str,
    location: str,
    workspace: str,
    patches: dict[str, str],
    listing: str,
    subject: str,
    pass_stats: StageStats,
    judge_stats: StageStats,
    pass_model: str = DEFAULT_PASS_MODEL,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    pass_thinking: types.ThinkingLevel | None = types.ThinkingLevel.LOW,
    judge_thinking: types.ThinkingLevel | None = types.ThinkingLevel.HIGH,
    passes: Sequence[tuple[str, str]] = CONTRACT_PASSES,
    judge_retry_delay_s: float = 5.0,
) -> tuple[list[dict[str, Any]], list[RunOutcome]]:
    """Run audit passes on pass_model and the ruling judge on judge_model."""
    reports: list[str] = []
    outcomes: list[RunOutcome] = []

    for name, question in passes:
        print(f"[pass] {name} ({pass_model}, thinking={pass_thinking.name if pass_thinking else 'default'})")
        # Use an isolated UsageCollector per Agent conversation so cumulative
        # token counters never shadow subsequent passes.
        collector = UsageCollector()
        cfg = build_agent_config(
            project=project,
            location=location,
            workspace=workspace,
            model_name=pass_model,
            instructions=EVIDENCE_PASS_INSTRUCTIONS,
            patches=patches,
            hooks=collector.hooks(),
            thinking_level=pass_thinking,
            max_output_tokens=35_000,
        )
        prompt = f"{subject}:\n{listing}\n\nYOUR AUDIT QUESTION:\n{question}\n"
        try:
            text, stop = await _run_turn(cfg, prompt, collector)
        except Exception as exc:  # noqa: BLE001 - a failed pass must not drop the others
            pass_stats.absorb(collector)
            print(f"   FAILED: {type(exc).__name__}: {exc}")
            outcomes.append(classify(None, error=f"{type(exc).__name__}: {exc}", stage=name))
            continue

        pass_stats.absorb(collector)
        outcome = classify(stop, text=text, stage=name)
        outcomes.append(outcome)
        if outcome.incomplete and not text:
            print(f"   INCOMPLETE — {outcome.reason}")
            continue
        print(f"   {len(text)} chars")
        reports.append(f"### {name}\n{text}")

    findings: list[dict[str, Any]] = []
    if reports:
        joined = "AUDIT REPORT:\n\n" + "\n\n".join(reports)[:200_000]
        max_attempts = 2
        for attempt in range(1, max_attempts + 1):
            suffix = f" (retry {attempt}/{max_attempts})" if attempt > 1 else ""
            print(
                f"[judge] deciding defects ({judge_model}, "
                f"thinking={judge_thinking.name if judge_thinking else 'default'}){suffix}"
            )
            collector = UsageCollector()
            cfg = build_agent_config(
                project=project,
                location=location,
                workspace=workspace,
                model_name=judge_model,
                instructions=EVIDENCE_JUDGE_INSTRUCTIONS,
                patches=patches,
                hooks=collector.hooks(),
                thinking_level=judge_thinking,
                max_output_tokens=45_000,
            )
            try:
                text, stop = await _run_turn(cfg, joined, collector)
                judge_stats.absorb(collector)
                findings = parse_findings(text)
                outcomes.append(classify(stop, text=text, findings=len(findings), stage="judge"))
                print(f"   {len(findings)} defect(s)")
                break
            except Exception as exc:  # noqa: BLE001 - losing the judge must not lose the cost record
                judge_stats.absorb(collector)
                if attempt < max_attempts and is_transient_error(exc):
                    print(f"   TRANSIENT ERROR ({type(exc).__name__}: {exc}); retrying in {judge_retry_delay_s:.0f}s")
                    await asyncio.sleep(judge_retry_delay_s)
                    continue
                print(f"   FAILED: {type(exc).__name__}: {exc}")
                outcomes.append(classify(None, error=f"{type(exc).__name__}: {exc}", stage="judge"))
                break

    return findings, outcomes


async def review(
    repo: str,
    number: int,
    project: str,
    *,
    location: str = LOCATION,
    pass_model: str = DEFAULT_PASS_MODEL,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    pass_thinking: types.ThinkingLevel | None = types.ThinkingLevel.LOW,
    judge_thinking: types.ThinkingLevel | None = types.ThinkingLevel.HIGH,
    incremental: bool = True,
    force_full: bool = False,
) -> int:
    """Review one pull request and publish findings plus cost artifact."""
    pr = get_pull_request(repo, number)
    if is_fork(pr):
        print(f"SKIPPED: #{number} comes from a fork; no identity federation is available.")
        return 0

    head_sha = (pr.get("head") or {}).get("sha") or ""
    all_files = list_changed_files(repo, number)
    scope = resolve_review_scope(
        repo=repo,
        number=number,
        head_sha=head_sha,
        all_files=all_files,
        incremental=incremental,
        force_full=force_full,
    )
    if scope.mode == "skip":
        print(f"SKIPPED: {scope.skip_reason}. No review posted.")
        return 0

    files = scope.files
    # Only skip trivial small changes on full PR reviews; small fix commits on
    # incremental re-reviews must still be checked for regressions.
    if scope.mode == "full":
        skip = is_trivial(files)
        if skip:
            print(f"SKIPPED: {skip}. No review posted.")
            return 0

    patches = {f["filename"]: f["patch"] for f in files if f.get("patch")}
    listing = "\n".join(format_file_line(f) for f in files)
    print(
        f"collected {len(files)} file(s) ({scope.mode}, {scope.total_pr_files} total in PR), "
        f"diffs for {len(patches)}"
    )

    if scope.mode == "incremental" and scope.base_sha:
        subject = (
            f"Incremental re-review of pull request #{number}: {len(files)} file(s) changed "
            f"between {scope.base_sha[:7]} and {scope.head_sha[:7]} "
            f"(out of {scope.total_pr_files} files in the PR). "
            "The full repository checkout is available via view_file/search_directory for cross-file checks"
        )
    else:
        subject = f"Pull request #{number} changes {len(files)} files"

    workspace = os.getcwd()
    os.environ.setdefault("AGY_WORKSPACE", workspace)
    pass_stats = StageStats(turns=[])
    judge_stats = StageStats(turns=[])

    findings, outcomes = await run_two_tier_passes(
        project=project,
        location=location,
        workspace=workspace,
        patches=patches,
        listing=listing,
        subject=subject,
        pass_stats=pass_stats,
        judge_stats=judge_stats,
        pass_model=pass_model,
        judge_model=judge_model,
        pass_thinking=pass_thinking,
        judge_thinking=judge_thinking,
    )
    incomplete = [o.stage or "stage" for o in outcomes if o.incomplete]

    today = datetime.now(tz=UTC).date()
    pass_priced = price_session(pass_stats.turns, pass_model, today, overrides=ALL_RATES)
    judge_priced = price_session(judge_stats.turns, judge_model, today, overrides=ALL_RATES)
    combined = merge_sessions(pass_priced, judge_priced)

    total_tool_calls = pass_stats.tool_calls + judge_stats.tool_calls
    total_compactions = pass_stats.compactions + judge_stats.compactions
    model_label = format_model_label(pass_model, pass_thinking, judge_model, judge_thinking)

    print(cost_line(combined, tool_calls=total_tool_calls))

    body = review_body(
        combined,
        tool_calls=total_tool_calls,
        model=model_label,
        findings=len(findings),
        stop_reason=f"{len(incomplete)} incomplete pass(es): {', '.join(incomplete)}"
        if incomplete
        else None,
    )
    if scope.mode == "incremental" and scope.base_sha:
        body += (
            f"\n\n*Scope: incremental re-review (`{scope.base_sha[:7]}..{scope.head_sha[:7]}`, "
            f"{len(files)} of {scope.total_pr_files} PR files). Comment `/review` for a full PR review.*"
        )
    # Only record the reviewed SHA marker when all stages completed cleanly, so
    # an incomplete run never suppresses a full review on the next push.
    if head_sha and not incomplete:
        body += f"\n\n{format_reviewed_sha_marker(head_sha)}"

    posted = post_review(repo, number, findings, body)
    print(f"posted review with {posted} inline comment(s)")

    artifact = cost_artifact(
        combined,
        repo=repo,
        pr=number,
        model=model_label,
        tool_calls=total_tool_calls,
        compactions=total_compactions,
        retries={"api": 0, "model_output": 0},
    )
    artifact["scope"] = {
        "mode": scope.mode,
        "base_sha": scope.base_sha,
        "head_sha": scope.head_sha,
        "files_reviewed": len(files),
        "files_total": scope.total_pr_files,
    }
    artifact["stages"] = {
        "passes": {
            "model": pass_model,
            "thinking_level": pass_thinking.name if pass_thinking else None,
            "turns": pass_priced.turns,
            "tool_calls": pass_stats.tool_calls,
            "cost_usd": pass_priced.cost_usd,
        },
        "judge": {
            "model": judge_model,
            "thinking_level": judge_thinking.name if judge_thinking else None,
            "turns": judge_priced.turns,
            "tool_calls": judge_stats.tool_calls,
            "cost_usd": judge_priced.cost_usd,
        },
    }
    artifact["findings"] = findings
    artifact["incomplete_passes"] = incomplete
    Path("review-cost.json").write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    print("wrote review-cost.json")
    return 0


def main() -> int:
    repo = os.environ.get("GITHUB_REPOSITORY")
    number = os.environ.get("PR_NUMBER")
    project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    missing = [
        n
        for n, v in (
            ("GITHUB_REPOSITORY", repo),
            ("PR_NUMBER", number),
            ("GOOGLE_CLOUD_PROJECT", project),
        )
        if not v
    ]
    if missing:
        raise SystemExit(f"FAIL: missing environment: {', '.join(missing)}")
    assert repo and number and project

    location = os.environ.get("GOOGLE_CLOUD_LOCATION", LOCATION)
    pass_model = os.environ.get("REVIEW_PASS_MODEL", DEFAULT_PASS_MODEL).strip() or DEFAULT_PASS_MODEL
    judge_model = os.environ.get("REVIEW_JUDGE_MODEL", DEFAULT_JUDGE_MODEL).strip() or DEFAULT_JUDGE_MODEL
    pass_thinking = parse_thinking_level(os.environ.get("REVIEW_PASS_THINKING", DEFAULT_PASS_THINKING))
    judge_thinking = parse_thinking_level(os.environ.get("REVIEW_JUDGE_THINKING", DEFAULT_JUDGE_THINKING))
    incremental = parse_bool_env(os.environ.get("REVIEW_INCREMENTAL"), default=True)
    force_full = parse_bool_env(os.environ.get("REVIEW_FORCE_FULL"), default=False)

    return asyncio.run(
        review(
            repo,
            int(number),
            project,
            location=location,
            pass_model=pass_model,
            judge_model=judge_model,
            pass_thinking=pass_thinking,
            judge_thinking=judge_thinking,
            incremental=incremental,
            force_full=force_full,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
