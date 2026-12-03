"""Unit tests for scripts/run_review.py."""

from __future__ import annotations

import asyncio
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from antigravity_code_review.collect_usage import UsageCollector
from antigravity_code_review.cost import TurnUsage, price_session
from antigravity_code_review.github import GitHubError
from antigravity_code_review.rates import ServiceTier
from google.antigravity import types

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_review


def test_parse_thinking_level() -> None:
    assert run_review.parse_thinking_level("HIGH") is types.ThinkingLevel.HIGH
    assert run_review.parse_thinking_level("medium") is types.ThinkingLevel.MEDIUM
    assert run_review.parse_thinking_level("") is None
    assert run_review.parse_thinking_level("none") is None
    with pytest.raises(ValueError, match="Invalid thinking level"):
        run_review.parse_thinking_level("ULTRA")


def test_parse_bool_env() -> None:
    assert run_review.parse_bool_env(None, default=True) is True
    assert run_review.parse_bool_env("", default=False) is False
    assert run_review.parse_bool_env("true") is True
    assert run_review.parse_bool_env("YES") is True
    assert run_review.parse_bool_env("1") is True
    assert run_review.parse_bool_env("false", default=True) is False
    assert run_review.parse_bool_env("0", default=True) is False


def test_pricing_for_38_flash_and_31_pro() -> None:
    turn = TurnUsage(
        prompt_tokens=1_000_000,
        cached_tokens=500_000,
        candidate_tokens=100_000,
        thought_tokens=100_000,
        service_tier=ServiceTier.STANDARD,
    )
    # 3.8 Flash intro rate (2026): 0.5M*0.75 + 0.5M*0.075 + 0.2M*3.75 = 1.1625
    intro = price_session([turn], "gemini-3.8-flash", date(2026, 11, 24), overrides=run_review.ALL_RATES)
    assert intro.cost_usd == pytest.approx(1.1625)
    assert intro.rate_applied == "introductory"

    # 3.8 Flash standard rate (2027): 0.5M*1.50 + 0.5M*0.15 + 0.2M*7.50 = 2.325
    std = price_session([turn], "gemini-3.8-flash", date(2027, 1, 1), overrides=run_review.ALL_RATES)
    assert std.cost_usd == pytest.approx(2.325)
    assert std.rate_applied == "standard"

    # 3.1 Pro preview standard rate: 0.5M*2.00 + 0.5M*0.20 + 0.2M*12.00 = 3.50
    pro = price_session([turn], "gemini-3.1-pro-preview", date(2026, 11, 24), overrides=run_review.ALL_RATES)
    assert pro.cost_usd == pytest.approx(3.50)
    assert pro.rate_applied == "standard"

    # Gemini 4 Hydrogen standard rate: 0.5M*1.50 + 0.5M*0.075 + 0.2M*7.50 = 2.2875
    hydrogen = price_session([turn], "gemini-4-hydrogen", date(2026, 11, 24), overrides=run_review.ALL_RATES)
    assert hydrogen.cost_usd == pytest.approx(2.2875)
    assert hydrogen.rate_applied == "standard"

    # Gemini 4 Neon standard rate: 0.5M*3.00 + 0.5M*0.30 + 0.2M*15.00 = 4.65
    neon = price_session([turn], "gemini-4-neon", date(2026, 11, 24), overrides=run_review.ALL_RATES)
    assert neon.cost_usd == pytest.approx(4.65)
    assert neon.rate_applied == "standard"


def test_merge_sessions_sums_and_propagates_unknown() -> None:
    t1 = TurnUsage(prompt_tokens=100_000, cached_tokens=50_000, candidate_tokens=1_000, thought_tokens=2_000)
    t2 = TurnUsage(prompt_tokens=50_000, cached_tokens=0, candidate_tokens=500, thought_tokens=4_500)

    s1 = price_session([t1], "gemini-3.8-flash", date(2026, 11, 24), overrides=run_review.ALL_RATES)
    s2 = price_session([t2], "gemini-3.1-pro-preview", date(2026, 11, 24), overrides=run_review.ALL_RATES)
    merged = run_review.merge_sessions(s1, s2)

    assert merged.turns == 2
    assert merged.tokens_prompt == 150_000
    assert merged.tokens_cached == 50_000
    assert merged.tokens_thoughts == 6_500
    assert merged.cost_usd == pytest.approx((s1.cost_usd or 0) + (s2.cost_usd or 0))
    assert merged.rate_applied == "introductory, standard"

    unknown = price_session([t2], "unknown-model", date(2026, 11, 24), overrides=run_review.ALL_RATES)
    assert run_review.merge_sessions(s1, unknown).cost_usd is None


def test_build_agent_config_sets_model_and_thinking(tmp_path: Path) -> None:
    cfg = run_review.build_agent_config(
        project="example-proj",
        location="global",
        workspace=str(tmp_path),
        model_name="gemini-3.1-pro-preview",
        instructions="judge",
        patches={"a.py": "+x = 1"},
        hooks=[],
        thinking_level=types.ThinkingLevel.HIGH,
        max_output_tokens=45_000,
    )
    assert isinstance(cfg.model, types.ModelTarget)
    assert cfg.model.name == "gemini-3.1-pro-preview"
    assert isinstance(cfg.model.endpoint, types.VertexEndpoint)
    assert cfg.model.endpoint.options is not None
    assert cfg.model.endpoint.options.thinking_level is types.ThinkingLevel.HIGH
    assert cfg.budget_config is not None
    assert cfg.budget_config.max_output_tokens == 45_000
    assert cfg.retry_config is not None
    assert cfg.retry_config.model_output_retry is not None
    assert cfg.retry_config.model_output_retry.max_retries == 2


def test_format_model_label() -> None:
    assert (
        run_review.format_model_label(
            "gemini-3.8-flash",
            types.ThinkingLevel.MEDIUM,
            "gemini-3.1-pro-preview",
            types.ThinkingLevel.HIGH,
        )
        == "gemini-3.8-flash (medium) + judge: gemini-3.1-pro-preview (high)"
    )
    assert (
        run_review.format_model_label(
            "gemini-3.8-flash",
            types.ThinkingLevel.HIGH,
            "gemini-3.8-flash",
            types.ThinkingLevel.HIGH,
        )
        == "gemini-3.8-flash (high)"
    )


def test_reviewed_sha_marker_extraction_and_bot_filtering() -> None:
    sha1 = "a" * 40
    sha2 = "b" * 40
    reviews = [
        {"state": "COMMENTED", "user": {"login": "github-actions[bot]"}, "body": f"ok\n{run_review.format_reviewed_sha_marker(sha1)}"},
        {"state": "COMMENTED", "user": {"login": "some-human"}, "body": run_review.format_reviewed_sha_marker("c" * 40)},
        {"state": "COMMENTED", "user": {"login": "github-actions[bot]"}, "body": "incomplete review without marker"},
        {"state": "COMMENTED", "user": {"login": "github-actions"}, "body": f"ok\n{run_review.format_reviewed_sha_marker(sha2)}"},
        {"state": "PENDING", "user": {"login": "github-actions[bot]"}, "body": run_review.format_reviewed_sha_marker("d" * 40)},
    ]
    assert run_review.find_last_reviewed_sha(reviews) == sha2
    assert run_review.find_last_reviewed_sha(reviews[:3]) == sha1
    assert run_review.find_last_reviewed_sha([reviews[1], reviews[2], reviews[4]]) is None


def test_resolve_review_scope_incremental_filters_main_merge_files(monkeypatch: pytest.MonkeyPatch) -> None:
    base_sha = "1" * 40
    head_sha = "2" * 40
    pr_files = [
        {"filename": "app/a.py", "patch": "@@ -1 +1 @@\n-old\n+pr_a"},
        {"filename": "app/b.py", "patch": "@@ -1 +1 @@\n-old\n+pr_b"},
    ]
    reviews = [
        {"state": "COMMENTED", "user": {"login": "github-actions[bot]"}, "body": run_review.format_reviewed_sha_marker(base_sha)}
    ]

    def fake_compare(_repo: str, _base: str, _head: str) -> dict[str, Any]:
        return {
            "status": "ahead",
            "files": [
                {"filename": "app/b.py", "patch": "@@ -1 +1 @@\n-pr_b_v1\n+pr_b_v2"},
                {"filename": "unrelated_from_main.py", "patch": "@@ -1 +1 @@\n-x\n+y"},
            ],
        }

    monkeypatch.setattr(run_review, "compare_commits", fake_compare)
    scope = run_review.resolve_review_scope(
        repo="owner/repo",
        number=7,
        head_sha=head_sha,
        all_files=pr_files,
        incremental=True,
        force_full=False,
        reviews=reviews,
    )
    assert scope.mode == "incremental"
    assert scope.base_sha == base_sha
    assert scope.total_pr_files == 2
    assert [f["filename"] for f in scope.files] == ["app/b.py"]
    assert "pr_b_v2" in scope.files[0]["patch"]


def test_resolve_review_scope_skips_same_sha_unless_force_full() -> None:
    sha = "a" * 40
    pr_files = [{"filename": "app/a.py", "patch": "@@ -1 +1 @@\n-x\n+y"}]
    reviews = [
        {"state": "COMMENTED", "user": {"login": "github-actions[bot]"}, "body": run_review.format_reviewed_sha_marker(sha)}
    ]

    skipped = run_review.resolve_review_scope(
        repo="owner/repo",
        number=1,
        head_sha=sha,
        all_files=pr_files,
        incremental=True,
        force_full=False,
        reviews=reviews,
    )
    assert skipped.mode == "skip"
    assert skipped.skip_reason is not None and "already completely reviewed" in skipped.skip_reason

    forced = run_review.resolve_review_scope(
        repo="owner/repo",
        number=1,
        head_sha=sha,
        all_files=pr_files,
        incremental=True,
        force_full=True,
        reviews=reviews,
    )
    assert forced.mode == "full"
    assert len(forced.files) == 1


def test_resolve_review_scope_skips_empty_pr_delta(monkeypatch: pytest.MonkeyPatch) -> None:
    base_sha = "1" * 40
    head_sha = "2" * 40
    pr_files = [{"filename": "app/a.py", "patch": "@@ -1 +1 @@\n-x\n+y"}]
    reviews = [
        {"state": "COMMENTED", "user": {"login": "github-actions[bot]"}, "body": run_review.format_reviewed_sha_marker(base_sha)}
    ]
    monkeypatch.setattr(
        run_review,
        "compare_commits",
        lambda *_a: {"status": "ahead", "files": [{"filename": "main_only.py", "patch": "+z"}]},
    )

    scope = run_review.resolve_review_scope(
        repo="owner/repo",
        number=2,
        head_sha=head_sha,
        all_files=pr_files,
        incremental=True,
        force_full=False,
        reviews=reviews,
    )
    assert scope.mode == "skip"
    assert scope.skip_reason is not None and "no reviewable PR file changes" in scope.skip_reason


def test_resolve_review_scope_falls_back_on_force_push_or_compare_error(monkeypatch: pytest.MonkeyPatch) -> None:
    base_sha = "1" * 40
    head_sha = "2" * 40
    pr_files = [{"filename": "app/a.py", "patch": "+y"}]
    reviews = [
        {"state": "COMMENTED", "user": {"login": "github-actions[bot]"}, "body": run_review.format_reviewed_sha_marker(base_sha)}
    ]

    monkeypatch.setattr(run_review, "compare_commits", lambda *_a: {"status": "diverged", "files": []})
    diverged = run_review.resolve_review_scope(
        repo="owner/repo", number=3, head_sha=head_sha, all_files=pr_files, reviews=reviews
    )
    assert diverged.mode == "full"

    def boom(*_a: Any) -> dict[str, Any]:
        raise GitHubError("404 not found")

    monkeypatch.setattr(run_review, "compare_commits", boom)
    errored = run_review.resolve_review_scope(
        repo="owner/repo", number=3, head_sha=head_sha, all_files=pr_files, reviews=reviews
    )
    assert errored.mode == "full"


def test_is_transient_error() -> None:
    assert run_review.is_transient_error(RuntimeError("status code 504: upstream request timeout")) is True
    assert run_review.is_transient_error(RuntimeError("HTTP 429 Too Many Requests")) is True
    assert run_review.is_transient_error(RuntimeError("max tokens limit reached")) is False
    assert run_review.is_transient_error(RuntimeError("INVALID_ARGUMENT: bad field")) is False


def test_stage_stats_isolates_multiple_sessions() -> None:
    # Regression test: two separate Agent sessions where pass 2 consumes fewer
    # tokens than pass 1 must both be counted in full (no cross-session shadowing).
    stats = run_review.StageStats(turns=[])

    c1 = UsageCollector()
    c1.record_cumulative(
        SimpleNamespace(
            prompt_token_count=300_000,
            cached_content_token_count=200_000,
            candidates_token_count=1_000,
            thoughts_token_count=2_000,
            service_tier=ServiceTier.STANDARD,
        )
    )
    c1.tool_calls = 20
    stats.absorb(c1)

    c2 = UsageCollector()
    c2.record_cumulative(
        SimpleNamespace(
            prompt_token_count=100_000,
            cached_content_token_count=50_000,
            candidates_token_count=500,
            thoughts_token_count=500,
            service_tier=ServiceTier.STANDARD,
        )
    )
    c2.tool_calls = 10
    stats.absorb(c2)

    assert len(stats.turns) == 2
    assert sum(t.prompt_tokens for t in stats.turns) == 400_000
    assert stats.tool_calls == 30


def test_judge_retries_once_on_transient_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = {"judge": 0}

    async def fake_run_turn(cfg: Any, prompt: str, collector: UsageCollector) -> tuple[str, Any]:
        if cfg.model.name == run_review.DEFAULT_JUDGE_MODEL:
            calls["judge"] += 1
            if calls["judge"] == 1:
                raise RuntimeError("status code 504: upstream request timeout")
            return '{"file": "a.py", "line": 1, "claim": "bug"}', None
        return "## SUSPECTS\n- a.py:1 broken", None

    monkeypatch.setattr(run_review, "_run_turn", fake_run_turn)
    pass_stats = run_review.StageStats(turns=[])
    judge_stats = run_review.StageStats(turns=[])

    findings, outcomes = asyncio.run(
        run_review.run_two_tier_passes(
            project="example-proj",
            location="global",
            workspace=str(tmp_path),
            patches={"a.py": "+x = 1"},
            listing="a.py (+1/-0)",
            subject="PR #1",
            pass_stats=pass_stats,
            judge_stats=judge_stats,
            passes=[("defects", "check defects")],
            judge_retry_delay_s=0.0,
        )
    )

    assert calls["judge"] == 2
    assert len(findings) == 1
    assert findings[0]["file"] == "a.py"
    assert not [o for o in outcomes if o.incomplete]
