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
        max_tool_calls=45,
    )
    assert isinstance(cfg.model, types.ModelTarget)
    assert cfg.model.name == "gemini-3.1-pro-preview"
    assert isinstance(cfg.model.endpoint, types.VertexEndpoint)
    assert cfg.model.endpoint.options is not None
    assert cfg.model.endpoint.options.thinking_level is types.ThinkingLevel.HIGH
    assert cfg.budget_config is not None
    assert cfg.budget_config.max_output_tokens == 45_000
    assert cfg.budget_config.max_tool_calls == 45
    assert cfg.retry_config is not None
    assert cfg.retry_config.model_output_retry is not None
    assert cfg.retry_config.model_output_retry.max_retries == 2


def test_build_agent_config_default_max_tool_calls(tmp_path: Path) -> None:
    cfg = run_review.build_agent_config(
        project="example-proj",
        location="global",
        workspace=str(tmp_path),
        model_name="gemini-4-hydrogen",
        instructions="pass",
        patches={},
        hooks=[],
    )
    assert cfg.budget_config is not None
    assert cfg.budget_config.max_tool_calls == 80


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


def test_is_content_only_and_extra_globs() -> None:
    md_files = [{"filename": "docs/guide.md"}, {"filename": "notes/2026-12-06.txt"}]
    assert run_review.is_content_only(md_files) is True
    assert run_review.is_content_only([]) is False

    with_state = [*md_files, {"filename": ".state/sync-state.json"}]
    assert run_review.is_content_only(with_state) is False
    assert run_review.is_content_only(with_state, extra_globs=(".state/sync-state.json",)) is True

    with_code = [*md_files, {"filename": "src/app.py"}]
    assert run_review.is_content_only(with_code, extra_globs=(".state/sync-state.json",)) is False

    assert run_review.parse_csv_patterns(".state/sync-state.json, docs/*.json ") == (
        ".state/sync-state.json",
        "docs/*.json",
    )


def test_fatal_auth_billing_error_aborts_immediately_and_exits_nonzero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert run_review.is_fatal_auth_or_billing_error(
        RuntimeError("request failed (code 403): There are issues with your billing account")
    ) is True
    assert run_review.is_transient_error(
        RuntimeError("request failed (code 403): There are issues with your billing account")
    ) is False

    calls = {"passes": 0, "posted": 0}

    async def fake_run_turn(cfg: Any, prompt: str, collector: UsageCollector) -> tuple[str, Any]:
        calls["passes"] += 1
        raise RuntimeError(
            "request failed (code 403): There are issues with your billing account, "
            "please resolve / pay your outstanding balance"
        )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_review, "_run_turn", fake_run_turn)
    monkeypatch.setattr(
        run_review,
        "get_pull_request",
        lambda _r, _n: {"head": {"sha": "a" * 40, "repo": {"full_name": "o/r"}}, "base": {"repo": {"full_name": "o/r"}}},
    )
    monkeypatch.setattr(
        run_review,
        "list_changed_files",
        lambda _r, _n: [{"filename": "src/a.py", "patch": "@@ -1 +1 @@\n-x\n+y\n+z\n+w\n+q", "additions": 5, "deletions": 1}],
    )
    monkeypatch.setattr(run_review, "list_pull_request_reviews", lambda _r, _n: [])

    def fake_post(_r: str, _n: int, _f: list[dict[str, Any]], body: str) -> int:
        calls["posted"] += 1
        assert "fatal auth/billing error" in body
        assert "agy-reviewed-sha" not in body
        return 0

    monkeypatch.setattr(run_review, "post_review", fake_post)

    rc = asyncio.run(run_review.review("o/r", 9, "example-proj"))
    assert rc == 1
    assert calls["passes"] == 1  # fail-fast after first 403, no wasted remaining passes
    assert calls["posted"] == 1
    art = (tmp_path / "review-cost.json").read_text(encoding="utf-8")
    assert '"fatal_error"' in art


def test_review_uses_content_judge_for_markdown_only_pr(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen_models: list[tuple[str, Any]] = []

    async def fake_run_turn(cfg: Any, prompt: str, collector: UsageCollector) -> tuple[str, Any]:
        seen_models.append((cfg.model.name, cfg.model.endpoint.options.thinking_level))
        if cfg.model.name == run_review.DEFAULT_CONTENT_JUDGE_MODEL and cfg.model.endpoint.options.thinking_level is types.ThinkingLevel.MEDIUM:
            return "", None
        return "## VERIFIED CLEAN\n- docs/a.md:1-3 ok", None

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_review, "_run_turn", fake_run_turn)
    monkeypatch.setattr(
        run_review,
        "get_pull_request",
        lambda _r, _n: {"head": {"sha": "b" * 40, "repo": {"full_name": "o/r"}}, "base": {"repo": {"full_name": "o/r"}}},
    )
    monkeypatch.setattr(
        run_review,
        "list_changed_files",
        lambda _r, _n: [
            {"filename": "docs/a.md", "patch": "@@ -1 +1 @@\n-x\n+y\n+z\n+w\n+q", "additions": 5, "deletions": 1},
            {"filename": ".state/sync-state.json", "patch": "@@ -1 +1 @@\n-1\n+2", "additions": 1, "deletions": 1},
        ],
    )
    monkeypatch.setattr(run_review, "list_pull_request_reviews", lambda _r, _n: [])
    monkeypatch.setattr(run_review, "post_review", lambda *_a: 0)

    rc = asyncio.run(
        run_review.review(
            "o/r",
            10,
            "example-proj",
            content_only_extra_globs=(".state/sync-state.json",),
        )
    )
    assert rc == 0
    assert seen_models[-1] == ("gemini-4-hydrogen", types.ThinkingLevel.MEDIUM)
    art = (tmp_path / "review-cost.json").read_text(encoding="utf-8")
    assert '"tier": "content_only"' in art
    assert '"judge_reason": "content_only"' in art


def test_passes_report_zero_suspects_strict_guardrails() -> None:
    clean = "### p1\n## SUSPECTS\nNone.\n\n## VERIFIED CLEAN\n- src/a.py:10-14 checked guard\n"
    assert run_review.passes_report_zero_suspects([clean, clean], expected_passes=2) is True
    # Missing pass or incomplete pass -> False (force flagship judge)
    assert run_review.passes_report_zero_suspects([clean], expected_passes=2) is False
    assert (
        run_review.passes_report_zero_suspects(
            [clean, clean], expected_passes=2, incomplete_passes=["p2"]
        )
        is False
    )
    # Any suspect present -> False
    with_suspect = "### p2\n## SUSPECTS\n- src/a.py:12 possible race\n\n## VERIFIED CLEAN\n- src/b.py:1-5 ok\n"
    assert run_review.passes_report_zero_suspects([clean, with_suspect], expected_passes=2) is False
    # Missing line citation in VERIFIED CLEAN -> False
    uncited = "### p2\n## SUSPECTS\nNone.\n\n## VERIFIED CLEAN\nEverything looks fine.\n"
    assert run_review.passes_report_zero_suspects([clean, uncited], expected_passes=2) is False


def test_zero_suspects_fastpath_and_pr_intent_handoff(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen_prompts: list[str] = []
    seen_models: list[tuple[str, Any]] = []

    async def fake_run_turn(cfg: Any, prompt: str, collector: UsageCollector) -> tuple[str, Any]:
        seen_prompts.append(prompt)
        seen_models.append((cfg.model.name, cfg.model.endpoint.options.thinking_level))
        if prompt.startswith("PR title:") and "AUDIT REPORT:" in prompt:
            return "", None
        return "## SUSPECTS\nNone.\n\n## VERIFIED CLEAN\n- src/app.py:1-5 guard verified", None

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_review, "_run_turn", fake_run_turn)
    monkeypatch.setattr(
        run_review,
        "get_pull_request",
        lambda _r, _n: {
            "title": "feat: add parser",
            "body": "Handles UTF-8 input safely.",
            "head": {"sha": "c" * 40, "repo": {"full_name": "o/r"}},
            "base": {"repo": {"full_name": "o/r"}},
        },
    )
    monkeypatch.setattr(
        run_review,
        "list_changed_files",
        lambda _r, _n: [
            {"filename": "src/app.py", "patch": "@@ -1 +1 @@\n-x\n+y\n+z\n+w\n+q", "additions": 5, "deletions": 1}
        ],
    )
    monkeypatch.setattr(run_review, "list_pull_request_reviews", lambda _r, _n: [])
    monkeypatch.setattr(run_review, "post_review", lambda *_a: 0)

    rc = asyncio.run(run_review.review("o/r", 11, "example-proj"))
    assert rc == 0
    assert seen_models[-1] == ("gemini-4-hydrogen", types.ThinkingLevel.MEDIUM)
    assert all("PR title: feat: add parser" in p for p in seen_prompts)
    art = (tmp_path / "review-cost.json").read_text(encoding="utf-8")
    assert '"tier": "code"' in art
    assert '"judge_reason": "zero_suspects"' in art


def test_adaptive_judge_thinking_steps_down_on_small_code_diff(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen_models: list[tuple[str, Any]] = []
    posted_reviews: list[dict[str, Any]] = []

    async def fake_run_turn(cfg: Any, prompt: str, collector: UsageCollector) -> tuple[str, Any]:
        seen_models.append((cfg.model.name, cfg.model.endpoint.options.thinking_level))
        if prompt.startswith("PR title:") and "AUDIT REPORT:" in prompt:
            return "## FINDINGS\n- src/app.py:5: Minor style issue", None
        # Return a suspect so zero_suspects does not trigger
        return "## SUSPECTS\n- src/app.py:5 suspicious variable\n\n## VERIFIED CLEAN\n- src/app.py:1-4 ok", None

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_review, "_run_turn", fake_run_turn)
    monkeypatch.setattr(
        run_review,
        "get_pull_request",
        lambda _r, _n: {
            "title": "fix(core): tiny fix",
            "body": "Fixes null pointer.",
            "head": {"sha": "d" * 40, "repo": {"full_name": "o/r"}},
            "base": {"repo": {"full_name": "o/r"}},
        },
    )
    # 20 lines of changes < 150
    patch = "\n".join(f"+line {i}" for i in range(20))
    monkeypatch.setattr(
        run_review,
        "list_changed_files",
        lambda _r, _n: [
            {"filename": "src/app.py", "patch": patch, "additions": 20, "deletions": 0, "changes": 20}
        ],
    )
    monkeypatch.setattr(run_review, "list_pull_request_reviews", lambda _r, _n: [])
    monkeypatch.setattr(
        run_review,
        "post_review",
        lambda _r, _n, _findings, body: posted_reviews.append({"body": body, "findings": _findings}) or 0,
    )

    rc = asyncio.run(run_review.review("o/r", 12, "example-proj"))
    assert rc == 0
    # Flagship judge model gemini-4-neon stepped down to MEDIUM thinking
    assert seen_models[-1] == ("gemini-4-neon", types.ThinkingLevel.MEDIUM)
    art = (tmp_path / "review-cost.json").read_text(encoding="utf-8")
    assert '"tier": "code"' in art
    assert '"judge_reason": "code"' in art
    assert '"adaptive_thinking": true' in art
    assert "adaptive code judge thinking: MEDIUM" in posted_reviews[0]["body"]


def test_adaptive_judge_thinking_retains_high_on_large_diff_or_when_disabled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen_models: list[tuple[str, Any]] = []

    async def fake_run_turn(cfg: Any, prompt: str, collector: UsageCollector) -> tuple[str, Any]:
        seen_models.append((cfg.model.name, cfg.model.endpoint.options.thinking_level))
        if prompt.startswith("PR title:") and "AUDIT REPORT:" in prompt:
            return "", None
        return "## SUSPECTS\n- src/app.py:10 bug\n\n## VERIFIED CLEAN\n- src/app.py:1-9 ok", None

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_review, "_run_turn", fake_run_turn)
    monkeypatch.setattr(
        run_review,
        "get_pull_request",
        lambda _r, _n: {
            "title": "feat: big refactor",
            "body": "Big change.",
            "head": {"sha": "e" * 40, "repo": {"full_name": "o/r"}},
            "base": {"repo": {"full_name": "o/r"}},
        },
    )
    # 200 lines >= 150
    patch = "\n".join(f"+line {i}" for i in range(200))
    monkeypatch.setattr(
        run_review,
        "list_changed_files",
        lambda _r, _n: [
            {"filename": "src/app.py", "patch": patch, "additions": 200, "deletions": 0, "changes": 200}
        ],
    )
    monkeypatch.setattr(run_review, "list_pull_request_reviews", lambda _r, _n: [])
    monkeypatch.setattr(run_review, "post_review", lambda *_a: 0)

    # 1. Large diff retains HIGH thinking
    rc = asyncio.run(run_review.review("o/r", 13, "example-proj"))
    assert rc == 0
    assert seen_models[-1] == ("gemini-4-neon", types.ThinkingLevel.HIGH)
    art = (tmp_path / "review-cost.json").read_text(encoding="utf-8")
    assert '"adaptive_thinking": false' in art

    # 2. Small diff with adaptive_judge_thinking=False also retains HIGH thinking
    seen_models.clear()
    small_patch = "\n".join(f"+line {i}" for i in range(20))
    monkeypatch.setattr(
        run_review,
        "list_changed_files",
        lambda _r, _n: [
            {"filename": "src/app.py", "patch": small_patch, "additions": 20, "deletions": 0, "changes": 20}
        ],
    )
    rc_disabled = asyncio.run(
        run_review.review("o/r", 14, "example-proj", adaptive_judge_thinking=False)
    )
    assert rc_disabled == 0
    assert seen_models[-1] == ("gemini-4-neon", types.ThinkingLevel.HIGH)
    art_disabled = (tmp_path / "review-cost.json").read_text(encoding="utf-8")
    assert '"adaptive_thinking": false' in art_disabled


def test_content_only_caps_pass_tool_calls_and_narrows_instructions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen_pass_configs: list[tuple[int, str]] = []

    async def fake_run_turn(cfg: Any, prompt: str, collector: UsageCollector) -> tuple[str, Any]:
        if not (prompt.startswith("PR title:") and "AUDIT REPORT:" in prompt):
            assert cfg.budget_config is not None
            seen_pass_configs.append((cfg.budget_config.max_tool_calls, cfg.system_instructions))
        return "## SUSPECTS\nNone.\n\n## VERIFIED CLEAN\n- docs/a.md:1-2 ok", None

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_review, "_run_turn", fake_run_turn)
    monkeypatch.setattr(
        run_review,
        "get_pull_request",
        lambda _r, _n: {
            "title": "docs: update guide",
            "body": "Docs only.",
            "head": {"sha": "f" * 40, "repo": {"full_name": "o/r"}},
            "base": {"repo": {"full_name": "o/r"}},
        },
    )
    monkeypatch.setattr(
        run_review,
        "list_changed_files",
        lambda _r, _n: [
            {"filename": "docs/a.md", "patch": "+# Title", "additions": 1, "deletions": 0, "changes": 1}
        ],
    )
    monkeypatch.setattr(run_review, "list_pull_request_reviews", lambda _r, _n: [])
    monkeypatch.setattr(run_review, "post_review", lambda *_a: 0)

    rc = asyncio.run(run_review.review("o/r", 15, "example-proj"))
    assert rc == 0
    assert len(seen_pass_configs) == len(run_review.CONTRACT_PASSES)
    for max_tc, instr in seen_pass_configs:
        assert max_tc == run_review.DEFAULT_CONTENT_PASS_MAX_TOOL_CALLS
        assert "CONTENT-ONLY SCOPE" in instr
