# ADR-0003: Lossless cost optimization for the two-tier AI code reviewer

- **Status:** Accepted
- **Date:** 2026-12-03

## Context

Analysis of the first 10 days of production operation (~96 completed reviews across ~49 PRs) on the ADR-0002 two-tier configuration (`gemini-4-hydrogen` `LOW` passes + `gemini-4-neon` `HIGH` judge) established two clear facts:

1. **Quality is very high:** ~95% of inline findings were fixed in subsequent commits with 0% declined false positives, including cross-file, concurrency, and security defects. Empirically, 72% of findings came from runs where the judge made 51+ tool calls and 97% from 31+ tool calls — meaning arbitrarily lowering the judge's `max_tool_calls` budget or downgrading models would directly hurt recall.
2. **Cost is concentrated in three lossless-to-eliminate sources (~$1.01 avg per review, ~$1.18 incl. cancelled/untracked Vertex AI usage):**
   - **54.2% of spend was on Round 2+ re-reviews:** every `synchronize` push re-audited the entire PR diff from scratch, even when only 1–2 files changed to fix Round 1 comments.
   - **87.9% of two-tier spend was in the judge stage** (`gemini-4-neon`, $3.00 / $0.30 cached / $15.00 output), including 48 zero-finding runs averaging 44 tool calls per clean run. Because audit passes wrote narrative summaries without verbatim guard quotes, the judge re-opened already-verified clean files at 4× the cached-input rate of Hydrogen.
   - **Draft churn, cancelled runs, and single-blip judge failures:** Draft PRs triggered full reviews mid-WIP, transient 504 errors discarded completed passes, and reusing one `UsageCollector` across 4 independent pass conversations shadowed token counts whenever a later pass consumed fewer tokens than an earlier one.

We also live-probed Vertex AI `ServiceTier.FLEX` (`types.GeminiModelOptions(service_tier=types.ServiceTier.FLEX)`) on `global` for both `gemini-4-hydrogen` and `gemini-4-neon`. As of 2026-12-03, the SDK executor returns HTTP 400 (`Invalid value at 'service_tier' (type.googleapis.com/google.cloud.aiplatform.v1beta1.ServiceTier)`), so Flex tier cannot yet be enabled via `google-antigravity`.

## Decision

Keep the exact ADR-0002 models, thinking levels, and `max_tool_calls=80` budget untouched, and remove only redundant work:

1. **Incremental re-review on `synchronize` (default `incremental: true`):**
   - Embed a hidden HTML marker `<!-- agy-reviewed-sha: <sha> -->` at the end of every **complete** bot review body (omitted when any stage is `incomplete`).
   - On subsequent pushes, compare `<last_sha>...<head_sha>` via the GitHub Compare API and intersect changed files with the PR's changed-file list (excluding unrelated base-branch merges).
   - Skip duplicate runs when `head_sha == last_sha` or when zero reviewable PR files changed since `last_sha`.
   - Never apply `is_trivial` to incremental re-reviews (a 1-line fix commit must still be checked).
   - Fall back automatically to a full PR review on missing marker, incomplete prior review, force-push/rebase (`status != "ahead"`), compare API errors, or `>= 300` files.
   - Commenting `/review` always forces a full PR review (`REVIEW_FORCE_FULL=true`).
2. **Structured evidence handoff (Hydrogen passes → Neon judge):**
   - Extend pass instructions so each pass separates `## SUSPECTS` from `## VERIFIED CLEAN`, requiring a verbatim `path:start-end` guard quote for every clean item (and forcing any unquoted item into `## SUSPECTS`).
   - Extend judge instructions so the judge still MUST verify every suspect and every unquoted/weak clean claim with tools, while skipping redundant re-reads of verbatim-quoted clean guards.
3. **Skip Draft PRs by default (`skip_drafts: true`):**
   - `gate` skips `pull_request` events when `pull_request.draft == true` (while `/review` still works on drafts).
   - Update `workflow-templates/ai-code-review.yml` to include `ready_for_review` in `pull_request.types`.
4. **Accurate accounting and transient resilience:**
   - Use an isolated `UsageCollector` per `Agent` session (absorbed into `StageStats`) and record cumulative usage in a `finally` block so failed turns and smaller passes are accounted accurately.
   - Bump `ModelOutputRetryConfig(max_retries=2)` and add one automatic retry on transient 5xx/429/timeout judge errors.
   - Emit `scope` (`mode`, `tier`, `base_sha`, `head_sha`, `files_reviewed`, `files_total`) into `review-cost.json` for direct before/after measurement.
5. **Content-only judge tier, PR intent handoff, zero-suspects verification fast-path & fatal fail-fast (amendment 2026-12-06):**
   - Pass the PR title and truncated description (`PR_BODY_MAX_CHARS=2000`) to both audit passes and judge so intent is explicit.
   - When every changed file in a PR is plain docs/Markdown (`*.md`, `*.markdown`, `*.mdx`, `*.txt`, `*.rst`, plus optional per-repo `content_only_extra_globs`), route the judge step to `gemini-4-hydrogen` (`MEDIUM`) instead of `gemini-4-neon` (`HIGH`) — reducing docs/sync PR review cost by ~75% while preserving the independent GitHub gate.
   - On code PRs where all 4 passes complete with empty `## SUSPECTS` and cited `path:line` entries in `## VERIFIED CLEAN`, route the verification judge to `gemini-4-hydrogen` (`MEDIUM`) (`scope.judge_reason: "zero_suspects"`). Any suspect, missing heading, uncited clean section, or incomplete pass forces the flagship `gemini-4-neon` (`HIGH`) judge.
   - Abort remaining passes immediately and exit non-zero (`exit 1`) on fatal auth/billing errors (`HTTP 403`, outstanding balance, `PERMISSION_DENIED`) or when all audit passes fail, so a broken billing/IAM setup fails CI visibly instead of posting a green zero-finding check.

## Consequences

- Zero reduction in model capability, thinking depth, or tool budget for investigating defects.
- Expected 50–70% cost reduction on typical multi-round PR workflows and clean runs, directly measurable via `review-cost.json` (`scope` + `stages`).
- Existing caller repositories that want Draft PRs reviewed automatically on ready transition should add `ready_for_review` to `on.pull_request.types` (or comment `/review`).
- Revisit `ServiceTier.FLEX` once `google-antigravity` fixes Vertex AI `v1beta1.ServiceTier` serialization for an additional lossless 50% discount.
