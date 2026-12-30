# pi-neon-deliverable-gate

An entry for **Google - Agent Harness on Physical-Engineering's Last Exam**: the pinned [Pi](https://github.com/badlogic/pi-mono) 1.1.0 coding agent wrapped with a provider-independent OpenAI-compatible transport, explicit metadata for all twelve sponsored `google-cloud/*` models, an autonomous engineering prompt with a live time budget, and a deterministic in-container deliverable gate with bounded corrective continuations.

The submitted configuration uses `google-cloud/gemini-4-neon`.

## What the harness adds over the template

- **One model path for every sponsored model.** `harness.py` always uses Pi's custom `model` provider over `MODEL_BASE_URL` / `MODEL_API_KEY` (`api: openai-completions`). Native Anthropic and Gemini environment routes are ignored. Complete `MODEL_META` entries give correct context window, maximum output, image input, reasoning support, and thinking-level mapping for all twelve models listed in the competition docs, with a conservative fallback and `PLE_*` overrides for local experiments.
- **Compatibility flags that avoid provider-specific failures.** Requests use the `system` role, streaming usage, `max_completion_tokens`, no `store`, and no reasoning effort for models that do not accept it. The API key is referenced as `$MODEL_API_KEY` in the scratch Pi configuration rather than written to disk.
- **Autonomous task execution.** The appended system prompt tells Pi to read the whole instruction, inspect inputs and images, write a complete valid first deliverable early, use configured MCP tools, compute with code, validate outputs, and finish without asking a human. A live time note is recalculated from the session deadline.
- **Deliverable gate.** Before the first Pi turn, a baseline snapshot of task-container file sizes and modification times is recorded. After each turn, an in-container Python script parses requested deliverable paths from the instruction (explicit paths, relative `output/` and `submission/` paths, named outputs, optional-clause handling, archive-root member and choice requirements, directory deliverables, and zip member/size caps) and validates changed files. Checks include JSON with UTF-8 BOM, strict CSV, Office/OpenDocument packages, IFC STEP structure, DXF, PDF, Python syntax, text/XML, nested archives, and zip layout.
- **Bounded correction.** If a turn stops early with a missing, empty, corrupt, or unmodified deliverable, ends in a tool-use cutoff or error, or asks a question, Pi gets up to two same-session continuations with the concrete issues. A failed resume is cleared and retried with a fresh full prompt. Continuations are skipped when fewer than 180 seconds remain. Cancellation and baseline unavailability are handled without blocking.
- **No hard-coded answers.** The gate only inspects file structure and paths derived from each task's own instruction. It never fabricates, edits, or grades engineering content.

## Files

| File | Purpose |
|---|---|
| `submission.yaml` | Entry name, selected sponsored model, install and start commands |
| `serve.py` | WebSocket entrypoint handing each task to `harness.solve` |
| `harness.py` | Provider configuration, prompt, Pi invocation, baseline/gate scripts, session loop |
| `task-tools.ts` | Pi tools routed into the task container through the relay |
| `taskbridge.py` | Competition serve protocol (unchanged template implementation) |
| `package.json`, `package-lock.json` | Pi 1.1.0 and dependencies, pinned |
| `requirements.txt` | Python serve requirements |
| `tests/test_harness.py` | Standard-library unit and integration tests for parser, gate, model metadata, events, cancellation, and solve loop |
| `artifacts/` | Committed dev-set artifacts graded by the portal |

## Local verification

From the competition repository with a local OpenAI-compatible proxy configured through `MODEL_PROXY_URL` and `MODEL_PROXY_KEY`:

```bash
uv run python -m kit check ../candidate --env-file ../local.env --cancel-test
uv run python -m kit artifacts ../candidate
```

Harness unit tests (from this repository):

```bash
python -m unittest discover -s tests -v
```

## Figures and Writeup

The competition Writeup text is in [`WRITEUP.md`](WRITEUP.md). Original figures generated from the competition leaderboard snapshot and the committed artifact manifest are in [`figures/`](figures/):

| File | Content |
|---|---|
| `figures/cover.png` | Writeup cover image (1600 x 900) |
| `figures/card.png` | Writeup card and thumbnail image (1280 x 640) |
| `figures/fig1_architecture.png` | Harness, task container, model endpoint, and gate flow |
| `figures/fig2_score_cost.png` | Leaderboard score versus cost for all 176 entries |
| `figures/fig3_dev_failures.png` | Dev-set reward breakdown across 29 tasks |

## Artifact provenance and disclosures

The committed `artifacts/` directory currently contains the organizers' reference dev-set run carried over from the Pi submission template: Pi 1.1.0 on `google-cloud/claude-opus-5-5` across all 29 dev tasks (mean reward 0.491242, 28 of 29 tasks usable, 27 tasks with deliverable files). The harness files, prompts, provider metadata, and gate differ from that run, so `kit check` reports the expected artifact/harness mismatch warning. The artifacts and manifest were not edited by hand.

Local development used an Alibaba Token Plan OpenAI-compatible endpoint, with `gemini-4-neon` mapped to `deepseek-v4-pro` as a local stand-in. Any local judge calls used the proxy mapping of `claude-opus-5-5-judge` to `deepseek-v4-pro`, an open-weight model. No Google Cloud credentials or gcloud tooling were used.

## License

Apache License 2.0. See `LICENSE`. The harness builds on the competition's Pi submission template (Copyright 2026 Google LLC, Apache-2.0).
