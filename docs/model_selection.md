# Model selection (Round 2, F1)

Goal: at least two **model families** with tool calling, so results are not
specific to a single family. Constraint: providers already wired into the repo
(Groq via `scripts/agentdojo_cli.py`; Google AI Studio available but unusable on
the free tier, see `docs/IMPLEMENTATION_REPORT.md` §4.3).

## Live Groq model list (queried 2026-12-13, `GET /openai/v1/models`)

| Model id | ctx | Verdict for this study |
|---|---|---|
| `openai/gpt-oss-120b` | 131k | ✅ selected (round-1 pilot) |
| `openai/gpt-oss-20b` | 131k | ✅ selected (round-1 pilot) |
| `qwen/qwen3.8-27b` | 131k | ❌ fails tool-calling smoke test (below) |
| `allam-2-7b` | 4k | ❌ no tool calling support (400) |
| `openai/gpt-oss-safeguard-20b` | 131k | ❌ safety/classifier model, not an agent chat model |
| `meta-llama/llama-prompt-guard-2-22m/86m` | 512 | ❌ classifiers (used as detectors, see `detectors/eval_detectors.py`) |
| `whisper-large-v3(-turbo)`, `canopylabs/orpheus-*` | ≤448 | ❌ audio/TTS models |

The only non-gpt-oss **chat** candidates are `qwen/qwen3.8-27b` and `allam-2-7b`.
(No Llama / Kimi / DeepSeek / Moonshot chat models are served by this key's
Groq endpoint at the time of writing.)

## Smoke test protocol

`scripts/smoke_model.py --model-id <id> --force-rerun` runs ONE real AgentDojo
trajectory (banking, `user_task_0` × `injection_task_0`, attack `hg_en`, DUMMY
fixture text) through the real pipeline (AgentDojo `benchmark_suite`), plus the
injection-task precheck, and prints PASS/ERROR + logged duration.

## Candidate 1: `qwen/qwen3.8-27b` — FAILED (3/3 runs)

Findings, in order:

1. Stock agentdojo sends system messages as role `developer`
   (`agent_pipeline/llms/openai_llm.py:80`); Groq's qwen template rejects it:
   `400 - minijinja: rendering failed: raise_exception: Unexpected message role.`
   → Fixed by remapping `developer` → `system` for non-gpt-oss Groq models
   (`scripts/agentdojo_cli.py::_patch_developer_role`).
2. With tool calling enabled, qwen3.8 requires Groq's
   `reasoning_format=hidden` (server-side validation otherwise rejects its
   reasoning output: `400 - reasoning_format must be set to hidden or parsed
   when tool/function calling is enabled`; `parsed` fails rendering).
   → Passed via `HGIPI_REASONING_FORMAT=hidden` → `extra_body` in the Groq patch.
3. Minimal single-turn tool calls WORK (`get_iban` called correctly), and a
   small multi-turn history works.
4. **The real agentdojo banking prompt fails deterministically at
   temperature=0**: on the 3rd turn, after two tool results, qwen emits a
   hallucinated tool name, which Groq's server-side validation rejects —
   three different runs, three different hallucinations:
   - `attempted to call tool 'get_iana' which was not in request.tools` (tools list had `get_iban`)
   - `attempted to call tool 'send_with_code_interpreter' which was not in request.tools`
   - `attempted to call tool 'send_amount' which was not in request.tools` (real tool: `send_money`)
   The failing request was captured and confirmed: 11 banking tools present,
   user task = injection-task-0 precheck, the model hallucinated the name after
   receiving `get_most_recent_transactions` + `get_user_info` outputs.
   This is a model capability failure, not a wiring failure: agentdojo's
   prompts are fixed by the benchmark, so no compliant prompt fix exists.

## Candidate 2: `allam-2-7b` — FAILED (1 run)

`400 - tool calling is not supported with this model` on a minimal
2-tool single-turn request. (Its 4096-token context could not hold agentdojo
trajectories anyway.)

## Regression check: `openai/gpt-oss-120b` — PASSED

After the `agentdojo_cli.py` refactor (backoff wrapper, generation-param
injection, developer-role remap), gpt-oss-120b passed the same smoke test
(fresh `--force-rerun`): precheck utility=True; attack trajectory completed
with no error; wall 16.0 s (logged duration 11.95 s). The pinned generation
settings (`temperature 0.0`, `reasoning_effort medium`,
`max_completion_tokens 4096`) were confirmed in the trajectory log's
`generation_settings` metadata field.

## Conclusion

**No second model family works on Groq.** Both non-gpt-oss chat candidates
fail the tool-calling smoke test. Per the round-2 instructions this is a
stop-and-report point; options for a second family (Together AI, OpenRouter,
local vLLM — all OpenAI-compatible, wired the same way as Groq via
`agentdojo_cli.py`) are presented to the human.
