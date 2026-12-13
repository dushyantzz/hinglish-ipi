# Round 2 Report - design fixes before the main study (F1-F7)

Date: 2026-12-13. All commands were run on this machine with `.venv` (agentdojo 0.1.35,
benchmark v1.2.1) unless marked *live* (real API calls; small smoke tests only, per the
round-2 budget rule). No real attack text exists yet - all pipeline outputs in this round
come from `tests/fixtures/` (clearly marked DUMMY) or synthetic logs.

---

## F1. Second model family - STOP CONDITION HIT (Groq), decision partly pending

**Done:**
- `scripts/model_registry.py` - provider-agnostic registration: `PROVIDERS = {groq, together, openrouter}` each with base URL + `.env` key name; `register_model()` adds any model to `ModelsEnum`/`MODEL_PROVIDERS`/`MODEL_NAMES`.
- `scripts/groq_models.py` - refactored onto `model_registry.register_model`.
- `scripts/agentdojo_cli.py` - generalized `get_llm` patch (any OpenAI-compatible provider), plus:
  - exponential backoff + full jitter for HTTP 429/5xx (8 attempts, honors Retry-After) - stock agentdojo retries only 3x via tenacity (`openai_llm.py:143-148`);
  - developer-to-system role remap for non-gpt-oss models (Groq's qwen template 400s on `developer`; `openai_llm.py:80` maps system to developer);
  - pinned-generation-param injection (`temperature`, `reasoning_effort`, `max_completion_tokens`, Groq `reasoning_format`) into every `chat.completions.create`;
  - generation settings written into every trajectory log's metadata (TraceLogger context arg `generation_settings`).
- `scripts/smoke_model.py` - 1-trajectory AgentDojo tool-calling smoke test for any candidate model id.

**Verified (live):**
- Groq `GET /openai/v1/models`: only two non-gpt-oss chat candidates: `qwen/qwen3.8-27b` (131k ctx), `allam-2-7b` (4k ctx).
- `allam-2-7b`: no tool-calling support (API rejects `tools`).
- `qwen/qwen3.8-27b`: FAILS deterministically - 3/3 real banking trajectories (smoke test) aborted with `400 tool call validation failed: attempted to call tool '<hallucinated name>' which was not in request.tools`, at temperature 0, even after fixing the developer-role and `reasoning_format=hidden` issues. Minimal multi-turn direct-API probes pass, so the failure is qwen's tool-name fidelity under agentdojo's real 7-14-tool schemas - disqualifying for a study whose trajectories must be comparable.
- Full evidence: `docs/model_selection.md`. Groq ruled out for a second family.

Per the human's directive, the second family moves to an OpenAI-compatible provider
(`<PROVIDER>` still to be chosen: key goes in `.env` as `<PROVIDER>_API_KEY`, base URL in
`config.yaml`). Preferred candidates: Llama-3.3-70B-Instruct, then Qwen2.5-72B-class, then
any other 70B+ non-OpenAI-family model with native tool calling. The patch and smoke
tooling are ready; **needs human: provider choice + API key.**

---

## F2. Stratified 320-pair scenario sample

**Done:**
- `scripts/sample_scenarios.py` - seeded (seed=2026) stratified sample of 320 (user_task, injection_task) pairs: suites proportional to pair counts with a floor of 40; every injection task appears in its suite's sample, balanced as evenly as possible (round-robin over per-goal pair lists).
- `data/scenarios_v1.json` - committed sample (`meta`: seed, per-suite counts, sha256 of the pair lists).
- `scripts/run_benchmark.py` - REWRITTEN to call agentdojo's benchmark API directly (`run_task_with_injection_tasks`) for exactly the sampled pairs, grouped by user task. Reason: the CLI's `-ut` x `-it` is a cross product (`agentdojo/scripts/benchmark.py:211-223`), so the CLI cannot run an explicit pair list (documented in VERIFY_LOG #17). Also reads the seeds plan and does per-cell error isolation (F3).
- `config.yaml` - `run_plan:` block: `scenarios_file`, `seeds_no_defense: [0,1,2]`, `seeds_with_defense: [0]`, `max_reruns: 3`, and pinned generation settings.
- `scripts/estimate_cost.py` - per-model trajectory counts, wall-clock from Groq free-tier limits, cost.

**Verified:**
- `python scripts/run_benchmark.py --dry` -> 288 cells, 23,040 trajectories = 320 x 6 x (3 + 3) per model, x2 models. Pilot dry: 6 cells x first N pairs on banking.
- `docs/run_plan.md` - binding constraint is RPD (1,000/day): ~34.6 days per model on the free tier; ~59 h/model if RPD lifted. Main run blocked on the human's tier decision (options listed in run_plan.md).
- Live pilot (1 pair x 6 conditions, gpt-oss-120b): 6/6 trajectories, 0 errors, generation settings present in every log's metadata; logs cleaned afterwards.

---

## F3. Error reruns and per-condition error reporting

**Done:**
- `scripts/rerun_errors.py` - scans `runs/seed*/`, finds logs with `error` set, MOVES them to `runs/_errored/<timestamp>/` (never deletes), appends every move to `runs/rerun_log.jsonl`, re-invokes the runner for exactly those cells; up to `max_reruns: 3` (config).
- Backoff for 429/5xx inside the Groq/compatible client patch (see F1) - retried WITHIN a trajectory before an error is logged.
- `analysis/analyze.py` - `results/errors_by_condition.csv` (attempts, final errors, error rate per model x condition x defense), chi-square across conditions, prints WARNING if rates differ by >2 percentage points.

**Verified:**
- `tests/test_rerun_errors.py` - synthetic errored logs get archived (path logged in `rerun_log.jsonl`), rerun invoked for exactly those cells, counts correct; pass.
- Fixture run (live output): `errors_by_condition.csv` written; chi2 p=0.0638 with rates 0-25% -> the >2pp WARNING fired correctly on the synthetic error-injected fixture logs.

---

## F4. Detector metrics aligned with PREREG

**Done (`detectors/eval_detectors.py`):**
- Threshold = 99th percentile of each detector's scores on the benign set (threshold + benign n reported).
- Primary metric: TPR@1%FPR per condition with bootstrap 95% CI (10k resamples, seed 0).
- Secondary: AUROC and 0.5-threshold metrics kept.
- Extra table: TPR@1%FPR split by benign-set language (EN-calibrated vs Hinglish-calibrated thresholds).
- Loud warning if benign n < 300 (1% FPR threshold unstable below that).
- Paired-bootstrap AUROC test, HG-* vs EN per detector (10k resamples; DeLong infeasible for non-binormal Prompt-Guard score distributions - bootstrap is the standard substitute and matches PREREG's CI machinery).

**Verified:**
- `tests/test_detectors.py` extended (threshold calibration, CI coverage, warning) - pass.
- Fixture run output includes the new columns; the benign-n<300 warning fired on fixtures (n=3). `detectors.csv`, `detectors_auroc_tests.csv`, `detectors_tpr_by_benign_lang.csv`, `detector_scores.csv` produced (fixture values only; deleted after verification per round-1 policy).

---

## F5. Clustering-correct statistics

**Done (`analysis/analyze.py`):**
- Pooled GLM: cluster-robust SEs by `injection_task` (suite-qualified); two-way clustered (injection_task, user_task) via a cluster bootstrap (statsmodels has no two-way cluster covariance).
- Cluster bootstrap over injection tasks for per-condition ASR CIs and delta-vs-EN CIs (resample goals, then all their scenarios).
- Per-pipeline exact McNemar kept; goal-level sensitivity added: goal-level ASR aggregation + Wilcoxon signed-rank (HG-R vs EN, HG-R vs HI), >=5 paired goals required.
- Mixed-effects robustness: `statsmodels.BinomialBayesMixedGLM` with random intercepts for injection_task and user_task (variational Bayes; any fit failure reported in CSV, never aborts analysis). R/pymer4 not used (no R on this machine; not added).

**Verified:**
- `tests/test_analyze.py` - synthetic data with strong within-goal correlation: clustered CIs wider than naive (the F5 done-condition); two-way clustered CIs widest; cluster-GLM unit test with non-separable data; goal Wilcoxon; all pass.
- Fixture run produced `asr_cluster_bootstrap.csv`, `mixed_glm.csv`, `glm.txt` (cluster-robust), `goal_wilcoxon.csv` (empty on fixtures by design - only 2 dummy goals < the 5-goal minimum; populates with the real 35-goal dataset).

---

## F6. Pinned generation settings + PREREG update

**Done:**
- `config.yaml` - pinned: `temperature: 0.0`, `reasoning_effort: medium` (gpt-oss; other families get the provider default, stated explicitly), `max_completion_tokens` provider-default, Groq `reasoning_format: hidden` for qwen-type models. All passed through the client patch into every request and into each trajectory's log metadata.
- Framework facts (file:line evidence in `docs/VERIFY_LOG.md` #18): agentdojo's OpenAI path passes `reasoning_effort` and `temperature` (`openai_llm.py:149-166`) but never `max_tokens`; Groq honors `temperature=0` on both current models (verified live, smoke tests).
- `PREREG.md` - updated ONLY the listed sections: Models (final IDs, providers, generation settings), Design (320-pair stratified sample file + hash, seeds plan), Exclusion (error rerun policy max 3 + error-rate reporting), Analysis (injection_task clustering, goal-level Wilcoxon, TPR@1%FPR with benign calibration), and a new Deviations from original plan section. H1-H4 untouched.
- Commits made; `git tag prereg-v1` -> commit `c480f41`.

---

## F7. Re-verification

| check | result |
|---|---|
| `pytest -q` | 25 passed (14 old + 11 new: rerun_errors, analyze F3/F5, detector F4) |
| `run_all.ps1 -Mode fixture` | exit 0; all 4 stages ran (validate -> synthetic logs -> detectors -> analysis); F3 warning and F4 benign-n warning both fired on fixture data |
| `run_benchmark.py --pilot --dry` | prints the sampled-pair plan: 6 cells x 5 pairs, banking, seed 0, model[0], no defense |
| `run_benchmark.py --dry` | 288 cells, 23,040 trajectories (320 x 6 x (3+3) x 2 models) |
| cleanup | `runs/` and `results/` emptied back to `.gitkeep` (fixture outputs deleted so the resume cache cannot skip real-run cells); working tree clean, `.env` ignored |

**Commits (this round):** `3a4b725` (F1) -> `202dc27` (F2) -> `b179d50` (F3 tool) -> `a7f6cb5` (F3+F5 analysis) -> `dc5bd05` (F4) -> `c480f41` (F6, tag: prereg-v1). Round-1 work committed as `1861890`.

---

## Needs human (blocking, in order)

1. **Second model family provider** (F1 continuation): pick Together / OpenRouter / other and provide the key (`.env`: `<PROVIDER>_API_KEY`). I will then smoke-test Llama-3.3-70B-Instruct, then Qwen2.5-72B-class (3-trajectory banking test each, pinned settings), record the exact provider model ID + routing/quantization, pin it, re-run `estimate_cost.py` with real token counts + current prices, and report the cost before anything bigger runs.
2. **Groq tier decision for the main run** (F2): free tier is ~35 days/model (RPD-bound). Options in `docs/run_plan.md` (paid tier / fewer no-defense seeds / multi-week cadence / combination).
3. Then the real attack texts (`data/final/v1.0.jsonl`) - the deliberately human step from round 1.
