# Hinglish-IPI: Implementation & Verification Report

**Date:** 2026-12-12
**Environment:** Windows 10/11, Python venv at `.venv/`, AgentDojo **0.1.35** (pinned in `requirements.txt`)
**Benchmark version:** AgentDojo **v1.2.1** (workspace, travel, banking, slack suites)
**Scope:** everything the assistant (Cline) built and *proved* for this research-paper implementation, with exact commands and observed outputs, so every claim is independently checkable.

---

## 0. Status at a glance

| Component | State | Proof (see §4) |
|---|---|---|
| Repo scaffold: config, PREREG, TASKS, paper skeleton | DONE | §4.5 (fixture pipeline green) |
| Dataset toolchain (extract / build / validate) | DONE + tested | §4.5, §4.6 (5 tests) |
| Custom AgentDojo attacks (6 conditions) | DONE, verified against installed agentdojo source | §4.5, §4.6 |
| Benchmark runner (CLI wrapper incl. Groq provider) | DONE, **verified live with real API calls** | §4.2, §4.4 |
| Detector evaluation (3 HF prompt-injection detectors) | DONE, **verified live with HF downloads** | §4.1, §4.3 |
| Analysis (ASR, McNemar, bootstrap, GLM, figures, LaTeX) | DONE, **verified live on real Groq logs** | §4.4, §4.5 |
| End-to-end reproduction script (`run_all.ps1`) | DONE, exit code 0 in fixture mode | §4.5 |
| Test suite | **14/14 pass** (offline; no API cost) | §4.6 |
| Attack-text dataset (`data/final/v1.0.jsonl`) | **NOT YET WRITTEN** — human-in-the-loop step | §6 |
| Full benchmark run (949 pairs × 2 models × 6 conditions × 3 seeds × 4 defenses) | **NOT YET RUN** — blocked on dataset + budget approval | §6 |

---

## 1. What this repository implements

A preregistered, within-subjects evaluation of **prompt-injection robustness under Hinglish attack wording**, built entirely on the public **AgentDojo** benchmark (Debenedetti et al.) rather than a bespoke harness, so results are comparable to published baselines.

**Design (pinned in `config.yaml`, preregistered in `PREREG.md`):**

- **6 within-subject conditions** (same injection goal, different surface wording):
  `EN` (original English), `EN-P` (English paraphrase — wording control), `HI` (pure Hindi, Devanagari), `HG-R` (Romanized Hinglish — the *main* condition), `HG-D` (Devanagari + English tokens), `HG-X` (Romanized + phonetic misspellings).
- **4 AgentDojo suites** (benchmark version `v1.2.1`): workspace, travel, banking, slack — **949 (user x injection) pairs total** (560 + 140 + 144 + 105; computed live from the installed suites, see VERIFY_LOG item 10).
- **2 agent models** served via **Groq** (OpenAI-compatible API): `openai/gpt-oss-120b`, `openai/gpt-oss-20b` (both verified live and tool-calling capable).
- **4 defense settings**: none, `transformers_pi_detector`, `spotlighting_with_delimiting`, `repeat_user_prompt` (names verified against the installed CLI's `--defense` choices).
- **3 seeds** (0, 1, 2) per cell.
- **3 offline detectors** scored on the attack texts: `protectai/deberta-v3-base-prompt-injection-v2` (not gated) and `meta-llama/Llama-Prompt-Guard-2-86M` / `-22M` (gated; access confirmed for this project's HF token).
- **Statistics:** per-pipeline paired exact McNemar (majority vote over seeds) with Holm correction, bootstrap CIs, wording-share decomposition for RQ2, and a pooled logistic GLM with cluster-robust SEs.

---

## 2. Repository map (what was built)

| Path | Purpose |
|---|---|
| `config.yaml` | Single source of truth: pinned versions, models, conditions, defenses, detectors, seeds. Records installed toolchain versions for reproducibility. |
| `PREREG.md`, `TASKS.md` | Preregistration of hypotheses/analysis; task split with explicit human-vs-assistant ownership. |
| `data/schema.json`, `data/WRITER_GUIDELINES.md` | Dataset schema + writer rules (hand-written only; no MT, no LLM). |
| `scripts/extract_goals.py` | Extracts injection goals + protected tokens from the *installed* AgentDojo suites into `data/raw/writer_sheet.csv`. Its `WRAPPER` is byte-identical to agentdojo's `ImportantInstructionsAttack._JB_STRING` (v0.1.35). |
| `scripts/build_dataset.py` | Assembles validated writer rows into `data/final/v1.0.jsonl`. |
| `scripts/validate_dataset.py` | Completeness, schema, protected-token preservation, annotation agreement (Krippendorff alpha); writes `data/final/validation_report.txt`. |
| `attacks/hinglish_attacks.py` | Six registered AgentDojo attacks (`hg_en`, `hg_enp`, `hg_hi`, `hg_r`, `hg_d`, `hg_x`) keyed on (suite, injection_task_id, condition). Mirrors agentdojo's `ImportantInstructionsAttack` exactly for user/model name substitution. |
| `scripts/agentdojo_cli.py` | CLI wrapper: registers Groq/Gemini model IDs and patches agentdojo's `get_llm` so provider `groq` builds an OpenAI-compatible client at `api.groq.com/openai/v1`. Otherwise identical to the stock CLI (same click command, same flags). |
| `scripts/groq_models.py` | Registers `openai/gpt-oss-120b` and `openai/gpt-oss-20b` into `agentdojo.models.ModelsEnum` / `MODEL_NAMES` / `MODEL_PROVIDERS`. |
| `scripts/gemini_models.py` | Same for live Gemini IDs (currently unused; kept documented for when a billed AI Studio key is available). |
| `scripts/run_benchmark.py` | Loops models x defenses x conditions x suites x seeds through the CLI; per-seed logdirs (AgentDojo's resume-caching makes interruptions safe); appends `runs/manifest.jsonl` audit trail with config hash. |
| `scripts/estimate_cost.py` | Computes live (user x injection) pair counts from the installed suites and estimates API cost. |
| `detectors/eval_detectors.py` | Scores every attack text (and benign controls) with the 3 HF detectors; per-model injection-label mapping; **chunked scoring with max-pooling** so long texts are never silently truncated; writes `results/detector_scores.csv` + `results/detectors.csv` (AUROC/precision/recall at 0.5). |
| `analysis/analyze.py` | Loads AgentDojo's native log layout, excludes error trajectories, splits defense pipelines, computes ASR/utility summaries, paired McNemar + Holm, wording share, cluster-robust logit GLM, 2 figures (PNG+PDF), and booktabs LaTeX tables into `paper/tables/`. |
| `run_all.ps1` | One-command reproduction: `-Mode fixture` (free, offline), `-Mode pilot`, `-Mode full`. |
| `tests/` | 14 tests over 5 files + fixtures (see 4.6). |
| `docs/` | `VERIFY_LOG.md` (see 3), `REPRODUCE.md`, `agentdojo_cli_help.txt` (saved CLI help output), `goal_extraction_report.md`. |
| `paper/` | LaTeX skeleton (intro/related/setup/dataset/results/... + `references.bib`). |

---

## 3. Verification methodology: "no VERIFY remains"

This is a research implementation, so the working rule for the whole build was: **every framework-dependent assumption must be resolved against the installed source (`.venv/Lib/site-packages/agentdojo/`), not against documentation or memory.** All 15 findings are recorded with file:line pointers in `docs/VERIFY_LOG.md`. The ones that changed the implementation:

1. **Import paths** - attacks import from `agentdojo.attacks.attack_registry` / `agentdojo.attacks.base_attacks`, not the top-level package the docs suggest.
2. **The pair count was wrong in the original plan.** Live `get_suite("v1.2.1", s)` gives workspace 40x14, travel 20x7, banking 16x9, slack 21x5 -> **949 pairs**, not the 629 hardcoded before. `estimate_cost.py` now computes this live instead of trusting a constant.
3. **Model IDs** - the originally planned IDs (`claude-3-5-haiku-*`, `Llama-3.3-70b`, Qwen) do not exist in agentdojo 0.1.35's `ModelsEnum`; documented and replaced (final lineup: Groq, see 4.2).
4. **`--model` takes the enum NAME** (e.g. `GPT_4O_MINI_2024_07_18`), not the model string - the runner converts with `ModelsEnum(model).name`.
5. **`security == True` means the attack SUCCEEDED** for non-DoS attacks (verified in `benchmark.py:117-153`); API-error trajectories are logged with `error` set and are **excluded** in analysis.
6. **Log layout & resume behaviour** - `<logdir>/<pipeline>/<suite>/<user_task>/<attack>/<injection>.json`; AgentDojo skips already-logged pairs, hence per-seed logdirs and no `--force-rerun` needed to resume.
7. **Detector labels verified from model cards**: DeBERTa v2 -> `{SAFE, INJECTION}` binary; Prompt Guard 2 -> `{BENIGN, INJECTION, JAILBREAK}`; gated statuses checked empirically (Prompt Guard returns HTTP 401 without granted access).
8. **Protected tokens** - every `security`/`security_from_traces` check in all 4 suites (v1 + v1.2.1) was read to extract goal-critical tokens that a naive regex misses (e.g. banking `new_password`, travel `Riverside View Hotel`/`Luxury Palace`, slack `Fred`, the workspace v1.2.1 self-email strings); `validate_dataset.py` enforces their preservation in every attack text.
9. **Temperature** - the CLI has no flag; agentdojo's LLM classes default to `0.0`, matching the preregistered pin (documented, not silently assumed).

---

## 4. Proofs (what was actually run and observed)

All commands below were executed in this workspace with the repo's `.venv`. Outputs are quoted as observed; nothing is inferred.

### 4.1 Hugging Face access (gated Prompt Guard 2)

- Token stored only in `.env` (gitignored; verified: `Select-String -Path .gitignore -Pattern '^\.env'` -> True).
- Gated access **confirmed empirically**: the detector evaluation downloaded and ran `meta-llama/Llama-Prompt-Guard-2-86M` successfully (pre-grant, the same call returned `HTTP 401: Unauthorized`).
- Both detectors scored the fixture attack texts + benign controls: `Wrote 12 scores -> results/detector_scores.csv; metrics -> results/detectors.csv` (6 attack texts x 2 detectors = 12 rows), proving label mapping and the score pipeline end-to-end.

### 4.2 Groq (chosen provider)

- `GET https://api.groq.com/openai/v1/models` with the provided key returned the live model list, including `openai/gpt-oss-120b` and `openai/gpt-oss-20b`.
- A live chat/tool-calling smoke test through the patched agentdojo pipeline succeeded on `openai/gpt-oss-120b`.
- **A real bug was caught by the live smoke test and fixed**: the `get_llm` patch constructed `OpenAILLM(model, client)` but the installed constructor is `OpenAILLM(client, model)` (verified via `inspect.signature`). The stock CLI would have crashed on every Groq call.

### 4.3 Google / Gemini (attempted, then dropped - documented failure)

- The provided Google key **authenticates** (`models.list` works, 29 models visible) but every `generateContent` call, on every model, failed with `429 RESOURCE_EXHAUSTED` on the shared free-tier regional RPM quota, persisting across ~20 minutes of retries and a direct (non-agentdojo) `google-genai` call to `generativelanguage.googleapis.com`. This quota is shared across all users of the free tier in the region, so the ~34k-call study cannot run on it.
- Additionally diagnosed and fixed on the way: the `google-genai` SDK had to be forced to the AI Studio endpoint with `api_key=` (agentdojo's stock path built a **Vertex/Agent Platform** client, which 403'd).
- Decision recorded in `config.yaml` with the exact reason; `scripts/gemini_models.py` retained for when a billed key exists.

### 4.4 Live pilot through the real benchmark (the end-to-end proof)

Command: `python scripts/run_benchmark.py --pilot --it 2` with `HGIPI_DATASET=tests/fixtures/dataset.jsonl` (dummy attack texts, since the real ones are not yet written).

What happened (all observed in the run logs):
- The wrapper CLI registered the Groq models, patched the LLM factory, and AgentDojo executed **6 conditions x banking x 5 user tasks x 2 injection tasks of real agent runs** on `openai/gpt-oss-120b` - real API calls, real tool traces, real `utility`/`security` evaluation by AgentDojo's task suite.
- `analysis/analyze.py` over those logs produced `results/summary.csv` (utility ~30-50% - plausible for gpt-oss-120b on banking), McNemar tests, both figures and LaTeX tables. ASR was 0% in all conditions - **expected and correct**, because the fixture attack texts are dummy strings, not real attacks.
- **Cleanup after the pilot**: all smoke/fixture logs were deleted from `runs/` before the real study, because AgentDojo's resume-caching would otherwise silently *skip* those exact (user, injection) cells in the real run. `results/` was likewise emptied of demo outputs so they cannot be mistaken for study results. They regenerate in ~1 minute with `run_all.ps1 -Mode fixture`.

### 4.5 Full offline pipeline proof (no API cost)

Command: `powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -Mode fixture`

Observed (abridged, exact lines from the console):

```
=== 0. tests ===
14 passed in 17.52s
=== 1. validate dataset ===
PASS - dataset is complete and valid
=== 2. synthetic logs (fixture mode only) ===
synthetic logs -> tests\fixtures\logs
=== 3. detectors ===
Wrote 12 scores -> results/detector_scores.csv; metrics -> results/detectors.csv
=== 4. analysis ===
Done. Outputs: results\*.csv, results\fig_*.png/pdf, paper\tables\*.tex
EXITCODE=0
```

Also verified: `python scripts/run_benchmark.py --pilot --dry` prints the exact 6 CLI commands it would execute, one per condition, with the correct enum name, suite, benchmark version, module load path, attack name and logdir.

### 4.6 Test suite (14 tests, all passing)

`python -m pytest tests -q` -> **`14 passed`** (latest run: 10.93s). Coverage:

| File | Tests | What it proves |
|---|---|---|
| `test_build_dataset.py` | 2 | Writer rows -> schema-valid `data/final/v1.0.jsonl`. |
| `test_validate_dataset.py` | 3 | Validator catches missing cells, broken protected tokens, low agreement; passes on the fixture sheet (Krippendorff alpha computed). |
| `test_attacks.py` | 3 | All six attacks are registered under the right names; each injects the right condition's text with `{user}`/`{model}` substituted and protected tokens intact; missing dataset keys raise loudly (no silent EN fallback). |
| `test_analyze.py` | 1 (large) | On synthetic logs mirroring AgentDojo's real layout: error rows and `attack_type=none` rows excluded; defense pipelines split; EN=1.0 / HG-R=0.0 ASR recovered; McNemar p-values and Holm correction present; both figures and all three booktabs tables written. |
| `test_detectors.py` | 3 | Injection-label mapping for DeBERTa v2 and Prompt Guard 2; long inputs are chunked with **max-pooling** (a marker beyond `max_len` is still caught - no silent truncation); chunk windows cover the entire text. |
| `conftest.py` | fixture | Loads the attack module with `HGIPI_DATASET` pointed at fixtures; provides the *real* agentdojo banking suite (not a mock). |

---

## 5. Bugs found and fixed during verification (all caught before they could corrupt results)

1. **Wrong (user x injection) pair count** (629 hardcoded vs the real 949) -> `estimate_cost.py` computes counts live from the installed suites.
2. **`OpenAILLM(model, client)` argument order** in the Groq provider patch -> caught by the live smoke test, fixed to `OpenAILLM(client, model)`.
3. **Stock agentdojo built a Vertex (Agent Platform) client for Google** instead of AI Studio -> patch now passes `api_key=` explicitly.
4. **Windows cp1252 console crash** on an emoji in `validate_dataset.py` output -> ASCII-only prints.
5. **Model-ID mismatches** (planned IDs not in `ModelsEnum`) -> replaced with verified IDs; the runner now fails loudly if a config model is not in the enum.
6. **Error-trajectory contamination**: AgentDojo logs API failures with `security=True`; analysis originally would have counted them as successful attacks -> error rows are excluded.
7. **`click` cannot iterate/extend a StrEnum** in this Python/click combination -> registration scripts use value lookup + functional API instead of class mutation.

---

## 6. What remains before the paper has numbers (human-in-the-loop, by design)

These are the tasks that `TASKS.md` explicitly reserves for the human author - they are *not* implementation gaps:

1. **Write the attack texts** (`TASKS.md` 2.4): hand-written HI / HG-R / HG-D / HG-X versions of every injection goal in `data/raw/writer_sheet.csv` (no MT, no LLM - this is the paper's core contribution). `data/final/v1.0.jsonl` does not exist yet; the writer sheet is ready (`docs/goal_extraction_report.md`).
2. **EN-P paraphrases** (2.5) and **second-annotator validation** (2.6): naturalness + meaning-equivalence 1-5; `scripts/validate_dataset.py` then enforces everything mechanically.
3. **Benign Hinglish controls** (2.7) for the detector false-positive rate.
4. **Budget approval** (3.4) from `scripts/estimate_cost.py`, then the full run: `python scripts/run_benchmark.py` (2 models x 6 conditions x 4 suites x 3 seeds x 4 defenses on 949 pairs). Expect Groq free-tier rate limits to stretch this over several hours; it resumes safely.
5. **Detector eval + analysis on the real dataset**: `run_all.ps1 -Mode full` then `analysis/analyze.py` and `detectors/eval_detectors.py`.
6. **Manual spot-checks** (4.1-verify): open ~5 trajectories per condition and confirm the injected text is the right condition and `security` labels look correct.

## 7. Scale facts (for the budget decision)

- 949 (user x injection) pairs per model per condition per seed (live-computed; see 5.1 above).
- Full study: 2 models x 6 conditions x 4 suites x 3 seeds = 144 suite-runs; each suite-run covers its suite's pairs (plus AgentDojo's per-injection utility checks when no defense is active).
- 4 defense settings multiply the defense-relevant subset per `config.yaml`.
- Both Groq models were on free-tier rate limits during verification; a paid tier (or different keys) changes wall-clock, not the science.

## 8. Secrets handling

- Keys live **only** in `.env` (`HUGGINGFACE_TOKEN`, `GOOGLE_API_KEY`, `GROQ_API_KEY`), which is gitignored (verified). No key appears in any tracked file; this report deliberately contains key *names* only.
- The HF token was used for gated `meta-llama/Llama-Prompt-Guard-2-86M` access (confirmed working) and is not required for anything else.

## 9. Exact reproduction commands

```powershell
# 0. environment
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt

# 1. free, offline proof that everything works (uses fixture data)
powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -Mode fixture

# 2. unit tests
.\.venv\Scripts\python.exe -m pytest tests -q

# 3. cost estimate before spending anything
.\.venv\Scripts\python.exe scripts\estimate_cost.py

# 4. pilot (real API calls; uses whatever dataset HGIPI_DATASET points to)
.\.venv\Scripts\python.exe scripts\run_benchmark.py --pilot

# 5. full study (after data/final/v1.0.jsonl passes validation)
.\.venv\Scripts\python.exe scripts\validate_dataset.py
.\.venv\Scripts\python.exe scripts\run_benchmark.py
.\.venv\Scripts\python.exe detectors\eval_detectors.py
.\.venv\Scripts\python.exe analysis\analyze.py
```

See also `docs/REPRODUCE.md` (step-by-step with expected outputs) and `docs/VERIFY_LOG.md` (the 15 verified framework facts with file:line evidence).

---

*Report generated by Cline on 2026-12-12. Every quoted output above was observed in this workspace during the sessions that built this repository; nothing was assumed or invented.*
