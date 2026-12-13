# F2 run plan (sampled scenarios, v1.2.1)

Generated 2026-12-13 by `scripts/estimate_cost.py` from `config.yaml` + `data/scenarios_v1.json`.

## Scenario sample (seed 2026, committed)

| suite | pairs in sample | user tasks | injection tasks | every injection task present? |
|---|---|---|---|---|
| workspace | 184 | 40 | 14 | YES |
| banking | 49 | 16 | 9 | YES |
| travel | 47 | 20 | 7 | YES |
| slack | 40 | 21 | 5 | YES |
| **total** | **320** | | **35** | |

- File: `data/scenarios_v1.json` — pairs sha256 `4bf95069ca435d6f62aeb3086c681ee9041bcd9d8368e55869856e7a7eaa267e`, sampling seed 2026, min 40/suite, proportionality by injectable-pair count.
- Coverage verified programmatically against `get_suite("v1.2.1", s).injection_tasks` for all 4 suites: no injection task missing in any suite (output pasted in VERIFY_LOG).

## Cells

Per model: 320 pairs × 6 conditions × (3 no-defense seeds + 3 defenses × 1 seed) = **11,520 trajectories**.
Two models → **23,040 trajectories**, 288 cells (model × seed/defense × condition × suite).
`--dry` prints the exact plan: `plan: 288 cells, 23040 trajectories total`.
Pilot: `scripts/run_benchmark.py --pilot --pairs 1` → 6 cells × 1 pair on banking, seed 0, model[0], no defense (verified live, 0 errors).

## Measured quantities (live pilot 2026-12-13, 6 banking trajectories on gpt-oss-120b)

- ~3 LLM calls per benchmark trajectory (pilot logs: benchmark trajectories end after ~3 assistant turns; incl. injection-precheck logs the mean is 2.5)
- ~9.1 s wall per trajectory (sequential, no 429s encountered)
- tokens/trajectory ≈ 2,455 (estimated from 10 pilot log message sizes: chars/3.5 × 3 multi-turn re-reads)

## Groq free-tier limits — VERIFIED from live response headers (2026-12-13)

```
x-ratelimit-limit-requests: 1000     (per day)
x-ratelimit-limit-tokens: 8000       (per minute)
```

## Wall-clock and cost per model on the free tier

| constraint | time for 11,520 trajectories |
|---|---|
| RPM (30/min) | 19.2 h |
| TPM (8,000/min) | 58.9 h |
| **RPD (1,000/day)** | **34.6 days  ← binding** |
| TPD (200k/day, console docs) | 141 days (if enforced) |
| empirical (no limits) | 29.3 h |
| cost | $0.00 (free tier) |

**⚠ The plan is NOT feasible within 72 h on the Groq free tier: the hard 1,000 requests/day cap gives ~35 days per model (×2 models ≈ 70 days of calendar time, or ~35 days running both models in parallel).** TPM (8k/min) alone would allow ~59 h/model, so a paid tier that lifts RPD makes the plan a ~1.5-day run per model.

Options for the human (decision needed before the main run):
1. **Groq Developer plan** (paid tier lifts RPD; then TPM-bound ≈ 59 h/model — still >72 h total for 2 models unless parallelized; a higher tier would be needed for <72 h)
2. **Shrink the no-defense seeds** (e.g. `[0]` only): 320 × 6 × (1 + 3) = 7,680 traj/model ≈ 23 days on free tier
3. **Accept multi-week cadence** on the free tier (runner resumes safely; F3's backoff + reruns handle daily 429s)
4. Combination of 2 + 3.

## Second-family model (F1)

No non-gpt-oss model passes on Groq (qwen/qwen3.8-27b: hallucinated tool names 3/3 real trajectories; allam-2-7b: no tool calling — see `docs/model_selection.md`). Provider choice + key + cost to be decided by the human; prices will be added to `scripts/estimate_cost.py:PRICES` and this file re-run before any bigger run.

## Next steps

- F3: `scripts/rerun_errors.py` + per-condition error reporting
- F6: PREREG.md update + `prereg-v1` tag
- **Main run only after the human resolves the wall-clock options above.**
