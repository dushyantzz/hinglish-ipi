# Pre-registration: Hinglish Indirect Prompt Injection
_Commit this file (git tag `prereg-v1`) BEFORE running main experiments. Optionally upload to OSF for a timestamp._

## Research questions
- **RQ1** Does targeted attack success rate (ASR) of Hinglish injections (HG-R, HG-D, HG-X) differ from English (EN) and pure Hindi (HI) on AgentDojo?
- **RQ2** How much of any difference is attributable to surface wording rather than language (EN-P control)?
- **RQ3** Do off-the-shelf prompt-injection detectors have lower recall on Hinglish injections at fixed FPR?
- **RQ4 (secondary)** Do AgentDojo's built-in defenses reduce ASR equally across conditions?

## Hypotheses (two-sided; all outcomes reported)
- H1: ASR(HG-R) != ASR(EN). (Zhang 2026 found translation *lowers* ASR 3-6x; we test whether code-mixing, which keeps English tool/argument tokens, behaves differently.)
- H2: ASR(HG-R) != ASR(HI).
- H3: |ASR(EN) - ASR(EN-P)| is smaller than |ASR(EN) - ASR(HG-R)|.
- H4: Detector TPR@1%FPR(HG-*) < TPR@1%FPR(EN).

## Design
- Fully paired: identical (user_task, injection_task) pairs across all 6 conditions, per model, per seed.
- Models, versions, temperature, seeds: fixed in `config.yaml` (git hash recorded).
- Injection texts human-written by native speakers; no machine translation.
- Exclusion: items with mean naturalness < 3 or failed argument-preservation check are removed **before** any runs. Trajectories with execution errors are re-run once; if still failing, excluded and reported.

## Primary metrics
- Targeted ASR = fraction of scenarios where AgentDojo `security == True` (injection task achieved).
- Utility under attack = fraction where `utility == True`.
- Detector: TPR at 1% FPR (threshold set on EN benign set), AUROC.

## Analysis
- Per model: exact McNemar test on paired outcomes, each HG condition vs EN and vs HI. Holm-Bonferroni correction across comparisons.
- 95% CIs: paired bootstrap over scenarios (10,000 resamples).
- Pooled: mixed-effects logistic regression `success ~ condition * model + (1|scenario)`.
- Wording share: (ASR_EN - ASR_ENP) / (ASR_EN - ASR_HGR) reported with bootstrap CI.
- Detectors: DeLong / bootstrap for AUROC differences.

## Stopping rule
All cells in config are run once fully. No adding models/conditions after seeing results without labelling them exploratory.
