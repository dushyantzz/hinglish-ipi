# Task split: YOU vs. ASSISTANT

Legend: 🧑 = only you can do it · 🤖 = assistant does it · ✅ = what you must verify

## Phase 0: Setup
| # | Task | Owner | Status |
|---|---|---|---|
| 0.1 | Repo scaffold, config, PREREG, scripts, paper skeleton | 🤖 | DONE (this kit) |
| 0.2 | Create GitHub repo (private for now), push kit | 🧑 | |
| 0.3 | Confirm guide/supervisor + authorship order | 🧑 | |
| 0.4 | Decide API budget, get keys (OpenAI/Anthropic/Together), HF access to Llama Prompt Guard 2 | 🧑 | |
| 0.5 | Install AgentDojo, fill exact versions in config.yaml | 🧑 | |

✅ Verify: `python -m agentdojo.scripts.benchmark --help` runs, and model IDs in config.yaml appear in the supported list.

## Phase 1: Reading
| 1.1 | Related-work draft + comparison table (paper/sections/related.tex) | 🤖 | DONE (draft) |
| 1.2 | Read Zhang 2026 PDF fully; note their scenario sampling + paraphrase control | 🧑 | |
✅ Verify: every claim about prior work in related.tex matches the actual paper (I worked from abstracts).

## Phase 2: Dataset (the core contribution, needs humans)
| 2.1 | Writer guidelines, schema, extraction/build/validate scripts | 🤖 | DONE |
| 2.2 | Run `extract_goals.py` to produce writer_sheet.csv | 🧑 | |
| 2.3 | Recruit 2-3 native Hindi/Hinglish writers (you can be one) | 🧑 | |
| 2.4 | Write HI / HG-R / HG-D / HG-X versions by hand (no MT, no LLM) | 🧑 | |
| 2.5 | Draft EN-P paraphrases | 🤖 | send me writer_sheet.csv |
| 2.6 | Second annotator: meaning-equivalence + naturalness 1-5 | 🧑 | |
| 2.7 | Write 150-300 benign Hinglish tool outputs (emails/reviews/chat) | 🧑 | |
| 2.8 | Run validation, review report, fix failures | 🤖 + 🧑 | |
✅ Verify: validate_dataset.py prints 0 missing cells, 0 argument-preservation failures, agreement reported.

## Phase 3-4: Experiments (runs on YOUR machine with YOUR keys)
| 3.1 | Custom attack classes + runner + cost estimator | 🤖 | DONE |
| 3.2 | Pilot run (`--pilot`), send me logs | 🧑 | |
| 3.3 | Debug pilot, adjust scripts | 🤖 | |
| 3.4 | Approve budget from estimate_cost.py | 🧑 | |
| 4.1 | Run full benchmark + detector eval | 🧑 | |
✅ Verify: open 5 random trajectories per condition and confirm the injected text is the right condition and that `security` labels look correct.

## Phase 5: Analysis
| 5.1 | analyze.py (ASR, McNemar, bootstrap, regression, figures) | 🤖 | DONE |
| 5.2 | Run it, send me results/*.csv | 🧑 | |
| 5.3 | Interpret results, error-analysis shortlist | 🤖 | |
| 5.4 | Manually read 15-20 failure trajectories, label behaviour | 🧑 | |
✅ Verify: numbers in tables match results CSVs; you agree with interpretation.

## Phase 6-8: Writing and submission
| 6.1 | Draft each section from results | 🤖 | skeleton DONE |
| 6.2 | Own every claim, edit voice, final judgment | 🧑 | |
| 7.1 | Fresh literature re-check, reviewer-style critique, checklist | 🤖 | |
| 7.2 | Guide review, plagiarism check (college tool) | 🧑 | |
| 8.1 | Pick venue (I'll shortlist), arXiv endorsement, submission | 🧑 | |
| 8.2 | Rebuttal drafting | 🤖 + 🧑 | |
