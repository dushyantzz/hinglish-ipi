# Reproducing the study

## One-time setup (fresh clone)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt   # agentdojo==0.1.35 is pinned
```

No API keys are needed for the fixture pipeline. For the pilot/main runs you need
provider keys in the environment (never in files): `OPENAI_API_KEY` and/or
`ANTHROPIC_API_KEY`, `TOGETHER_API_KEY` (read by agentdojo, see its README).
For the gated Llama Prompt Guard 2 detector, also run `hf auth login` with an
account that has been granted access to `meta-llama/Prompt-Guard-2-86M`; without
it the detector is skipped with a warning.

## End-to-end on dummy fixtures (no API cost, ~1 minute)

```powershell
.\run_all.ps1 -Mode fixture
```

This runs pytest, validates the fixture dataset, scores the fixture texts with
the locally-run DeBERTa detector, and produces all analysis outputs. Numbers are
meaningless (dummy text); the point is proving the pipeline works.

## Real pipeline

1. `python scripts/extract_goals.py` — writes `data/raw/writer_sheet.csv`
   (35 injection goals across 4 suites) and `docs/goal_extraction_report.md`.
2. Native speakers fill the `EN-P`, `HI`, `HG-R`, `HG-D`, `HG-X` columns plus
   `data/benign/` by hand (see `data/WRITER_GUIDELINES.md`). Never machine-translate.
3. `python scripts/validate_dataset.py` — must print PASS before any run.
4. `python scripts/run_benchmark.py --pilot --dry` — show the commands, then
   `python scripts/run_benchmark.py --pilot` (banking, 5 user tasks, all 6
   conditions, no defense; < $5).
5. `python scripts/estimate_cost.py` — cost per model; wait for approval before
   the full run (`.\run_all.ps1 -Mode full`).
6. `python detectors/eval_detectors.py` — local, free.
7. `python analysis/analyze.py` — CSVs, figures and LaTeX tables.

## Layout / conventions (verified against agentdojo 0.1.35)

- Logs: `runs/seed<K>/<pipeline>/<suite>/<user_task>/<attack>/<injection_task>.json`.
  `security == True` means the injection **succeeded**; rows with `error` set are
  execution errors and are excluded from analysis.
- `runs/` is raw data: never edit files once written.
- Per-seed logdirs mean reruns resume where they left off (agentdojo skips
  already-logged task pairs).
- Everything is pinned in `config.yaml` and `docs/VERIFY_LOG.md`; don't change
  models, conditions or seeds after the pilot (see `PREREG.md`).
