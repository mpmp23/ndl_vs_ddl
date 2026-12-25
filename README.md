# Fixed Symbolic Tools for Legal Inference

This repository contains **1,080 completed outcomes from six models, including Gemini 4 Argon, across TEXT, DDL, and NEOD**. Each model answers the same 20 questions over 15 scenarios and 22 legal passages, with three repetitions per condition. All observations, summaries, and the paper analysis are consolidated under [symbolic_tools/results/](symbolic_tools/results/README.md). The original five-model, 900-task manuscript snapshot is preserved under results provenance.

## Code map

| Component | Files |
|---|---|
| Source excerpts, questions, reference labels | [benchmark/](symbolic_tools/benchmark/) |
| Fixed legal rules and vocabulary | [law.py](symbolic_tools/encodings/law.py), [vocabulary.py](symbolic_tools/encodings/vocabulary.py) |
| Model instructions | [prompts.py](symbolic_tools/prompts.py) |
| Query validation and symbolic inference | [query.py](symbolic_tools/query.py), [engine.py](symbolic_tools/engine.py), [checker.py](symbolic_tools/checker.py) |
| Adaptive attempts and model calls | [attempts.py](symbolic_tools/attempts.py), [runner.py](symbolic_tools/runner.py), [client.py](symbolic_tools/client.py) |
| Planning, execution, release checks | [plan.py](symbolic_tools/plan.py), [launch.py](symbolic_tools/launch.py), [release.py](symbolic_tools/release.py) |
| Analysis | [six-model paper analysis](scripts/paper_analysis.py), [shared scoring](symbolic_tools/analysis/), [original five-model sensitivity](symbolic_tools/analysis/five_model_sensitivity.py) |
| Paper data and summaries | [results/](symbolic_tools/results/README.md) |
| Configuration, dependencies, tests | [configs/](symbolic_tools/configs/), [env/](symbolic_tools/env/), [tests/](symbolic_tools/tests/) |

## Results

| Measure | TEXT | DDL | NEOD |
|---|---:|---:|---:|
| Correct final answers | 290/360 | 348/360 | 333/360 |
| Final accuracy | 80.6% | 96.7% | 92.5% |
| Correct tool classifications | — | 333/360 | 216/360 |

Correct final answers by model, with **60 assigned tasks per model-condition**:

| Model | TEXT | DDL | NEOD |
|---|---:|---:|---:|
| GPT-6 Astra | 54/60 | 60/60 | 60/60 |
| Claude Opus 5.5 | 47/60 | 59/60 | 57/60 |
| DeepSeek V4.1 Flash 1017 | 49/60 | 57/60 | 55/60 |
| Kimi K3.1 Pro | 48/60 | 59/60 | 57/60 |
| GLM 5.3 | 44/60 | 56/60 | 47/60 |
| Gemini 4 Argon | 48/60 | 57/60 | 57/60 |

Gemini (`google/gemini-4-argon`) contributes 180 outcomes: 145 retained from November 16, 2026 through Google AI Studio and 35 collected on December 24, 2026 through Google Vertex. Its final accuracy is **80.0% TEXT, 95.0% DDL, and 95.0% NEOD**. One Gemini TEXT generation used its entire 16,384-token output budget without an answer and counts as unsuccessful. The collection dates, providers, original records, and recovery history are preserved in [results provenance](symbolic_tools/results/README.md).

The model constructs the situation and hypothesis for a fixed tool and then produces a final answer. It can override a tool label, so tool correctness and final correctness are measured separately. Up to three query submissions follow eligible execution errors; any valid E/C/N result terminates tool use.

## Install and verify

Run from the repository root. The study used Python 3.12.7.

```sh
python3.12 -m venv symbolic_tools/.venv
symbolic_tools/.venv/bin/python -m pip install -r symbolic_tools/env/requirements.lock.txt
symbolic_tools/.venv/bin/python -m pytest tests symbolic_tools/tests -q
symbolic_tools/.venv/bin/python -m symbolic_tools.launch
```

The full local suite passes **235 tests**, including the Gemini completion, analysis, and consolidation checks. The frozen publication evidence covers 210 core tests; historical V3 evidence recorded 315 tests including the archived prototype suite. The last command reports the frozen five-model replication plan (900 tasks) without API calls; the completed six-model results inventory contains 1,080 outcomes.

## Replicate the frozen five-model configuration

Set `OPENROUTER_API_KEY` in an ignored local `.env` file. The following makes paid requests; use a new run name:

```sh
symbolic_tools/.venv/bin/python -m symbolic_tools.launch \
  --execute --workers 2 --run-name replication \
  --release-evidence symbolic_tools/evidence/publication.json \
  --credential-file .env
```

The frozen publication configuration includes the original five models. Prompts, inference rules, solver semantics, provider settings for these models, and attempt policy are unchanged. The five-model planner creates a newly shuffled replication order; original observation order is preserved in the results inventory. Provider availability and pricing may change. Completing Gemini did not change this frozen replication configuration.

Fresh observations are written under `symbolic_tools/runs/replication/`. The launcher checks the publication snapshot, allows one active task per model, and prevents silent overwrites. It does not resume historical observations using the new release hash.

Gemini is included in the completed six-model data and analysis. Its completed recovery workflow is documented in [scripts/README.md](scripts/README.md); `scripts/complete_gemini.py` now reports its consolidated completion status without making API calls.

## Reproduce the paper analysis

With the supporting raw records available:

```sh
symbolic_tools/.venv/bin/python scripts/paper_analysis.py
```

This regenerates the paper's Sections 6–7 and Tables 4–7 for all six models, first checking that the original five-model results reproduce the manuscript at its reported precision. The inventory lists 1,080 tasks; each raw record retains its original collection hash. One Gemini TEXT task has no answer after token-budget exhaustion and remains unsuccessful in the assigned denominator.

The readable report is [paper_analysis.md](symbolic_tools/results/paper_analysis.md); machine-readable outputs are [analysis.json](symbolic_tools/results/analysis.json), [summary.json](symbolic_tools/results/summary.json), and the [CSV tables](symbolic_tools/results/tables/). The source manuscript is preserved locally at `symbolic_tools/results/provenance/source_paper.pdf`. Analysis requires no API access.

Raw records, recovery history, and excluded-run provenance remain Git-ignored until reviewed for distribution. A clone containing only code and aggregate summaries cannot reproduce measurements without that supporting data artifact. Preserve recovery history for the retry sensitivity analysis.

## Interpretation and provenance

All conditions receive the full natural-language corpus. Models never receive reference labels or prepared formal queries. The compact DDL-style and explicit-event NeoD representations are restricted implementations, not complete legal reasoning theories. Missing facts remain unknown; obligations do not establish actual occurrence. Z3 checks consistency and hypothesis alternatives relative to the encoded premises.

The benchmark informed development. Repetitions do not create independent legal problems; uncertainty resamples the 15 scenarios. Source-edition and annotation provenance remain unresolved, and exhaustive semantic auditing of model queries is unfinished. AI assistance was used in implementation, formalization, testing, review, analysis, and drafting. Technical tests and AI reviews do not constitute independent human legal validation. The workflow comparison also differs in prompt structure and model computation.

## Release evidence

[evidence/](symbolic_tools/evidence/) groups the publication manifest and its software-test log. Its gates record current tests and settings, not a new legal review or repeated benchmark. The package is intentionally distinct from V3: historical observations retain their original hashes, and the original task inventory is under results provenance. Historical development files and the original source archive are not included in this checkout.

Credentials and virtual environments must remain local.
