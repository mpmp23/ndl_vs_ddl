# Fixed Symbolic Tools for Legal Inference

This repository contains the five-model legal inference experiment reported in the paper: **900 tasks across TEXT, DDL, and NEOD**, using the same 22 legal passages and 20 questions. The inclusion of models completed by the manuscript cutoff was a post-hoc restriction.

## Code map

| Component | Files |
|---|---|
| Source excerpts, questions, reference labels | [benchmark/](symbolic_tools/benchmark/) |
| Fixed legal rules and vocabulary | [law.py](symbolic_tools/encodings/law.py), [vocabulary.py](symbolic_tools/encodings/vocabulary.py) |
| Model instructions | [prompts.py](symbolic_tools/prompts.py) |
| Query validation and symbolic inference | [query.py](symbolic_tools/query.py), [engine.py](symbolic_tools/engine.py), [checker.py](symbolic_tools/checker.py) |
| Adaptive attempts and model calls | [attempts.py](symbolic_tools/attempts.py), [runner.py](symbolic_tools/runner.py), [client.py](symbolic_tools/client.py) |
| Planning, execution, release checks | [plan.py](symbolic_tools/plan.py), [launch.py](symbolic_tools/launch.py), [release.py](symbolic_tools/release.py) |
| Analysis | [analysis/](symbolic_tools/analysis/), [five-model sensitivity](symbolic_tools/analysis/five_model_sensitivity.py) |
| Paper data and summaries | [results/](symbolic_tools/results/README.md) |
| Configuration, dependencies, tests | [configs/](symbolic_tools/configs/), [env/](symbolic_tools/env/), [tests/](symbolic_tools/tests/) |

## Results

| Measure | TEXT | DDL | NEOD |
|---|---:|---:|---:|
| Correct final answers | 242/300 | 291/300 | 276/300 |
| Final accuracy | 80.7% | 97.0% | 92.0% |
| Correct tool classifications | — | 276/300 | 174/300 |

The model constructs the situation and hypothesis for a fixed tool and then produces a final answer. It can override a tool label, so tool correctness and final correctness are measured separately. Up to three query submissions follow eligible execution errors; any valid E/C/N result terminates tool use.

## Install and verify

Run from the repository root. The study used Python 3.12.7.

```sh
python3.12 -m venv symbolic_tools/.venv
symbolic_tools/.venv/bin/python -m pip install -r symbolic_tools/env/requirements.lock.txt
symbolic_tools/.venv/bin/python -m pytest symbolic_tools/tests -q
symbolic_tools/.venv/bin/python -m symbolic_tools.launch
```

The last command reports the current 900-task inventory without API calls. The publication package passes 210 tests. Historical V3 evidence recorded 315 tests, including the now-archived prototype suite; these are different snapshots, not conflicting counts.

## Replicate with model access

Set `OPENROUTER_API_KEY` in an ignored local `.env` file. The following makes paid requests; use a new run name:

```sh
symbolic_tools/.venv/bin/python -m symbolic_tools.launch \
  --execute --workers 2 --run-name replication \
  --release-evidence symbolic_tools/evidence/publication.json \
  --credential-file .env
```

The publication configuration includes the five reported models. Prompts, inference rules, solver semantics, provider settings for these models, and attempt policy are unchanged. The five-model planner creates a newly shuffled replication order; original observation order is preserved in the paper inventory. Provider availability and pricing may change.

Fresh observations are written under `symbolic_tools/runs/replication/`. The launcher checks the publication snapshot, allows one active task per model, and prevents silent overwrites. It does not resume historical observations using the new release hash.

## Reproduce the paper analysis

With the supporting raw records available:

```sh
symbolic_tools/.venv/bin/python -m symbolic_tools.analysis.report \
  --plan symbolic_tools/results/task_inventory.json \
  --records symbolic_tools/results/records \
  --output symbolic_tools/results/summary.json

symbolic_tools/.venv/bin/python symbolic_tools/analysis/five_model_sensitivity.py
```

The inventory lists exactly 900 tasks. Original observations retain their V3 release hashes; no new observations were generated during cleanup. The checksum manifest verifies their bytes.

Raw records, recovery history, and excluded-run provenance remain Git-ignored until reviewed for distribution. A clone containing only code and aggregate summaries cannot reproduce measurements without that supporting data artifact. Preserve recovery history for the retry sensitivity analysis.

## Interpretation and provenance

All conditions receive the full natural-language corpus. Models never receive reference labels or prepared formal queries. The compact DDL-style and explicit-event NeoD representations are restricted implementations, not complete legal reasoning theories. Missing facts remain unknown; obligations do not establish actual occurrence. Z3 checks consistency and hypothesis alternatives relative to the encoded premises.

The benchmark informed development. Repetitions do not create independent legal problems; uncertainty resamples the 15 scenarios. Source-edition and annotation provenance remain unresolved, and exhaustive semantic auditing of model queries is unfinished. AI assistance was used in implementation, formalization, testing, review, analysis, and drafting. Technical tests and AI reviews do not constitute independent human legal validation. The workflow comparison also differs in prompt structure and model computation.

## Release evidence

[evidence/](symbolic_tools/evidence/) groups the publication manifest and its software-test log. Its gates record current tests and settings, not a new legal review or repeated benchmark. The package is intentionally distinct from V3: historical observations retain their original hashes, and the original task inventory is under results provenance. Historical development files and the original source archive are not included in this checkout.

Credentials and virtual environments must remain local.
