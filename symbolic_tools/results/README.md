# Combined six-model results

This is the canonical location for all **1,080 completed task outcomes**: six
models, three conditions, 20 questions, and three repetitions. Each condition has
360 assigned tasks; each model-condition has 60. One Gemini TEXT task exhausted
its output-token budget without an answer and remains unsuccessful.

| Path | Contents |
|---|---|
| `records/` | All 1,080 original task JSON files, unchanged byte for byte |
| `task_inventory.json` | All assigned jobs in original order and their collection bundle hashes |
| `record_checksums.json` | Checksums of all 1,080 raw records |
| `paper_analysis.md` | Updated Sections 7.1–7.6 and Tables 4–7 using the paper's methods |
| `analysis.json` | Pooled metrics, comparisons, bootstrap intervals, scenario robustness, and retry sensitivity |
| `summary.json` | Per-model scores, confusion matrices, tool-prefix metrics, resources, and paired intervals |
| `tables/` | CSV versions of Tables 4–7, label errors, and pooled scores |
| `recovery_history/` | Original campaign and Gemini recovery observations, excluded from primary call totals |
| `provenance/five_model/` | Original 900-task inventory, summaries, checksums, and documentation |
| `provenance/gemini_completion/` | Original Gemini manifests, diagnostics, and intermediate summaries |
| `provenance/source_paper.pdf` | The unchanged manuscript whose analyses are reproduced |
| `provenance/consolidation_manifest.json` | Checksummed move journal and consolidation verification |

From the repository root, regenerate all current reports offline:

```sh
symbolic_tools/.venv/bin/python scripts/paper_analysis.py
```

The script reads only `records/` and `task_inventory.json` for canonical
observations. It joins reference labels from `../benchmark/gold_labels.csv` by
`query_id`, verifies record checksums, reproduces the original five-model paper
numbers, then applies the same analysis to all six models. The bootstrap retains
2,000 draws, seed 20261116, and 15 scenario clusters. The CSV files are written to
`tables/` and summaries to this directory.

For custom analysis, each task is identified by `job.run_id`; questions, models,
conditions, and repetitions are in `job`. Final answers are in `final_answer`.
Missing or invalid answers remain unsuccessful in the assigned denominator.
Use the one canonical record per assigned task; archived retry files are
provenance for sensitivity analysis.

The legacy `bundle_sha256` inventory field identifies the original V3 campaign
for compatibility. `record_bundle_sha256` is authoritative for each task, including
the 35 later Gemini outcomes. All raw records retain their original hashes.

Gemini 4 Argon (`google/gemini-4-argon`) contributes 180 outcomes: 145 from
November 16, 2026 through Google AI Studio and 35 collected on December 24, 2026
through Google Vertex. It returned 179 valid answers and one token-limit
no-answer. Final-answer accuracy is 48/60 (80.0%) for TEXT and 57/60 (95.0%) for
both DDL and NEOD, retaining the no-answer in the TEXT denominator. The original
five-model snapshot and Gemini collection metadata are archived under
`provenance/`; the current analysis uses the combined dataset in this directory.

Raw observations, recovery history, and provenance remain Git-ignored. Back up
this entire directory along with the repository's benchmark and code; a clone
containing only summaries cannot reproduce the measurements.
