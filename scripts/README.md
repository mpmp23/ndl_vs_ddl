# Results and analysis

All six models share one canonical location: `symbolic_tools/results/`.

## Reproduce the paper analysis offline

```sh
symbolic_tools/.venv/bin/python scripts/paper_analysis.py
```

This reads all 1,080 observations from `results/records/`, verifies their checksums,
reproduces the original five-model paper numbers, and applies the same Sections
6-7 and Tables 4-7 analyses to all six models. Outputs are:

- `results/paper_analysis.md`: readable report
- `results/analysis.json`: pooled paper analysis and sensitivity results
- `results/summary.json`: per-model metrics, tool traces, and resource summaries
- `results/tables/*.csv`: Tables 4-7, label errors, and pooled scores

The source paper is preserved at `results/provenance/source_paper.pdf`. Supply
`--paper /path/to/original.pdf` to use another local copy of the same manuscript.
The source PDF, input manifests, and script hashes are recorded in the analysis.

The paper's bootstrap retains 2,000 draws, seed 20261116, and 15 scenario
clusters. Initial-missing-text sensitivity deduplicates recovery records by
assigned task ID. Resource totals exclude archived retries and include the
canonical no-answer generation's measured usage once. Original labels and
observations remain unchanged.

## Completed Gemini collection

Gemini has 180 collected outcomes, including one token-limit no-answer.
`scripts/complete_gemini.py` now reports the consolidated completion status
without network access, including when old execution flags are supplied.
Use `paper_analysis.py` to regenerate the current reports.

Earlier Gemini manifests, intermediate summaries, diagnostics, and the recovery
workflow documentation are under `results/provenance/gemini_completion/`.
Original five-model snapshots are under `results/provenance/five_model/`.
Recovery history is under `results/recovery_history/`.

## Consolidation and verification

`scripts/consolidate_results.py` moved the completed campaign into its shared
location. Its checksummed journal is `results/provenance/consolidation_manifest.json`.
Rerunning it verifies all 1,080 observation checksums and the canonical inventory;
it can also resume an interrupted move. Raw record bytes are never edited.

Run checks sequentially to avoid contention with solver timeouts:

```sh
symbolic_tools/.venv/bin/python -m pytest tests symbolic_tools/tests -q
```

Raw observations and provenance are Git-ignored. Preserve the entire results
directory, benchmark, and code when backing up or transferring the analysis.
