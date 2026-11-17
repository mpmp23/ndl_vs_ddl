# Paper results

This directory describes the five-model analysis used in the paper: 900 tasks, 300 per condition, and 60 per model-condition. Only models completed at the manuscript cutoff are included; this restriction was adopted post hoc.

| Path | Contents |
|---|---|
| `task_inventory.json` | Exactly 900 assigned paper tasks, preserving their original order and frozen release hash |
| `summary.json` | Regenerated accuracy, confusion matrices, tool-attempt metrics, costs, and per-model paired intervals |
| `record_checksums.json` | SHA-256 of each of the 900 canonical task records |
| `records/` | Canonical observations, unchanged from the original campaign |
| `recovery_history/` | Archived failed/interrupted requests and recovery manifests |
| `provenance/original_task_inventory.json` | Original 1,080-task campaign inventory |
| `provenance/excluded_records/` | Observations outside the five-model paper |

`records/`, `recovery_history/`, and `provenance/` remain ignored by Git. Their presence locally does not mean they are publicly distributed. Review raw model/provider content before publishing the supporting records as a separate data artifact; distribute the recovery history needed for retry sensitivity as well. Checksums and summary statistics alone cannot reproduce a result without its observations.

From the repository root, with those records available:

```sh
symbolic_tools/.venv/bin/python -m symbolic_tools.analysis.report \
  --plan symbolic_tools/results/task_inventory.json \
  --records symbolic_tools/results/records \
  --output symbolic_tools/results/summary.json

symbolic_tools/.venv/bin/python symbolic_tools/analysis/five_model_sensitivity.py
```

The second command reports pooled scenario-cluster intervals, leave-one-scenario-out differences, and archived-missing-text sensitivity. All published condition totals were verified against the original paper: TEXT 242/300, DDL 291/300, and NEOD 276/300 correct final answers.

During migration, task identities, completion, release hashes, and checksums were verified before and after moving files. Development utilities are not included in this checkout. Original observations remain unchanged. Publication code now has a separate release manifest, while these observations retain their historical V3 hashes. Do not resume the old `main_v3` campaign; paid replication uses a new run name and the publication release.
