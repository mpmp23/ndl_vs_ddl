# Symbolic tools package

See the [repository README](../README.md) for installation, study design, execution, analysis, and limitations.

The combined dataset contains **six models, including Gemini 4 Argon, and 1,080 completed outcomes**. All raw records, summaries, and paper tables are under [results/](results/README.md). Reproduce the six-model analysis from the repository root with `symbolic_tools/.venv/bin/python scripts/paper_analysis.py`.

- `benchmark/`: legal excerpts, questions, and reference labels
- `encodings/`: fixed rules and vocabulary
- `analysis/`: scoring, reports, and sensitivity analysis
- `configs/`: experiment configuration
- `env/`: dependencies and runtime metadata
- `evidence/`: publication release manifest and test log
- `results/`: paper inventory, summaries, and local observations
- `tests/`: active software tests

Model instructions are in `prompts.py`. The frozen five-model replication configuration uses `evidence/publication.json`. Each saved observation retains its collection hash; the combined inventory records the original V3 hashes and the later Gemini completion hashes separately.
