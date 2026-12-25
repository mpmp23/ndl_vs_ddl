# Six-model update using the paper's analysis

Same analyses as Sections 6-7 and Tables 4-7; 1,080 assigned outcomes, 360 per condition, 60 per model-condition. The original five-model analysis was reproduced before adding Gemini. One Gemini TEXT task exhausted its output-token budget without an answer and remains unsuccessful in the denominator.

## 7.1 Final-answer accuracy

| Condition | Correct / assigned | Accuracy | Pooled macro-F1 | Correct tool labels |
| --- | --- | --- | --- | --- |
| TEXT | 290/360 | 80.6% | 0.768 | — |
| DDL | 348/360 | 96.7% | 0.969 | 333/360 |
| NEOD | 333/360 | 92.5% | 0.928 | 216/360 |

### Table 4. Correct final answers and paired differences

| Model | TEXT | DDL | NeoD | DDL−TEXT (pp) | NeoD−TEXT (pp) | NeoD−DDL (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6 Astra | 54 | 60 | 60 | +10.0 | +10.0 | +0.0 |
| Claude Opus 5.5 | 47 | 59 | 57 | +20.0 | +16.7 | -3.3 |
| DeepSeek V4.1 Flash 1017 | 49 | 57 | 55 | +13.3 | +10.0 | -3.3 |
| Kimi K3.1 Pro | 48 | 59 | 57 | +18.3 | +15.0 | -3.3 |
| GLM 5.3 | 44 | 56 | 47 | +20.0 | +5.0 | -15.0 |
| Gemini 4 Argon | 48 | 57 | 57 | +15.0 | +15.0 | +0.0 |

## 7.2 Tool execution and repair

DDL: valid classifications after submissions 1/2/3: 305/360/360 out of 360; correct classifications: 282/333/333.
NEOD: valid classifications after submissions 1/2/3: 288/357/360 out of 360; correct classifications: 177/215/216.

### Table 5. Cumulative tool coverage and correct classifications (60 tasks per row)

| Model | Tool | Valid k=1 | Valid k=2 | Valid k=3 | Correct k=1 | Correct k=2 | Correct k=3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GPT-6 Astra | DDL | 49 | 60 | 60 | 47 | 57 | 57 |
| GPT-6 Astra | NEOD | 60 | 60 | 60 | 52 | 52 | 52 |
| Claude Opus 5.5 | DDL | 60 | 60 | 60 | 56 | 56 | 56 |
| Claude Opus 5.5 | NEOD | 59 | 60 | 60 | 41 | 42 | 42 |
| DeepSeek V4.1 Flash 1017 | DDL | 60 | 60 | 60 | 54 | 54 | 54 |
| DeepSeek V4.1 Flash 1017 | NEOD | 47 | 60 | 60 | 17 | 24 | 24 |
| Kimi K3.1 Pro | DDL | 59 | 60 | 60 | 55 | 56 | 56 |
| Kimi K3.1 Pro | NEOD | 48 | 57 | 60 | 23 | 25 | 26 |
| GLM 5.3 | DDL | 58 | 60 | 60 | 52 | 53 | 53 |
| GLM 5.3 | NEOD | 56 | 60 | 60 | 29 | 30 | 30 |
| Gemini 4 Argon | DDL | 19 | 60 | 60 | 18 | 57 | 57 |
| Gemini 4 Argon | NEOD | 18 | 60 | 60 | 15 | 42 | 42 |

These are cumulative prefixes of one adaptive policy. Final answers are generated once after tool use; no final-answer accuracies are inferred for earlier stopping points.

## 7.3 When models disagree with the tool

### Table 6. Tool versus final-answer correctness (360 tasks per tool)

| Tool | Tool correct / final correct | Tool correct / final wrong | Tool wrong / final correct | Both wrong | No tool label |
| --- | --- | --- | --- | --- | --- |
| DDL | 328 | 5 | 20 | 7 | 0 |
| NEOD | 210 | 6 | 123 | 21 | 0 |

Invalid final answers count as wrong. A correct final answer following a wrong tool result does not by itself establish faithful symbolic reasoning.

| Tool | Harmful substantive overrides | Correct tool / invalid final |
| --- | --- | --- |
| DDL | 3 | 2 |
| NEOD | 4 | 2 |

## 7.4 Error concentration by label

| Condition | Gold label | Total | Predicted E | Predicted C | Predicted N | Failure |
| --- | --- | --- | --- | --- | --- | --- |
| TEXT | Entailment | 126 | 125 | 0 | 0 | 1 |
| TEXT | Contradiction | 126 | 0 | 126 | 0 | 0 |
| TEXT | NotMentioned | 108 | 7 | 61 | 39 | 1 |
| DDL | Entailment | 126 | 119 | 0 | 7 | 0 |
| DDL | Contradiction | 126 | 0 | 124 | 0 | 2 |
| DDL | NotMentioned | 108 | 0 | 3 | 105 | 0 |
| NEOD | Entailment | 126 | 111 | 0 | 15 | 0 |
| NEOD | Contradiction | 126 | 0 | 118 | 5 | 3 |
| NEOD | NotMentioned | 108 | 0 | 4 | 104 | 0 |

## 7.5 Uncertainty and robustness

Paired scenario-cluster bootstrap: 2,000 resamples, seed 20261116, 15 scenario clusters. Each sampled scenario retains all associated questions, six models, repetitions, and conditions.

| Contrast | Difference (pp) | Exploratory 95% interval (pp) | Leave-one-scenario-out range (pp) |
| --- | --- | --- | --- |
| DDL-TEXT | +16.1 | +1.2 to +36.3 | +12.0 to +19.8 |
| NEOD-TEXT | +11.9 | -4.1 to +33.0 | +7.9 to +16.4 |
| DDL-NEOD | +4.2 | +2.0 to +6.5 | +3.4 to +4.6 |

The NEOD−TEXT interval includes zero. Removing any one scenario preserves the positive direction of all three pooled contrasts. These are exploratory within-corpus descriptions, with the same scope as the original paper.

### Archived initial missing-text sensitivity

Count each task with an archived initial missing_text_content failure as unsuccessful, retaining the assigned denominator and one observation per task.

| Model | Condition | Affected tasks | Canonical correct | Sensitivity correct / assigned | Sensitivity accuracy |
| --- | --- | --- | --- | --- | --- |
| pooled | TEXT | 2 | 290 | 290/360 | 80.6% |
| pooled | DDL | 0 | 348 | 348/360 | 96.7% |
| pooled | NEOD | 3 | 333 | 331/360 | 91.9% |
| deepseek | NEOD | 1 | 55 | 54/60 | 90.0% |
| gemini | TEXT | 2 | 48 | 48/60 | 80.0% |
| gemini | NEOD | 2 | 57 | 56/60 | 93.3% |

Affected task IDs: `deepseek__NEOD__Q011__r3`, `gemini__NEOD__Q012__r1`, `gemini__NEOD__Q020__r1`, `gemini__TEXT__Q003__r3`, `gemini__TEXT__Q004__r3`.

Duplicated archive copies are deduplicated by task ID. Already-unsuccessful canonical outcomes remain unsuccessful; no task is counted twice.

## 7.6 Resource use

### Table 7. Recorded evaluated model calls and known charges

| Condition | Invalid final outputs | Model calls | Known cost (USD) | Summed call seconds | Generation failures | Unpriced saved calls |
| --- | --- | --- | --- | --- | --- | --- |
| TEXT | 1 | 360 | $5.2442 | 3276.3 | 1 | 0 |
| DDL | 2 | 775 | $25.3035 | 7757.3 | 0 | 0 |
| NEOD | 3 | 795 | $34.3690 | 15636.4 | 0 | 0 |

NEOD's recorded evaluated cost is 35.8% higher than DDL's.

All conditions have 360 assigned and 360 finished task records. TEXT includes one known token-limit no-answer generation; its saved usage is counted once even though no assistant answer turn was saved. Invalid final outputs and no-answer generations are reported separately. Development activity and archived retries are excluded, following the paper. Some archived charges remain unknown. Summed call durations are not wall-clock campaign times, and conditions are not compute-matched.

## Collection provenance and unchanged limitations

Gemini has 145 retained historical outcomes from November 16, 2026 and 35 completion outcomes from December 24, 2026. The historical provider was google-ai-studio; the completion provider was google-vertex. Generation settings remain high reasoning effort and 16,384 maximum output tokens. Provider/date differences must be disclosed. The frozen labels and queries are unchanged. Exhaustive semantic auditing remains future work, as in the supplied paper. The bootstrap describes this development-exposed corpus, not a random population of legal documents or models.
