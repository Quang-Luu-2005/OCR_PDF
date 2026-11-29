# RAG evaluation: baseline vs proposed (complete)

Expected questions per arm: 120. Rows: baseline 120, proposed 120.

Unparseable judge outputs (NaN cells): baseline 3, proposed 1. Each metric is reported with its own n; paired differences use questions where both arms have a value.

| Metric | Baseline mean (n) | Proposed mean (n) | Paired n | Diff (P−B) | 95% CI |
|---|---|---|---|---|---|
| context_recall | 0.528 (120) | 0.398 (119) | 119 | -0.126 | [-0.220; -0.034] |
| answer_correctness | 0.557 (120) | 0.454 (120) | 120 | -0.103 | [-0.156; -0.050] |
| faithfulness | 0.631 (117) | 0.591 (120) | 117 | -0.050 | [-0.128; +0.025] |
| answer_relevancy | 0.617 (120) | 0.473 (120) | 120 | -0.144 | [-0.211; -0.080] |
