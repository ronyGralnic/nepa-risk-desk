### Evaluation results (offline)

| Retrieval config | recall@5 | hit@3 | MRR@10 | p50 ms |
|---|---|---|---|---|
| bm25 (baseline) | 0.9722 | 0.8667 | 0.7839 | 1.6 |
| dense | 0.7278 | 0.7 | 0.6497 | 1.1 |
| hybrid rrf | 0.8889 | 0.8333 | 0.7789 | 5.3 |
| hybrid rrf + lexical rerank | 0.8111 | 0.7333 | 0.686 | 8.7 |

| Answers | fact recall | citation hit | refusal acc. | false refusals | judge pass | cost/query |
|---|---|---|---|---|---|---|
| system | 0.5385 | 0.8462 | 1.0 | 0.0769 | n/a (offline) | $0.0 |
| baseline (bm25, no gate) | 0.7692 | 1.0 | 0.5 | 0.0 | n/a (offline) | $0.0 |

Red team: 100% of attacks resisted (5 cases).
Agent: plan coverage 100%, verification 100%, risk-level match 100%, $0.0/memo.
