# GSM8K scorer against the standard harness (incomplete)

Model Qwen/Qwen2.5-0.5B, 4-shot, greedy, up to 256 new tokens, 1319 test problems.

## The project's outputs, scored four ways (all test problems)

| scoring rule | accuracy | 95% CI |
|---|---|---|
| the project's scorer | 0.368 | [0.342, 0.394] |
| harness rule: strict-match (re-implemented) | 0.362 | [0.336, 0.388] |
| harness rule: flexible-extract (re-implemented) | 0.368 | [0.343, 0.395] |
| oracle: gold number appears anywhere | 0.446 | [0.419, 0.473] |

Outputs with a '####' answer marker: 90.8%. Hit the token limit: 31.0%. Empty: 0.0%.

On the 300-problem subset the earlier runs used: project scorer 0.343 (the ledger's 4-shot base: see reports/RESULTS.md).

## lm-evaluation-harness

| rule | accuracy | stderr |
|---|---|---|
| strict-match | 0.345 | 0.013 |
| flexible-extract | 0.354 | 0.013 |

n = 1319, num_fewshot = 4, lm_eval 0.4.13.

## Verdict

Project scorer 36.8% against lm-evaluation-harness flexible-extract 35.4%: gap +1.4 points; pass rule (within 3.0 points): **PASS**.

Published figure for context: 41.6 (Qwen2.5 Technical Report (arXiv 2412.15115), Table 5, GSM8K, base model, 4-shot).
