# InfiniTune — Master Benchmark Verification & Evaluation Ledger

> Every value below is read from a summary file on disk. A row with no measurement says so and carries
> no number. `UNVERIFIED` means a value exists but has no provenance, so it cannot count as PASS.

## 1. Executive Summary Table

| Metric ID | Specification Title | Target Threshold | Measured Value | Verification Status |
|---|---|---|---|---|
| **SDE-1** | Adapter propagation over Kafka (p95) | `< 8.0` | *none* | NOT RUN |
| **SDE-2_swap** | In-memory adapter swap, write-lock hold (p50) | `<= 140.0` | *none* | NOT RUN |
| **SDE-2_cold_start** | Cold-start delay eliminated | `>= 50.0` | *none* | NOT RUN |
| **SDE-3** | Corrupted states after fault injection | `== 0` | *none* | NOT RUN |
| **SDE-4_eval_speed** | Batched qualitative evaluation time reduction | `>= 0.85` | *none* | NOT RUN |
| **SDE-4_audit** | Offline checkpoint audit latency (p95) | `<= 30.0` | *none* | NOT RUN |
| **SDE-5** | Request failures under fault injection | `== 0` | *none* | NOT RUN |
| **SDE-6** | Spam recall of the stream filter | `>= 0.99` | *none* | NOT RUN |
| **DS-1** | Final accuracy of scored checkpoints | `>= 0.82` | *none* | NOT RUN |
| **DS-2_coverage** | E2E slot coverage | `>= 0.85` | *none* | NOT RUN |
| **DS-2_inversion** | Family-friendly inversion rate | `<= 0.025` | *none* | NOT RUN |
| **DS-3_mcc** | Matthews correlation coefficient (off-format counted as errors) | `>= 0.68` | `0.8115` | **PASS** |
| **DS-3_aauc** | Normalised area under the accuracy curve (checkpoints scored) | `>= 0.78` | `0.7285` | FAIL |
| **DS-5** | ADWIN detection delay on real predictions | `<= 100` | *none* | NOT RUN |

---

## 2. Detailed Benchmark Audit & Metric Alignment

### Specification SDE-1: Adapter propagation over Kafka (p95)
- **Verification Status:** `NOT RUN`
- **Target Threshold:** `< 8.0`
- **Empirical Value:** `None`
- **Artifact Source:** `N/A`
- **Reason:** no summary.json for suite 'propagation'

### Specification SDE-2_swap: In-memory adapter swap, write-lock hold (p50)
- **Verification Status:** `NOT RUN`
- **Target Threshold:** `<= 140.0`
- **Empirical Value:** `None`
- **Artifact Source:** `N/A`
- **Reason:** no summary.json for suite 'swap_stress'

### Specification SDE-2_cold_start: Cold-start delay eliminated
- **Verification Status:** `NOT RUN`
- **Target Threshold:** `>= 50.0`
- **Empirical Value:** `None`
- **Artifact Source:** `N/A`
- **Reason:** no summary.json for suite 'cold_start'

### Specification SDE-3: Corrupted states after fault injection
- **Verification Status:** `NOT RUN`
- **Target Threshold:** `== 0`
- **Empirical Value:** `None`
- **Artifact Source:** `N/A`
- **Reason:** no summary.json for suite 'fault_injection'

### Specification SDE-4_eval_speed: Batched qualitative evaluation time reduction
- **Verification Status:** `NOT RUN`
- **Target Threshold:** `>= 0.85`
- **Empirical Value:** `None`
- **Artifact Source:** `N/A`
- **Reason:** no summary.json for suite 'eval_speed'

### Specification SDE-4_audit: Offline checkpoint audit latency (p95)
- **Verification Status:** `NOT RUN`
- **Target Threshold:** `<= 30.0`
- **Empirical Value:** `None`
- **Artifact Source:** `N/A`
- **Reason:** no summary.json for suite 'eval_watch'

### Specification SDE-5: Request failures under fault injection
- **Verification Status:** `NOT RUN`
- **Target Threshold:** `== 0`
- **Empirical Value:** `None`
- **Artifact Source:** `N/A`
- **Reason:** no summary.json for suite 'fault_injection'

### Specification SDE-6: Spam recall of the stream filter
- **Verification Status:** `NOT RUN`
- **Target Threshold:** `>= 0.99`
- **Empirical Value:** `None`
- **Artifact Source:** `N/A`
- **Reason:** no summary.json for suite 'filter_benchmark'

### Specification DS-1: Final accuracy of scored checkpoints
- **Verification Status:** `NOT RUN`
- **Target Threshold:** `>= 0.82`
- **Empirical Value:** `None`
- **Artifact Source:** `N/A`
- **Reason:** no summary.json for suite 'streaming_quality'

### Specification DS-2_coverage: E2E slot coverage
- **Verification Status:** `NOT RUN`
- **Target Threshold:** `>= 0.85`
- **Empirical Value:** `None`
- **Artifact Source:** `N/A`
- **Reason:** no summary.json for suite 'e2e_facts'

### Specification DS-2_inversion: Family-friendly inversion rate
- **Verification Status:** `NOT RUN`
- **Target Threshold:** `<= 0.025`
- **Empirical Value:** `None`
- **Artifact Source:** `N/A`
- **Reason:** no summary.json for suite 'e2e_facts'

### Specification DS-3_mcc: Matthews correlation coefficient (off-format counted as errors)
- **Verification Status:** `PASS`
- **Target Threshold:** `>= 0.68`
- **Empirical Value:** `0.8115`
- **Artifact Source:** `C:\Users\rohan\Documents\Projects\Infinitune-Realtime-LLM-Fine-Tuning-Framework\reports\rescore\summary.json`
- **Measured:** Matthews correlation coefficient (off-format counted as errors): 0.8115, 95% interval [0.794, 0.8299], n=4000, code 1b9355180f

### Specification DS-3_aauc: Normalised area under the accuracy curve (checkpoints scored)
- **Verification Status:** `FAIL`
- **Target Threshold:** `>= 0.78`
- **Empirical Value:** `0.7285`
- **Artifact Source:** `C:\Users\rohan\Documents\Projects\Infinitune-Realtime-LLM-Fine-Tuning-Framework\reports\rescore\summary.json`
- **Measured:** Normalised area under the accuracy curve (checkpoints scored): 0.7285, n=3, code 1b9355180f

### Specification DS-5: ADWIN detection delay on real predictions
- **Verification Status:** `NOT RUN`
- **Target Threshold:** `<= 100`
- **Empirical Value:** `None`
- **Artifact Source:** `N/A`
- **Reason:** no summary.json for suite 'continual'
