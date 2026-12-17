# Crash-safe Kafka resume: real-broker smoke (2026-12-17, cloud container, CPU)

`python scripts/kafka_resume_smoke.py --workdir /tmp/kafka_resume` on a single-node KRaft broker (Kafka 3.9.0), a tiny hermetic GPT-2
(2 layers, 32 dims) and 192 synthetic records (24 optimizer steps of 8). The real `trainer.py` ran as its own process, was killed with
SIGKILL once its run state reached step 8, and a new process restarted it with `training.resume: true`.

All five checks passed (`resume_smoke.json`):

| Check | Result |
|---|---|
| R1 killed mid-run (after the step-8 state, before the end of the stream) | pass |
| R2 every record read exactly once in total (192 seen = 192 produced) | pass |
| R3 final adapter bit-identical to an uninterrupted run over the same topic | pass |
| R4 last saved offset = last training record | pass |
| R5 two-partition topic: 192 seen, offsets at the end | pass |

What this shows: the resume mechanics (run state with per-partition offsets, seek on restart, refusal when offsets are missing,
owned by another consumer, or deleted by retention). It says nothing about speed or model quality, and nothing has run on a GPU.
Kept out of `reports/` because the results dashboard scans that folder.
