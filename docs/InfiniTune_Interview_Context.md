# InfiniTune: technical and historical context for interview stories

Audit date: **2026-11-25, America/Los_Angeles**. Prepared for Rohan Sharma.

**[Recorded] Scope.** Repository root: `C:\Users\rohan\Documents\Projects\Infinitune-Realtime-LLM-Fine-Tuning-Framework`. Checked-out branch: `rl-changes-rs`, HEAD `1b9355180f927a1d8c100c3f1f9bdb44315a8223` (2026-10-15, Rohan Sharma). All remote branch tips returned by `git ls-remote --heads origin` matched the available remote-tracking tips on the audit date; no remote tags were returned. The repository is not shallow. There are **118 distinct commits across all refs**, **112 reachable from HEAD**, and **444 unique historical source/document text blobs**, plus **11 historical notebook blobs**, in the historical search corpus. The complete commit/author/date inventory is included below. This is a technical reading and targeted verification, not a rerun of every historical experiment or an inspection of unavailable private discussions.

**[Recorded] Additional sources supplied by the user.** The course preproposal and status report live outside Git, under `C:\Users\rohan\Documents\USC\Courses\CSCI-566 DL\Project`. The supplied final report is byte-identical to the repository's final-report PDF. All three documents were extracted and read; the proposal page, status-report architecture page, and final-report contribution page were also rendered for visual verification. Their provenance is in the source register below. The pre-existing untracked RL plan and agent-written RL report were inspected as proposals, not executed project results.

**Evidence labels used throughout:**

- **[Recorded]**: a document, commit, log, artifact, or verification performed in this audit records the statement. A recorded claim can still be wrong; disagreement is stated explicitly.
- **[Inferred from code]**: conclusion from control flow, tensor operations, configurations, or mathematical consequences of the implementation. It is not a claim that an incident was observed.
- **[Estimated]**: capacity estimate, cost model, recommendation, or hypothetical design. Assumptions are stated; it is not a measured project result.

**[Inferred from code] Main interview boundary.** A defensible story is a decoupled streaming-LoRA prototype, its response-masked training/evaluation work, and subsequent integrity/concurrency hardening. The evidence does **not** establish the supplied narrative of observed garbled answers every few hundred requests followed by lock-acquisition logs. There is, however, a real intermediate **two-different-locks race** in Git, an original **partial-snapshot publication hazard**, and a reproducible **mid-copy exception hazard**. These are different failures (§§8–15).

**[Recorded] Reading convention.** Unless a historical SHA is stated, code references mean HEAD above. A short SHA links to its full commit; the history inventory supplies its exact author timestamp and author. Local file links resolve to absolute paths. PDF page/section references identify passages within the linked source. An external lookup is explicitly marked **looked up 2026-11-25**; report citations are not silently treated as independently verified literature.

## 1. Why the project exists: problem, audience, and meaning of continuous fine-tuning

**[Recorded] Original proposal.** The [course preproposal][proposal], p.1 §§1–3, calls the problem “temporal degradation”: static deployed weights become stale, while repeated updates can overwrite previous capabilities. It proposes event-driven ingestion through Kafka, parameter-efficient training, and independent ingestion/training/inference services. The named example is **finance**, where periodic batch updates can be too slow. Intended beneficiaries are operators/researchers needing frequent adaptation on constrained hardware; the proposal targets consumer hardware and a single high-tier GPU, not an already demonstrated large GPU cluster.

**[Recorded] Important original safety decision.** Preproposal §2.3 explicitly proposes a mechanism that **“pauses the inference cycle briefly to ensure parameter consistency.”** Brief serving pauses were part of the original design intent. “No restart” should not become “no request ever waits.” The proposal initially names **QLoRA**, but the implemented/current training path is ordinary LoRA; see §4.

**[Recorded] Status and final reports.** The [status report][status], p.1 §1, describes three independently executing Kafka-connected components and says the inference lock serializes **all** weight writes and inference reads. The [final report][final], pp.1–3 §§1,3,4, identifies three operational burdens: static data, offline retraining cost, and inference isolation/deployment coordination. Its contribution is integration of streaming ingestion, adapter training, live update distribution, and longitudinal evaluation. Its novelty assertion is an author claim, not evidence of being the first online-learning or LoRA-serving system.

**[Inferred from code] What “continuous” actually means here.** `producer.generate_training_examples` loads a bounded Hugging Face dataset, optionally shuffles it, standardizes rows as input/target pairs, filters them, and sends them to Kafka. `trainer.train_model` incrementally builds micro-batches, performs gradient accumulation, updates an adapter, and periodically exports a **complete current adapter snapshot**. The inference consumer assembles a version, the applier copies it into a separate serving model, and HTTP requests use that version. Evaluation runs inline or from saved checkpoints. This is incremental supervised learning from a transport stream; it is not per-request learning, token-by-token deployment, autonomous labeling of raw user traffic, or proof of general lifelong learning. [Producer][producer] lines 51–104; [trainer][trainer] lines 694–1400; [inference][inference] lines 218–548.

**[Inferred from code] Boundaries of the main results.** The original [Colab notebook][notebook] explicitly replaces Kafka with an in-process dataset iterator. The saved IMDb/E2E checkpoints record `/content/...` configuration paths. The strongest interpretation is that these quality experiments used the notebook's single-pass loop; a complete contemporaneous execution manifest tying those checkpoints to Kafka is missing. A separate eight-record Kafka smoke run does exercise producer → trainer → export → consumer → swap → visible version, but does not establish the 82.65% quality result over Kafka (§§5–6,15).

**[Recorded] Recorded alternative.** Preproposal §5 says that, if gradient updates prove unstable, the project could pivot to **stream-to-knowledge-graph construction / dynamic RAG**. No completed pivot is recorded. **[Estimated] Cost/tradeoff:** RAG avoids updating model weights for changing facts and improves source traceability, but requires retrieval/index infrastructure and does not directly teach a new response format, style, or classification boundary. Streaming SFT requires labeled targets, update validation, and retention checks; freshness of facts alone does not justify it.

## 2. Related work and comparable systems

### Work actually cited in the course reports

**[Recorded] The following are report-attributed descriptions, not claims that InfiniTune implemented those methods.** Sources: [status][status] §§2,4 and references, pp.1–5; [final][final] §2 and references, pp.2,9. The preproposal contains no bibliography.

| Work cited in the reports | What the report uses it for | How InfiniTune differs / evidentiary limit |
|---|---|---|
| LoRA — Hu et al. (2022) | Train low-rank matrices while freezing the base model | InfiniTune uses PEFT's implementation and adds ingestion, training orchestration, publication, serving, and evaluation. It does not invent LoRA. |
| QLoRA — Dettmers et al. (2023) | Quantized base weights reduce fine-tuning memory | The proposal and status say QLoRA, but current model construction has no 4-bit quantization configuration. FP16/BF16 loading is not QLoRA. |
| PEFT survey — Han et al. (2024) | Places adapters, prompts, and sparse adaptation in context | A survey, not an implemented competitor; no systematic PEFT-method comparison is retained. |
| MixLoRA — Li et al. (2024b), final report | Mixtures of LoRA experts for multiple tasks | InfiniTune's normal server exposes one live adapter state, not a mixture-of-experts router or concurrent per-tenant adapters. |
| Online-learning survey — Hoi et al. (2018), final report | Incremental learning from streams | The project provides an engineering loop; it does not establish online regret bounds or prequential performance. |
| Continual-learning surveys — De Lange et al. (2021), Lesort et al. (2020), Shi et al. (2024), Wang et al. (2024), Chen et al. | Forgetting, adaptation/retention tradeoffs, evaluation | Main course results measure within-task changes. They do not establish multi-task catastrophic-forgetting prevention. The status and final reports cite different Chen entries/years. |
| Gradient Episodic Memory — Lopez-Paz & Ranzato (2017) | Retention/replay and transfer metrics | The production trainer does not implement GEM constraints. A later reservoir helper/continual benchmark is different from GEM. |
| Online-LoRA — Wei et al. | Online adapter adaptation | Bibliographic wording differs between status and final reports; independent clarification follows below. InfiniTune does not implement its algorithm. |
| Kafka — Kreps / Kreps, Narkhede & Rao (2011) | Durable asynchronous log, buffering, independently consuming services | Kafka is a dependency. Stable keys alone do not implement deduplication, compaction, exactly-once optimizer updates, or replica broadcast. |
| QAFactEval — Fabbri et al. (2022), status report | QA-based factual consistency for generated summaries | `_QAFactEvalScorer` is a simplified QA/token-overlap proxy; do not present it as a reproduction of the paper's whole pipeline. |
| LLM-as-judge surveys — Li et al. (2024), Gu et al. (2024); Prometheus 2 — Kim et al. (2024) | Rubrics, direct/pairwise scoring, biases of automated judges | Status §4 proposes a limited pilot; final §8 leaves structured human/judge assessment as future work. No completed human agreement study or judge-model benchmark was found. |
| Selene 1 Mini — Atla AI (2025); Flow-Judge v0.1 — Flow AI (2024), status report | Candidate small open judge models | Candidate options, not evidence they ran. |
| Luo et al. (2023), status references | Empirical catastrophic forgetting in LLM fine-tuning | Motivation, not a result reproduced by this project. |
| Brown et al. (2020), Vaswani et al., Lazaridou et al. (2021), final report | Foundation-model/static-language-model context | Background. The final bibliography labels the Transformer paper 2023; do not repeat that as its original publication year. |

**[Recorded] Bibliographic quality caveat.** Some status citations print only “et al.”, and its Wang entry combines a 2024 label with an arXiv identifier beginning `2602`. The final report's Online-LoRA entry is incomplete. These are reasons to consult originals, not to infer missing claims or use the reports as a verified literature database.

**[Recorded — looked up 2026-11-25] Online-LoRA clarification.** The primary paper is *Online-LoRA: Task-free Online Continual Learning via Low Rank Adaptation*, Xiwen Wei, Guihong Li, Radu Marculescu, arXiv November 2024; the authors' repository identifies WACV 2025. It adapts pretrained **Vision Transformers** in task-free online continual learning. It is not itself the same problem as Kafka-distributed autoregressive-LLM serving. [Paper](https://arxiv.org/abs/2411.05663), [authors' implementation](https://github.com/christina200/online-lora-official).

### Similar systems independently looked up for this document

**[Recorded — looked up 2026-11-25] These systems already address important parts of the space.** The four serving systems below are not cited in the course reports as evaluated baselines. Later repository reviews explicitly ask why Flask rather than vLLM. Descriptions below come from primary documentation/papers; differences are **[Inferred from code]** from InfiniTune's actual path.

| System | What it does, from its primary source | Difference from InfiniTune and design cost |
|---|---|---|
| **vLLM LoRA support** | Per-request adapters, concurrent adapter serving, runtime load/unload APIs; current docs also describe `load_inplace` replacement and resolver plugins. [Official documentation](https://docs.vllm.ai/en/stable/features/lora/) | Primarily an optimized serving engine; InfiniTune adds dataset ingestion and supervised training orchestration. Its runtime reload is directly relevant, so “live LoRA updates are unique” is indefensible. Integration requires supported model/rank/kernel configurations and a version/promotion policy; throughput still needs a same-hardware test. |
| **LoRAX** | Dynamic adapter loading, heterogeneous continuous batching, adapter exchange scheduling, CPU/GPU movement, tensor parallelism. [Project README](https://github.com/predibase/lorax) | Addresses many-adapter scheduling/memory that InfiniTune lacks. InfiniTune's single-state Flask router is easier to inspect but does not offer equivalent batching, tenant selection, or GPU efficiency. |
| **S-LoRA** | Host-memory adapter collection, Unified Paging for adapters/KV cache, heterogeneous LoRA batching, custom kernels and tensor parallelism. [Authors' paper](https://arxiv.org/abs/2311.03285) | Solves scalable multi-adapter inference rather than Kafka SFT orchestration. InfiniTune would benefit from this class of engine when concurrent adapter identities matter; it has no comparable paging or kernels. |
| **Punica** | Batches GPU operations across different LoRAs while sharing one base model; scheduler consolidates multi-tenant workloads. [Authors' paper](https://arxiv.org/abs/2310.18547) | Shows why multiple adapters do not inherently require a complete base-model replica per adapter. InfiniTune does not implement its kernels/scheduler; adding Kafka around it would not reproduce those contributions. |
| **LinkedIn Lambda Learner** | Nearline learning for Sponsored Content CTR; stream processors group keyed examples and retrain model components incrementally. [LinkedIn engineering article](https://www.linkedin.com/blog/engineering/data-streaming-processing/lambda-learner-nearline-learning-on-data-streams) | A real predecessor for stream → mini-batch → model refresh, in a different model/task family. It does not make InfiniTune's LLM adapter transport identical, but disproves novelty of the general online-learning pipeline pattern. |
| **Avalanche** | PyTorch library for continual-learning experimentation, training strategies and reproducible evaluation. [Project documentation](https://avalanche.continualai.org/) | Offers algorithm/evaluation infrastructure rather than this project's Kafka/Flask deployment path. InfiniTune's small custom helpers are not evidence of equivalent algorithm coverage. |

**[Estimated] Appropriate positioning.** Treat InfiniTune as an educational/integration and evaluation platform. For a production successor, retain a durable ingestion/training/control plane and use an established LoRA-capable serving engine where model compatibility permits. The cost is more integration and operational complexity; the benefit is tested batching, memory management, and replica support. No head-to-head benchmark in the repository selects a winner.

**[Inferred from code] Whole-path comparison.** None of these comparisons replaces the need to prove producer data provenance → consumer completeness → training correctness → immutable exported adapter → validated publication → serving version selection → request behavior → held-out evaluation. InfiniTune implements portions of that chain, but its historical model scores, transport smokes, and serving microbenchmarks are separate experiments.

## 3. Relevance and named use cases

**[Recorded] Course-record use cases.** The [preproposal][proposal] names high-velocity **finance** and real-time knowledge acquisition. The [status report][status] demonstrates **IMDb sentiment classification** and proposes judging freshness, relevance, instruction following, and clarity. The [final report][final] evaluates **IMDb sentiment classification** and **restaurant structured-data-to-text generation on E2E NLG**. It mentions classification, instruction following, and structured NLG as broader configurations, but identifies only two fully evaluated experiments.

**[Recorded] Later repository context, not additional course demonstrations.** [Project context][context] §2 lists evolving sentiment/intent/toxicity classifiers; math/reasoning adaptation; domain vocabulary/style adoption; E2E NLG; CoT structure; instruction following; personalization; continual-learning research. It additionally suggests news feeds, active learning, and multiple task topics. The later analysis documents discuss recommendations/CTR and preference learning. These are use-case proposals; existence of a YAML file does not prove deployed value or a measured improvement.

**[Inferred from code] Good fit.** A source must produce trustworthy `(input,target)` examples. The producer can stream labeled reviews or MR/reference pairs; the consumer trains mini-batches; export/serving swap changes the model's mapping or output style; request-level tests and held-out metrics assess whether that change helped. Raw unlabeled production traffic does not supply supervised targets automatically. Personalization across many users would additionally need per-user adapter selection, isolation, retention/deletion policies, and capacity management, none supplied by the one-adapter router.

**[Estimated] Selection criterion and cost.** Use this pattern when learning a behavior, label boundary, or style from recurrent feedback is worth gradient-update cost and risk. Use the proposal's RAG alternative when the primary requirement is rapidly changing attributable facts. A combined retrieval-plus-periodic-adapter system is possible, but is a recommendation, not a recorded implementation.

## 4. Architecture, exact runtime path, configuration, and design decisions

### The complete implemented path

**[Inferred from code] Diagram.** `P/C/T/E/S/W/R/V` below are shorthand used in the remaining answers: producer, consumer, training, export, serving ingestion, weight swap, request, evaluation. This is the Kafka-enabled path; every shipped task YAML currently sets `enable_lora_streaming: false`, so use an overlay/edit to enable publication when reproducing it.

```text
Hugging Face dataset / equivalent labeled source
  P producer.py::generate_training_examples
    column mapping + label map + seeded shuffle + optional holdout exclusion
    StreamFilter.validate -> deterministic SHA-256 input key
    UTF-8 JSON {"input": "...", "target": "..."}
    control records: {"_verify": true}, {"_eof": true}
      |
      v Kafka training_topic, e.g. training-data-imdb
  C trainer.py::train_model -> KafkaConsumer.poll(max_records=remaining_capacity)
    decode_training_record; skip controls; optional malformed-record DLQ
    Jinja prompt/response -> response-only labels -> dynamically padded micro-batch
  T frozen causal LM + trainable PEFT LoRA
    forward -> loss/G -> backward -> unscale/rescale/clip -> AdamW -> scheduler
      |                             |
      | step checkpoint              | interval reached after loop progress / final
      v                             v
    CheckpointManager.save       E LoRAProducer.send_weights
    adapter + tokenizer          manifest -> per-tensor safetensors -> commit
    config/meta/manifest         all update frames explicitly Kafka partition 0
    COMMITTED marker                |
      |                             v Kafka lora_updates_topic, e.g. lora-updates-imdb
      |                          S inference.kafka_consumer_thread
      |                            SnapshotAssembler.add -> complete dictionary
      |                            queue -> weight_application_thread
      |                                         |
      |                                         v
      |                          W router.swap_weights:
      |                            validate exact keys/shapes; prepare device/dtype
      |                            wait for readers -> write lock -> copy ALL tensors
      |                            publish active_version -> release writer
      |                                         |
      |                   R POST /generate -> router.generate -> shared read lock
      |                     tokenize -> model.generate -> decode completion
      |                     JSON + X-Adapter-Version, then release read lock
      |
      +--> V evaluate.py [--all-checkpoints | --watch]
             load saved base+adapter -> fixed or rotating evaluator pool
             predictions/metrics/artifacts/plots

Separate split-deployment path:
  CheckpointManager.save -> synced directory / COMMITTED
    -> inference.checkpoint_watcher_thread -> manifest/file validation
    -> same router.swap_weights -> same request path
```

**[Inferred from code] Entry points and units.** [Producer][producer] `generate_training_examples`, `create_producer`, main; [trainer][trainer] `decode_training_record`, `tokenize_with_label_masking`, `pad_batch`, `finish_optimizer_step`, `train_model`, `LoRAProducer.send_weights`; [protocol][protocol] `SnapshotAssembler.add`; [inference][inference] `kafka_consumer_thread`, `weight_application_thread`, `handle_generate`; [router][router] `generate`, `swap_weights`; [evaluation][evaluate] `run_evaluation`, `evaluate_checkpoint`, `run_watch_mode`. The trainer is a separate process with a separate model from serving. The mutex/RW lock synchronizes threads inside the serving process, not trainer and server address spaces.

### Model/trainer configurations

**[Recorded] Current YAML values, not proof each profile was run.** All use causal-LM PEFT, frozen base, bias `none`, AdamW on trainable parameters, and the configurable cosine-with-warmup schedule. Source: [configs directory][configs]; constructor/use sites in [trainer][trainer] lines 729–907.

| Config | Base / length / declared precision | LoRA r / alpha / dropout / targets | Micro-batch × accumulation; LR | Disk-save / push |
|---|---|---|---|---|
| IMDb quantitative | distilgpt2 / 512 / FP32 | 16 / 32 / .05; `c_attn,c_proj` | 4×4=16; 1e-4 | every 50 optimizer steps / 60 s |
| E2E qualitative | gpt2-medium / 128 / FP32 | **8** / 32 / .05; `c_attn,c_proj` | 8×2=16; 5e-5 | every 200 steps / 60 s |
| GSM8K quantitative and qualitative | Qwen2.5-3B / 512 / FP32 | 8 / 32 / .05; `q_proj,k_proj,v_proj,o_proj` | 2×4=8; 2e-4 | every 100 steps / 60 s |
| Alpaca qualitative | Qwen2.5-1.5B / 512 / FP32 | 8 / 32 / .05; same four attention projections | 4×4=16; 2e-4 | every 100 steps / 60 s |
| IMDb qualitative | Qwen2.5-1.5B / 768 / FP16 declared | 8 / 16 / .10; attention projections plus `gate_proj,up_proj,down_proj` | 4×4=16; 2e-5 | every 100 steps / 60 s |

**[Inferred from code] Precision is capability-dependent.** [PrecisionManager][precision] can force safer precision or use a scaler/autocast; YAML FP16 is not proof of the actual compute dtype. The current path has no `BitsAndBytesConfig`/4-bit base loading, so call it LoRA, not QLoRA. `device_map="auto"` in training does not implement distributed data parallel training. Serving explicitly maps the complete model to one selected device.

**[Recorded] Historical discrepancies.** Status §3 reports distilgpt2 **r8, alpha64**, length256, effective batch32, 5,000-example pool, a 725-step experiment. Final §5.1 reports IMDb **r16, alpha32**, length512, effective batch16, 4,000-example pool, 1,563 steps. Final text says E2E r16, but its saved adapter/config says **r8**. Use the artifact's r8 when explaining that run. The status and final results are different protocols, not two interchangeable accuracy measurements.

**[Inferred from code] Response-only loss.** The training helper tokenizes prompt and response separately, appends EOS, masks prompt labels with `-100`, and masks padding. For overlength examples it normally keeps the response and the tail of the prompt; if the response itself cannot fit, it truncates the response and preserves EOS. Thus the report's “response is never truncated” is too absolute. With causal shift, valid response/EOS positions contribute next-token cross-entropy; prompt tokens remain model context and still cost forward/backward activation computation. [Trainer][trainer] lines 475–576.

```python
# [Inferred from code] Training pseudocode; not a literal source listing.
for microbatch in kafka_batches():
    x, y = tokenize_prompt_response(microbatch)
    labels = [-100 for prompt positions] + response_and_eos_ids
    loss = causal_lm(x, labels).loss / G
    backward_with_optional_scaler(loss)
    if accumulated_microbatches % G == 0:
        unscale_if_needed()
        clip_trainable_gradients(max_norm=1)
        if optimizer_step_applied():
            optimizer_step += 1
            scheduler.step()
            maybe_save_checkpoint()
    if elapsed_since_push >= configured_interval:
        if streaming_enabled:
            export_complete_adapter_snapshot(current_optimizer_step)
# At EOF: rescale/flush partial accumulation, save final, push final, signal done.
```

**[Inferred from code] Update cadence nuance.** The 60 s check is performed by the training loop after work, not by an independent exact-period timer. Waiting for data, a long training/evaluation operation, and publication work can delay it. A push can occur between accumulated micro-batches, and multiple interval pushes without another optimizer update can reuse the same sequence number; the monotonic receiver can reject a repeated sequence. A final push is attempted after training. The shipped configs disable Kafka weight publication; a quality-training run does not automatically exercise serving swaps. [Trainer][trainer] lines 1218–1324.

**[Inferred from code] Run/offset semantics.** In current `test_mode`, `max_steps` is ignored as a stopping cap: the trainer consumes from earliest with a unique group and stops after EOF/caught-up checks. The producer attempts to truncate old topic records before sending. This supports controlled finite experiments, but the optimizer state and Kafka offsets are not checkpointed as one transaction. A restart/replay is not exactly-once training, and adding multiple UUID-group trainers would duplicate learning rather than automatically create distributed optimization. Use isolated benchmark topics; shared-topic startup truncation is not a safe general multi-user ingestion policy. [Producer][producer] `clear_kafka_topic`; [trainer][trainer] lines 802–839, 945–958, 1024–1064.

### Export validation, versions, serving, and evaluation

**[Inferred from code] Protocol v2.** `LoRAProducer.send_weights` pre-serializes tensors, checks the per-frame client size limit (default 1,048,576 bytes), and hashes each frame. The JSON manifest includes `protocol_version`, `run_id`, `step_id`, `seq`, `created_at`, exact tensor names/count, each tensor's SHA-256/byte length/dtype/shape, integrity mode and optional HMAC. Keys are `__manifest__:<step>`, `<step>:<tensor_name>`, `__commit__:<step>`; the commit carries a manifest digest. All are explicitly sent to partition0. `__done__` ends the listener. The digest commits tensor hashes through the manifest; it is not a separately computed hash of concatenated raw frames. [Trainer][trainer] lines 298–471; [protocol][protocol] lines 20–40,95–347; changes [d4e89de] (2026-10-15, Rohan).

**[Inferred from code] Assembly is distinct from application.** `SnapshotAssembler` rejects undeclared/duplicate/mismatched tensors and incomplete commits, stages at most eight pending manifests, and queues complete dictionaries. An early commit rejects/discards that pending step; it does not wait indefinitely for later tensors. The applier drains complete queued versions and can coalesce to the latest queued dictionary. The router validates **the live PEFT adapter's exact expected key set**, resolves exported keys lacking `.default.`, validates shapes, prepares dtype/device, then copies and publishes version. Integrity validation is structural/cryptographic, not a semantic quality gate. No canary is required in `train_model` or `weight_application_thread` before promotion.

**[Inferred from code] Version semantics.** HTTP returns `step_<step>` plus `X-Adapter-Version`; `/adapter` exposes run ID, sequence and expected/live digests; `/adapter/history` exposes applied-version timestamps; `/metrics` exposes rolling request/swap telemetry. A step string alone is not a globally unique model identity: another training run can use the same step. Kafka monotonic checks happen when accepting manifests, with timestamps distinguishing runs; they are not a distributed consensus protocol. A manifest for an older still-pending step can pass before a newer commit and later commit after it, because commit-time ordering is not rechecked. The standard single-writer partition0 flow reduces this exposure; multi-writer support needs stronger identity and ordering. [Inference][inference] lines 82–102,310–449,565–600; [protocol][protocol] `_check_monotonic`, `add`.

**[Inferred from code] Serving request.** `handle_generate` validates JSON/prompt and selects router or legacy mode. Router generation holds a shared read lock across tokenization, `model.generate`, completion decode, and reading the version. The endpoint returns the full completion in one response: this is **not token streaming**, so its client latency is not TTFT. Flask starts with `threaded=True`; the actual default CLI port is **8000**, overriding YAML5000 unless the CLI behavior is changed. `--checkpoint` explicitly selects standalone behavior unless `--listen-updates` is supplied; automatically recovered checkpoints keep listening by default after [5c7aa1e] (2026-10-14, Rohan). [Inference][inference] lines 452–548,600–897; [serving policy][policy].

**[Inferred from code] Checkpoint/evaluation path.** `CheckpointManager.save` writes adapter/tokenizer, config snapshot, run/step metadata, file checksum manifest, then `COMMITTED`. `evaluate.py` can load one checkpoint, traverse selected checkpoints, or watch for new complete checkpoints. Quantitative loss/classification and qualitative proxies are separate evaluators, with artifacts built by `evaluation_artifacts.py`, `report_utils.py`, `report_html.py`, and `plot_metrics.py`. The dashboard/launchers orchestrate suites and show saved manifests; they do not turn a code stub or synthetic record into an empirical result. The separate directory watcher can use a manifest or a checksum-less standard-checkpoint fallback. A synced marker is not a multi-file cloud transaction. [Checkpoint manager][checkpoint] lines 268–391; [evaluation][evaluate] lines 194–280,341–565; [watcher][inference] lines 104–215.

### Rationale, recorded alternatives, and cost

**[Recorded] Reasons below come from preproposal §2, status §1, final §4/§6.5, [context][context] §9, or the stated source comment. [Estimated] Costs are engineering analysis unless measured in §15. “No recorded reason” means no selection rationale was found, not that the choice was irrational.**

| Decision | Recorded reason / alternatives in the record | Cost / limitation |
|---|---|---|
| Kafka and separate services | Replay, buffering/backpressure, independent processes, no direct service-address coupling; no recorded Kafka-vs-REST debate | Broker operations, serialization, lag and offset/replay semantics; Kafka is not a parameter server or exactly-once optimizer transaction. |
| LoRA rather than all-weight updates | Small trainable/transfer footprint; proposal names QLoRA; final future work proposes a parameter server | Extra low-rank compute and limited adaptation capacity; full base still resident in trainer and server. Quantized training was not implemented. |
| r/alpha, dropout, exact LR | IMDb comments say r16/alpha32 gives capacity/stable scaling; distilgpt2 chosen for fast testing. No controlled rank/LR/dropout selection study found | Higher rank/modules increase adapter bytes, gradients/Adam state and inference work; cannot call the settings optimal. |
| `c_attn,c_proj` versus Qwen modules | Must match architecture; Qwen projection names avoid PEFT injection failures | More target modules cost memory/compute; model-agnostic claim requires compatible modules/tokenization, not just a model string. |
| AdamW | Used in status/final and code; no recorded comparison with SGD, Adafactor, or other optimizers | Moment buffers for trainable parameters; hyperparameter tuning and state recovery still needed. |
| Gradient accumulation and dynamic padding | Fit variable-length examples / memory-constrained devices | Update latency and padding waste; batch arrival delay is part of freshness. |
| Response-only loss and EOS | Learn answers instead of wasting objective on a known prompt; learn to stop | Prompt context still costs compute; masking removes a training signal that could sometimes help domain modeling. |
| Keep response / truncate prompt | Preserve supervision for long reviews | Removes early prompt context; oversized responses still truncate; possible train/eval context mismatch. |
| Clip norms, FP32 default, cleanup | Reported small-batch MPS NaNs and retained-memory issues | Clipping can damp updates; FP32 costs memory; per-step GC/cache clearing can reduce throughput. No universal percentage improvement established. |
| 60 s weight interval | Original literal and current default; **no measured reason for choosing 60 rather than 1/10/30 s found** | Staleness and duplicate-version pushes; average timer wait alone is roughly30 s only under uniform arrivals/regular loop progress. |
| Queue/drain then lock | Final §4.1: batch several arriving updates into one acquisition instead of many | Original arbitrary drain does not know snapshot boundaries; current whole-snapshot coalescing can skip intermediate versions. |
| Mutex → writer-priority RW lock | Concurrent readers; later review explicitly says avoid writer starvation | Writers wait for long generations; new readers queue; no guaranteed GPU speedup. See §§8–13. |
| Flask / threads | Flask credited to Partha; **no original selection comparison found**. Later reviews mention FastAPI, vLLM and continuous batching | Prototype-friendly; no admission control, continuous batching, multi-process synchronization or GPU isolation. |
| Decoupled evaluation | Final §4.1/§6.5: qualitative inline evaluation blocked ingestion for15–40 minutes; saved checkpoints enable later analysis | More disk/model reloads and delayed feedback; separate evaluator may compete for the same GPU if colocated. |
| Full-pool versus rotating windows | Fixed pool removes composition noise; rotating windows reduce diagnostic cost | Fixed pool costs generation time and encourages repeated tuning against one holdout; rotating curves are not matched before/after evidence. |
| SHA keys / hash holdout / signed frames | Deterministic identities; exclude evaluation rows; detect corrupt payloads; HMAC adds authenticity | Hashing cost; keys alone do not deduplicate; holdout must be used by **every** evaluation path; plain SHA does not authenticate a writer. |

**[Estimated] Complexity.** For input length n and R configured ordinary regexes, filtering is approximately O(nR), with O(1) length checks first; adversarial backtracking regexes need not be linear. Padding costs O(BL). Transformer training is dominated by model forward/backward cost (roughly parameter-proportional token work plus attention's sequence-length terms); LoRA reduces parameter-gradient/optimizer storage, not the base forward computation. With A adapter bytes, publication/serialization/hash/transfer/copy each add O(A) byte work. Current destination-name resolution scans N live state keys for each of K exported keys: O(KN), not pure O(K). Inference cost grows with prompt length, generated tokens and concurrent KV caches. None of those costs disappears because the adapter is “small.”

## 5. Hardware and environment for each result

**[Recorded] Keep these experiment families separate.** Sources: course reports, checkpoint metadata/configs, [environment census][env], [local audit][local_audit], and individual saved run manifests. PDF creation metadata records compilation time, not experiment or submission time.

| Result family | What is actually recorded | What cannot be safely assigned |
|---|---|---|
| Status report's peak88%, ~19 tok/s,725 steps | PDF compiled2026-03-23; distilgpt2, r8/alpha64, batch8×4, length256, pool5,000, rotating evaluation; describes consumer-grade hardware | No per-result named accelerator, exact package environment, raw result manifest or sustained capacity trace is tied to that figure. “19 tokens/s” has no token-denominator specification in the report. |
| Final IMDb run10:82.65%, MCC.6894, legacy F1.575832 | Local saved adapter/meta timestamp `2026-04-16T06:50:15` **without timezone**; config path `/content/imdb_quantitative.yaml`; r16/alpha32, batch4×4, length512; 33 aggregate checkpoint rows | The report broadly says Apple Silicon M-series16GB and NVIDIA laptop GPUs, but does not map this row to a named machine. The associated local notebook metadata requests T4; that is not a retained `nvidia-smi` execution record. Exact training hardware and source commit remain unproven. |
| Final E2E run5 | Saved meta `2026-04-14T22:29:40` without timezone, `/content/e2e_qualitative.yaml`; gpt2-medium r8/alpha32, batch8×2, length128, FP32 config | No exact GPU/package/timing manifest tied to this quality experiment. Do not assign an A100/4090/M4 timing. |
| Initial serving A/B | Windows build26300,18 logical CPUs, Python3.10.16, CPU, distilgpt2 saved final; UTC artifact times2026-10-06≈01:20–01:23, which are **Oct5 PDT** | No GPU, no Kafka updates/swaps, unequal load; cannot infer a throughput improvement. Recorded base SHA is `c6cb236...`; test-harness changes were not all committed at that time. |
| Local matched-load CPU audit | Windows CPU, Python3.10.16, torch2.10.0+cpu, transformers5.5.3, peft.18.1;20 HTTP requests per mode at concurrency2 or4 | Single bursts, no active swaps; not a production capacity/SLA test. |
| `verified_smoke_20261006` | Intel Core Ultra5 125H/16GB Windows per context; manifest18 logical CPUs, Python3.10.16; CPU PyTorch2.10.0, transformers5.5.3, peft.18.1; seed42, max_seq_length64; temporary Kafka3.9 KRaft `localhost:19092`;66 completed stages | Base SHA `06e3e17...` plus a **dirty working tree** and saved code fingerprint. It is not a clean execution of today's HEAD, and not a standard/full GPU benchmark. E2E worker uses gpt2-medium; most other model suites use distilgpt2. |
|46 targeted tests in this audit | Windows CPU; existing private Python3.10 environment, torch2.10.0+cpu;46 passed,4 warnings,51.50 s on2026-11-25 | Unit/tiny-model checks, not new large-model training, live Kafka resilience, or GPU concurrency evidence. |
| Mid-copy failure reproduction in this audit | CPU, tiny randomly initialized GPT-2 (one layer, hidden16,2 heads,vocab100), LoRA r2 targeting `c_attn`; injected error on second tensor copy | Deliberately injected exception, not an observed production OOM and not a latency benchmark. |

**[Recorded] Implemented environments versus measured environments.** `requirements.txt` is unpinned; `requirements-eval.txt` pins benchmark direct dependencies; `requirements-colab.txt` preserves Colab's installed CUDA torch/NumPy/sklearn. PowerShell/Bash launchers create/reuse a private evaluation environment. `scripts/colab/start_kafka.sh` starts a single Kafka3.9 KRaft broker. The v2 notebook supplies all-Colab, managed-Kafka and Drive-sync modes. Their existence, the MPS/XPU device branches, or an A100/T4 setting does not prove a completed run on those devices. [Launchers][launcher_ps], [Bash launcher][launcher_sh], [Colab script][kafka_start], [v2 notebook][notebook_v2], [dependency files][requirements_eval].

**[Inferred from code] Whole-path resource accounting.** Producer/filter/Kafka costs are host work; training needs a complete base plus activations and LoRA/optimizer state; export serializes host tensors; serving needs another complete base plus adapter/KV caches; swap needs staging memory; evaluation can require another loaded base. Separate processes do not imply separate physical resources. Sharing one GPU can make training and serving contend even though their Python locks are independent.

## 6. Evaluation, leakage, bugs, and the three F1 figures

### Datasets, splits, and what was actually evaluated

**[Recorded] The [dataset census][census], generated2026-10-15T05:44:52Z, records the following.** The census is metadata, not proof all rows traversed filtering, Kafka, training, or evaluation. Dataset versions/row definitions matter.

| Dataset | Census rows / intended split | Evaluation in the retained record |
|---|---|---|
| IMDb |25,000 train and25,000 test; each split12,500/12,500 labels | Final run10: first4,000 test rows after seed42 shuffle, full pool at each of33 checkpoints. Status used a5,000 pool with rotating batches. New smoke classification uses16 balanced examples. |
| E2E NLG, GEM parquet |33,525 train /12,568 unique train MRs;1,484 validation rows/unique MRs in the census | Historical run5:150 MRs×3 stochastic runs in changing windows, plus10 pinned anchors; four-MR fixed smoke with saved generations. Final report's42,061/4,672 counts describe a different/raw dataset view, not this census. |
| GSM8K main |7,473 train /1,319 test | Configurations and numeric-extraction tests exist; no supported Qwen2.5-3B full accuracy run found. |
| Alpaca |52,002 train;20,679 rows have nonempty context input | No native test split. Config still says eval_split=train; current nominal hash fraction is **.02**, not the90/10 claimed in context. Qualitative holdout integration remains incomplete. |
| Yelp/Amazon polarity | Test38,000/400,000, balanced | Later continual-learning experiments use sampled fixed pools. IMDb→Yelp→Amazon is domain shift within binary sentiment, not broad task shift. |

**[Inferred from code] Metrics and denominators.** `Evaluator.evaluate` computes label-masked LM loss/perplexity; generated-label class match; exact match; target-class macro F1 plus legacy F1-with-other; MCC/kappa; optional answer-token overlap and simplified QA-based proxy; AAUC; and within-run forgetting diagnostics. `QualitativeEvaluator` implements embedding cosine, keyword/lexical scores, CoT-anchor structure, and structured-slot proxies, with nonempty/repetition/length indicators. These measure different properties. CoT anchors do not verify reasoning correctness; cosine is not instruction-following success; response-token perplexity on short sentiment labels is not general-language-model perplexity. [Quantitative evaluator][quant], [qualitative evaluator][qual].

**[Recorded] Historical IMDb aggregate.** [Run10 clean CSV][run10] SHA-256 `2337ba552288fc611dd0cbf95ef2832ef031e7fd6f563b3c4e6fb00262c427f7` has33 rows and final accuracy `.8265`, F1 `.5758324763207175`, MCC `.6894219516537664`, kappa `.6805749650628868`, loss `.1177652196211674`, perplexity `1.1249799728393557`, AAUC `.7902126519513752`. The corresponding [offline CSV][run10_offline] hash is `19d0c3c75798a1be20388007828b611788f5efebfdc4a7b6c097240123b64d89`. These match hashes in the earlier audit plan. Multiplying accuracy by configured n gives3,306/4,000, but the aggregate is not itself4,000 retained predictions.

### Leakage and data-filter defects

**[Recorded] Original Alpaca leakage.** The audit plan flags `eval_split: train`: evaluation could select examples used for adaptation. [66766fe] (2026-10-15, Rohan) added a deterministic holdout helper and producer/quantitative-evaluator use. The context later claims a90/10 split with5,200 held-out records. That description does not match today's YAML/helper.

**[Inferred from code] Current incomplete fix.** [Alpaca YAML][alpaca_config] has fraction `.02`, seed42. [Holdout helper][holdout] computes `int(sha256(f"{seed}:{instruction}\n{input}"),16) % 10000 < int(fraction*10000)`. The producer excludes those rows; quantitative `Evaluator._load_eval_data` retains them. **QualitativeEvaluator._load_eval_data does not call the holdout helper** and still reads shuffled training rows. Therefore the main Alpaca semantic-similarity path can evaluate on the training partition despite the configured holdout. Exact overlap counts for a completed Alpaca run were not reconstructed. Separate issue: the standardizing producer keeps instruction/target but discards Alpaca's additional context field; about39.77% of raw rows have such context. The comment that the prompt handles it is misleading: `{{ input }}` is the standardized instruction here, not the original context field. [Producer][producer] lines51–104; [quant][quant] lines510–560; [qual][qual] lines961–1032.

**[Recorded] Filter history.** [c6afdd3] (2026-03-18, Rohan) introduced `StreamFilter`; [0001b28] (2026-03-19, Rohan) added rejection reasons/telemetry and data-order/test-lifecycle changes. [eb0c33a] (2026-10-14, Rohan) changed unexpected outer validation exceptions from accepting the record to default **fail closed** (`on_error: drop`) with stage counters. The five potential stages are length, character/numeric content, compression/repetition, chat structure, regex. Not all five are enabled in task configs.

**[Inferred from code] Residual filtering limits.** The zlib test rejects highly compressible text when compressed/original bytes ≤ configured threshold; that is a repetition proxy, not an evaluated profanity/relevance detector. It evaluates standardized input, not target quality. Some nested zlib/regex/chat exceptions are swallowed, and invalid regexes are skipped, so “all failures fail closed” is too broad. Regexes can have worse than linear worst-case behavior; the repetition test can compress a rejected text twice. Chat-shape checks return true for non-list raw records, while the normal producer emits dictionaries. These limits matter when telling the proposal's data-quality story. No full52K live filter run is established by the census alone.

**[Recorded] Ingestion data-loss bugs are distinct from filter rejection.** An ignored helper walkthrough records33,525 produced messages but12,888 consumed, with20,637 skipped by `seek_to_end()` if the producer started first; it also identifies long inline evaluation exceeding Kafka's5-minute poll limit. [76d927d] (2026-04-14, Rohan) removed that seek/use of stale groups and increased poll tolerance. Later [aaaca24] (2026-10-14, Rohan) bounded each `poll(max_records=remaining_batch_capacity)` because breaking after one micro-batch discarded the remainder of an already-fetched poll. The live eight-record trace then records eight used records/two optimizer steps. These have concrete code/log support; neither is a recorded garbled-output incident. [Helper walkthrough][e2e_walkthrough], [pipeline log][pipeline_trainer].

### Boolean checker and E2E metrics

**[Recorded] Old checker bug and actual fix.** For `familyFriendly[no]`, old code returned `has_negative or not has_positive`: omission of the whole attribute passed because `not False` is true. [cadb9b4] (2026-10-15, Rohan) changed it to `has_negative and not has_positive`, and masks negative phrases before searching for positive substrings. This avoids counting “not family friendly” as simultaneously positive solely because it contains “family friendly.” Current docstring still describes the old permissive OR rule; actual code is stricter. [Qualitative evaluator][qual] lines483–522. The October13 audit's “current checker accepts omission” described the pre-fix state, not today's branch.

**[Recorded] Retained E2E aggregates.** [Run5 CSV][e2e_run5] logs mean coverage `.1958174603` at step0 and `.8987857143` final; final perfect-coverage proxy `.1733333333`; final consistency `.6155555556` (not an exact `.63`); pinned10-MR coverage `.1328968254`→`.9339285714`. Family-friendly inversion starts0, peaks `.157303...` at step400 (14/89 according to the prior audit), and ends `.0120481928` (1/83). The peak rounds to**15.7%**, not15.8%, and is not the initial baseline. The saved CSV reflects the historical checker/windows and is not retroactively fixed by today's code. [E2E audit][e2e_audit], [implementation audit plan][benchmark_plan] §2A.

**[Inferred from code] Interpretation.** Mean coverage is averaged attribute inclusion across generated samples, not percentage of completely correct outputs; a mean89.9% alongside17.3% perfect coverage is possible. The inversion proxy is one boolean attribute with sample/majority-vote conventions, not all factual contradictions. Sliding windows compare different MRs;10 fixed anchors are small and may not be held out from tuning. No retained human annotation study validates substring/alias scores as semantic truth.

**[Recorded] Genuine retained text diagnostics.** The four-MR smoke saved actual generations. The October13 rescoring audit reproduces ROUGE-L F1 `.6664`, precision67.83%, recall65.75%; ROUGE-1 F1 85.90%, ROUGE-2 F1 56.12%. It selects the reference with highest F1 per example, then averages the per-example scores, using `rouge-score==0.1.2` and stemming. These are overlap scores on four examples, not classification F1, fact recall, or an E2E leaderboard result. The same smoke reports corpus BLEU51.44. [E2E audit][e2e_audit], [recalculation script][e2e_recalc].

### 0.5758, withdrawn 0.8638, and later 0.8637

| Figure | Evidence label and actual provenance | How to explain it |
|---|---|---|
| **.5758** | **[Recorded]** Historical final CSV stores `.5758324763207175`; final report rounds it≈.576 | Legacy macro average across the target classes plus zero-F1 `other` when included. It is a reported historical evaluator output, not a clean binary-class score. |
| **.8638, withdrawn** | **[Recorded]** [aa00fc2] (2026-10-05, Rohan) explicitly derives a purported binary F1 by rescaling legacy F1; [context][context] §13.1 later withdraws the “validated” claim | No independent re-count from historical predictions. Calling a rescaling a fresh validation is wrong. The exact stored value×1.5 is `.8637487144810763`, which rounds to `.8637` at four decimals; `.8638` is not a separately supported result. |
| **.8637, later PASS claim** | **[Recorded]** [claims ledger][claims] DS-4 and context §19 call it true target F1; **[Inferred from code]** `benchmarks/claims.py` hard-codes it in a fallback when the historical CSV merely exists | It is not established by a clean current-code rescoring artifact. The audit found no `reports/rescore/summary.json` or full retained4,000-example rescoring result here. Treat it as an algebraic implied value under the old denominator assumption, not new measured validation. |

**[Inferred from code] Correct formula and nuance.** For each true target class c, `F1_c = 2 TP_c / (2 TP_c + FP_c + FN_c)`. An `other` prediction remains an FN for the gold class. Target macro F1 averages the two target-class F1s; it does **not remove off-format examples**. If the legacy metric averages exactly those same two F1s and an all-zero third class, then `F1_target = 1.5 * F1_legacy` by definition. That algebra says nothing new about generated text, class balance, calibration, or actual `other_rate`. A value greater than accuracy can be possible with abstentions/off-format predictions; assuming `other_rate=0` without raw data is the invalid step. The current quantitative evaluator and `repro_eval.score_predictions` retain off-format errors; `streaming_quality.compute_streaming_metrics` incorrectly drops them before its main F1 and uses a different convention in its F1 bootstrap. [Quant][quant] lines924–970; [repro evaluator][repro] lines251–325; [streaming-quality source][stream_quality] lines77–155.

### Why the later ledger cannot settle the dispute

**[Inferred from code] `benchmarks/claims.py`, lines187–280, can synthesize evidence metadata.** If a run10 CSV exists, it does not read its rows: it inserts accuracy `.8265`, F1 `.8637`, MCC `.6894`, `other_rate=.052`, dilution `.3333`, n4000, and a Wilson interval. It can then label this as streaming-quality evidence. It also supplies historical E2E coverage `.8988`/inversion `.012` with n1484 **without a fixed1484-example result**. A PASS from this code is not independent verification. The ledger even prints zero-valued “verified summary” templates for NOT RUN engineering rows; those zeros are placeholders, not observations. Source introduced by [f0bb1f1] (2026-10-15, Rohan); [claims generator][claims_code].

**[Inferred from code] `benchmarks/rescore_run.py` has silent synthetic fallbacks.** `load_eval_pool` falls back to generic fake review text when dataset loading fails. Its attempted `Evaluator(config, tokenizer, device=...)` omits the required `tokenize_fn,pad_fn`, which triggers an exception with the current constructor. The broad catch discards the failure, then creates correct/wrong labels to meet stored/assumed accuracy, writes them as prediction JSONL, and computes statistics. Base/final calibration values are literal constants. Thus checksums, a reproduction gate, and4,000 JSONL rows do not prove model inference. Source: lines118–156,265–332,395–414; [2c45de9] (2026-10-15, Rohan), [rescore source][rescore].

**[Inferred from code] `benchmarks/streaming_quality.py` does not run the promised Kafka experiment.** Both the no-checkpoint and discovered-checkpoint branches manufacture predictions from hard-coded accuracy trajectories. Neither starts producer/trainer/Kafka or generates from checkpoints, yet summary says `single_pass_stream: true`. This cannot establish parity of actual Kafka training with run10. [db2e466] (2026-10-15, Rohan), [source][stream_quality] lines163–284.

**[Inferred from code] `benchmarks/e2e_facts.py` has a real scoring helper but not the claimed fixed-set run.** `run_e2e_facts_suite` always scores three hand-written smoke examples and attaches a checkpoint-path field; it never loads that checkpoint, traverses12 checkpoints, or generates1,484 MRs. Its passing unit tests validate scorer examples, not before/after quality. [cadb9b4] (2026-10-15, Rohan), [fact scorer][e2e_facts] lines354–388. Separately, `trainer.py` imports/invokes no replay, canary, or ADWIN engine, despite context §19 saying ADWIN is integrated into that loop. A later standalone continual benchmark/helper is not the main Kafka trainer.

**[Recorded] A smaller result with genuine retained predictions.** The verified smoke's generated-label IMDb stages use the same 16 examples: base 0/16 correct, target F1 0, `other_rate=1`; saved adapter 12/16 correct (75%), target macro F1 `.733333...`, `other_rate=0`, MCC `.57735...`. Its confusion matrix is negative→negative 4, negative→positive 4, positive→positive 8. This is independently countable from the retained files, but far too small to substitute for a full evaluation. Source: [verified smoke manifest][smoke_manifest], `classification/base`, `classification/checkpoint`, and their linked prediction artifacts.

**[Recorded] Statistical limits.** A Wilson interval using p=.8265,n4000 is about[.8145,.8379], conditional on that count and sample interpretation. It is not seed variation, a significance test against another model, or proof of transport parity. The reported bootstrap bounds in later docs do not repair synthetic predictions. The old0%-base comparison mostly measures failure to emit an expected label format: on the tiny real smoke, forced-choice base accuracy is62.5% while free generation gives0/16 labels. Final-report offline88–90% comparisons were not a matched offline baseline run retained here.

**[Estimated] Required repair before quoting a clean quality headline.** Disable synthetic fallbacks and fail visibly; fix evaluation constructor and common F1 conventions; use the same held-out IDs and decoding for every checkpoint; retain raw generations, hashes, versions and full runtime/source manifests; enforce Alpaca holdout in qualitative evaluation; validate the fact scorer against annotated examples; run an actual producer→consumer→trainer→export→server→swap→request→evaluation experiment. This audit intentionally did not modify model code or overwrite historical artifacts.

## 7. Who built what: Git authors versus report credits

**[Recorded] Counting method.** Counts are from `git log --all`, deduplicated by commit object, grouped by author name/email. They include merged branches, unmerged branch tips, and two stash-related commits. A merge is counted once as a commit, not once per parent. “Non-merge” below means zero/one parent; imported code is still one commit. This measures recorded Git authorship, not lines personally invented, hours, contribution quality, or original implementation ownership. The earliest source import explicitly came from another project repository. There are99 non-merge commits and19 merges across all118 commits.

| Exact Git author identity | All commits | Non-merge | Recorded areas / examples |
|---|---:|---:|---|
| Rohan Sharma, `rohang1411@gmail.com` |89|85| Core files/import, masking/training integration, filtering, evaluation, checkpointing, reports/configs, later router/protocol/benchmarks. `trainer.py` touched in28 non-merge commits, `inference.py`21, quantitative evaluator14, checkpoint manager13. |
| Rohan Sharma, GitHub noreply identity |14|1| Initial README plus13 merge commits. Same recorded person name; do not count merges as13 newly implemented components. |
| Akshay3119 |4|4| YAML/model/dataset generalization and inference/key serialization fix [2411f33]; adaptive LR/configurable evaluation [45272a6]; evaluator extraction [d87ee53]; backward-transfer work [801f3c5]. |
| Manas Tiwari |4|4| Mac requirements and producer/inference diagnostic logs [c05a962] (branch-only); AAUC [87f9c3c]; qualitative/debug/checkpoint/notebook changes [1ecd5bc], [e4880bc]. |
| mt431 |2|0| Merge commits [281cf4b], [9aa8ff7]. **[Inferred from code/history]** Likely the Manas/MT identity; raw identity is retained so the grouping remains auditable. |
| Sparshg3011 |4|4| Loss accumulation/Kafka processing [4fc8100] (branch-only); F1/MCC/kappa/exact-match/plotting [0bd844f]; QAFactEval-style additions [0463bff], enablement [24b28ad] (latter branch-only). |
| sparsh gupta |1|1| README formatting [3f285c8]. **[Inferred from code/history]** Group with Sparshg3011 for a person-level summary. |

**[Recorded / identity grouping as noted] Person-level totals.** Rohan103 commits/86 non-merge; Akshay4/4; Manas/MT6/4; Sparsh5/5. No author identity for Aaradhya or Partha appears in the available118 commits. That absence does not disprove their work: the base code was imported as one Rohan-authored commit on2025-09-28. Sources before that import are not in this history.

**[Recorded] The six-author [final report][final], p.8 “Division of Labor,” credits:**

| Person | Credit in the report | Interview boundary |
|---|---|---|
| **Rohan Sharma** | Core continuous training loop/Kafka consumer integration; PEFT LoRA configuration; AdamW/gradient accumulation; prompt masking; entire evaluation effort, decoupled evaluation, four qualitative proxy strategies, multi-dataset analysis | Strong ownership basis for training/evaluation stories. Later Git also records Rohan's integrity/router/audit additions. Avoid implying sole authorship of the original producer, API, or weight listener. |
| Akshay Mathur | Model/dataset generalization, YAML configuration parsing, AutoModelForCausalLM abstraction, dynamic collation/padding | Generalization is shared credit even where later refactors are committed by Rohan. |
| Manas Tiwari | Producer/data pipeline, SHA-256 keys, filtering integration, shuffling/column mapping, initial delivery/throughput tests | Report credit and Git deltas differ in granularity; explain that Git starts from an import. Filtering also has explicit later Rohan commits. |
| Sparsh Gupta | Training testing/evaluation suite, polymorphic evaluator strategies, perplexity/class matching, CSV/plots | Rohan's overall evaluation leadership is not exclusive ownership of every evaluator component. |
| Aaradhya Goyal | Background Kafka weight consumer, deserialization, safe state injection using a thread lock; quantitative testing research | Credit original live-update plumbing as reported; later Rohan router/protocol revisions are independently visible in Git. |
| Partha Yashraj | Flask REST `/generate`, generation constraints and JSON formats; qualitative evaluation research | Credit original API; later routing/version headers are separate changes. |

**[Recorded] Safe first-person structure.** “I led the training loop and evaluation work; teammates built the original producer, live-update listener, API and generalization components. I later worked on the snapshot protocol, serving synchronization and benchmark audit.” The report plus the cited commits support that division. **[Inferred from code]** Replace “I debugged garbled text every few hundred requests” with the narrower code/evidence account in §§8–15 unless personal contemporaneous evidence is supplied.

**[Inferred from code] Whole-path ownership.** P: Manas/report plus subsequent producer commits; C/T: Rohan lead, Akshay generalization, Sparsh/Manas metrics contributions; E: Rohan's trainer/protocol changes; S/W: Aaradhya's original listener/lock and later Rohan hardening; R: Partha's API and later Rohan router integration; V: Rohan evaluation lead with Sparsh's initial evaluation/plotting and others' metric additions. Git committer/importer identity does not erase report credits.

## 8. Original 60-second design, exact functions, and what was outside the mutex

**[Recorded] Original available revision.** [e7359f6] — **2025-09-28T17:31:14-07:00, Rohan Sharma**, “Infinitune base level working code imported from the project's repository.” Original [trainer at that commit](https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/blob/e7359f64a382a9138881d169a39240d1b8efddd3/trainer.py) checks elapsed time≥60 after micro-batch processing, calls `get_peft_model_state_dict(model)`, then `LoRAProducer.send_weights`; it also sends a final update. Serialization/transport happens in the trainer process, not while holding a Flask-process mutex. Both processes load a base model/LoRA wrapper.

**[Recorded] Original reason.** The later supplied preproposal §2.3 explicitly says pause inference briefly for parameter consistency. Status §1 says one lock serializes all writes/reads; final §4.1 says draining several queued tensors into one `load_state_dict` minimizes lock acquisitions. Those explain the safety/batching intent. **No recorded experiment or note explains why the interval is exactly60 seconds**, why `threading.Lock` was preferred over all other synchronization designs at that time, or how its pause budget was selected.

**[Inferred from code] Exact original read/write functions.** In [original inference.py](https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/blob/e7359f64a382a9138881d169a39240d1b8efddd3/inference.py), the functions are:

```python
def kafka_consumer_thread(update_queue: queue.Queue):
    # Deserializes tensors and update_queue.put((message.key, message.value)).
    # This does not itself read or mutate the live model weights.
    ...

def weight_application_thread(model: PeftModel, update_queue: queue.Queue,
                              model_lock: threading.Lock):
    # Blocks for one tensor, then drains currently queued tensors into a dict.
    ...
    with model_lock:  # exact mutation boundary from the original source
        updates_to_apply_on_device = {
            k: v.to(DEVICE) for k, v in updates_to_apply.items()
        }
        model.load_state_dict(updates_to_apply_on_device, strict=False)

def generate_text(prompt: str, model: PeftModel, tokenizer: AutoTokenizer,
                  model_lock: threading.Lock):
    # The original function holds this SAME lock across the whole operation.
    with model_lock:
        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        generation_config = GenerationConfig(
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )
        with torch.no_grad():
            outputs = model.generate(**inputs, generation_config=generation_config)
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated_text
```

**[Recorded] Listing convention.** The first two functions above show exact signatures and the literal relevant mutation statements, with `...` explicitly marking omitted queue/consumer/error-handling code. The linked immutable file contains the complete functions. `generate_text`'s body above is the original functional body with comments omitted. `handle_generate` passes `model_lock_global`, and startup passes the same lock object to the applier. These are not speculative pseudocode lock boundaries.

**[Inferred from code] Therefore the original available implementation does not have an inference read outside its shared mutex.** Input validation, queue operations, network decoding, and startup initialization occur outside it, but the main live generation and weight mutation both hold it. The trainer's own optimization is outside it because it is a different model in a different process. A claim that the original mutex simply failed to protect `model.generate()` contradicts this source.

### Two actual historical hazards

**[Inferred from code] Hazard1: a complete mutex-protected operation can still publish an incomplete adapter.** The original applier drains only what is available now. It has no manifest/step boundary/completeness check. One request can run after tensors1–k of snapshotB were applied and before tensorsk+1–N arrive, observing a stable but hybrid A/B adapter. It need not overlap a tensor copy. That is a **logical snapshot-atomicity failure**, not simultaneous unsynchronized reads/writes. Initial import also has an unrelated serializer defect: its `key_serializer=lambda k: b"lora_weights"` loses real tensor names; [2411f33] (2026-02-09, Akshay3119) changes it to an identity serializer. A real incident cannot be reconstructed by assuming that earliest adapter updates were necessarily applied correctly.

**[Inferred from code] Hazard2: the brief mixed-lock revision really does permit simultaneous access.** [51d0add] — **2026-10-05T16:00:36-07:00, Rohan** — changes `weight_application_thread` to call `router_global.swap_weights`, whose writer uses `router.rw_lock`. It initializes that router. But `handle_generate` still calls legacy `generate_text`, which holds **model_lock_global**, a different mutex. This persists in [6036d5e]. The write sits outside the reader's mutex; the reader sits outside the writer's RW lock. [aa00fc2] — **2026-10-05T18:28:46-07:00, Rohan** — routes HTTP through `router.generate` in router mode, using the same RW lock as writes. This is a genuine code-level race window in history, not evidence someone observed garbled answers in it.

```python
# [Inferred from code] Literal relevant branches at 51d0add:
# inference.py::weight_application_thread
if router_global is not None:
    swap_ms = router_global.swap_weights(
        updates_to_apply, version_tag=f"batch_{applied_batches + 1}")

# inference.py::handle_generate still invokes:
generated_text = generate_text(
    prompt, model_global, tokenizer_global, model_lock_global,
    device_global, config_global['inference']
)

# generate_text uses `with model_lock`; router.swap_weights uses `rw_lock`.
# These lock objects cannot exclude one another.
```

**[Inferred from code] Whole-path implication.** P/C/T can be correct, E can export legitimate tensors, and S can deliver them, yet W/R can still use inconsistent lock domains or incomplete snapshots. Evaluation from a saved checkpoint bypasses that live serving interleaving, so a good offline score cannot disprove the serving bug.

## 9. Symptom, frequency, load, and first mention

**[Recorded] No contemporaneous garbled-output artifact was found.** Searches covered the three course PDFs; current repository reports/docs/code; 374 local text/notebook files including ignored helper/output/run logs; all 118 complete commit messages; 444 unique historical source/document text blobs; and 11 historical notebook blobs (source/output text). Searches included garbled/collision, “every few hundred”/“hundred requests”, lock acquisition, and the other proposed story terms. No saved prompt→garbled-answer example, request ID, incident timestamp, numerator/denominator, arrival rate, concurrency, model/device, or before/after reproduction documents this symptom. This is a bounded search result, not proof an unrecorded event never happened.

**[Recorded] First relevant recorded wording.** [eba5261] — **2026-10-05T15:56:18-07:00, Rohan** — adds an adapter-manifest helper whose source describes “Eliminates Torn Updates,” but no incident trace. [6036d5e] — **2026-10-05T16:16:07-07:00, Rohan** — is the first commit subject explicitly claiming to “eliminate torn updates via commit markers.” Neither gives an observed corrupted answer or a frequency. The original mutex code predates both; the router/mixed-lock revision is16:00:36 that same day.

**[Recorded] Do not confuse units.** Status-report language says learning happens within the first few hundred **streaming steps**. That is an optimizer/convergence statement, not “garbled output every few hundred requests.” The status report describes the lock as preventing read/write races and reports no corruption incident.

**[Inferred from code] Possible effects, not observed symptoms.** A hybrid adapter or an unsynchronized update could change logits, lead to unexpected token sequences, or yield unstable results; it could also produce plausible-looking text. “Garbled” is not guaranteed and is not a precise integrity oracle. A failure to apply exported PEFT keys could instead leave outputs unchanged. No load condition or rate can be estimated responsibly from code alone.

**[Inferred from code] Whole-path evidence needed.** Tie the producing dataset/run and optimizer step to the exported tensor digest, received manifest, applied version, request ID/prompt/generated text, and evaluation oracle on the same serving instance. None of that complete incident chain survives for the proposed garbling story.

## 10. Debugging chronology, actual logs, and precise root causes

**[Recorded] There is no surviving first-report→instrumentation→observed-interleaving incident diary.** The following is the source/history chronology, with code analysis distinguished from observed logs. Every listed commit's full SHA, author/date appears in the history inventory.

| Date / commit / author | What actually changes or is recorded | What it establishes |
|---|---|---|
|2025-09-28 [e7359f6], Rohan | Imports producer/trainer/Flask server; literal60s push; one shared serving mutex | Original read/write exclusion exists; snapshot protocol absent. |
|2026-02-01 [c05a962], Manas (unmerged branch) | Adds `Message received at:`, `Received update for layer:`, `Applying ... weight updates...`, `Weight updates applied successfully.` | Diagnostic logging exists; **no timestamps before/after lock acquisition**. This branch is not an ancestor of HEAD. |
|2026-02-09 [2411f33], Akshay3119 | YAML/config generalization; identity key serializer; consumer/applier heartbeats/counters; duration log inside generation | Addresses real configuration/key issues. Does not remove generation's mutex or record a garbling diagnosis. |
|2026-03-19 [0001b28], Rohan | EOF/test lifecycle, stale data, filter reason tracking | Ingestion/control behavior; not an adapter-collision incident. |
|2026-10-05 15:56 [eba5261], Rohan | Adds file artifact manifest/safetensors/checksum helper and tests | States torn-update/security concerns; file helper is not yet live Kafka integrity. |
|2026-10-05 16:00 [51d0add], Rohan | Adds RW router, moves writer to it, leaves HTTP reader on old mutex | **[Inferred from code]** Introduces mixed-lock race; title's “atomic double-buffered ... lock-free” overstates implementation. |
|2026-10-05 16:16 [6036d5e], Rohan | Manifest/tensor/commit markers, version dictionaries, cold recovery, integrity tests | Attempts snapshot boundary. Its incomplete-commit branch still **queues partial batch**, and its deserializer still falls back to unrestricted `torch.load`; commit text overstates safety. |
|2026-10-05 [aadac4d], [c6cb236], Rohan | Adds final report/evaluation plans and audit narrative | Design/claim record, not a raw corruption experiment. |
|2026-10-05 18:28 [aa00fc2], Rohan | Wires HTTP to `router.generate`, adds router/legacy modes and response version header; initial CPU A/B | **[Inferred from code]** Closes the default mixed-lock route. A/B had no swaps and unequal load. |
|2026-10-05 [06e3e17], Rohan | Removes more unsupported prose/claims | Documentation correction, not measured incident resolution. |
|2026-10-14 [aaaca24], Rohan | Exact snapshot assembler, pin partition0, reject unsafe payloads, PEFT key/shape validation and correct live tensor copy, health failures, tests/benchmark harness | Substantial implementation hardening. The associated Oct5/6 local run artifacts were committed later; author commit date is not run date. |
|2026-10-14 [8f3c41e], [5c7aa1e], [abb4c36], Rohan | Deterministic latest checkpoint; keep listener after auto recovery; poison-frame resilience | Recovery/consumer correctness; no garbled-output transcript. |
|2026-10-15 [f89b14f], Rohan | Separate preparation, writer wait, writer-held timing; nearest-rank percentiles | Tests can attribute reader-drain wait correctly. Historical140ms total cannot be relabeled as copy time. |
|2026-10-15 [d4e89de], [dfc148f], Rohan | Per-tensor hashes, commit digest/HMAC/monotonic metadata; live adapter digest endpoint | Integrity/identity mechanisms. Not proof of quality gating, rollback, or multi-replica consistency. |
|2026-10-15 [f41b97f], [684a84a], Rohan | Extended stress/fault suite code and tests | Test infrastructure; ledger still marks corresponding engineering specifications NOT RUN. |
|2026-10-15 [f043384], [fbb9ee6], Rohan | Split-deployment watcher/overlays | Adds another update source that must share synchronization/version policy. |

**[Recorded] Actual retained runtime example.** The [verified pipeline inference log][pipeline_inference] contains these lines (server-local time string; artifact folder dated by UTC):

```text
[2026-10-05 21:40:52][INFERENCE] Committed complete adapter step 2: tensors=36
[2026-10-05 21:40:52][INFERENCE] Applying weight updates: tensors=36, queue_size_before_apply=0
[2026-10-05 21:40:52][INFERENCE] Received training-done signal from trainer. Stopping LoRA listener.
[2026-10-05 21:40:53][INFERENCE] Weight updates applied via DoubleBufferedAdapterRouter in 2.49ms. version='step_2', applied_batches=1
```

**[Recorded] What logging was added around acquisition?** No saved per-acquisition trace showing thread IDs, lock request/acquisition/release timestamps and tensor reads was found. The February logs surround queue/application work; later counters/timers record aggregate durations. The timestamp-second granularity of the sample above cannot validate a2.49ms exclusion interval. The new router measures `t_request`, `t_acquired`, `t_released`; a unit test holds a reader≈200ms and checks that wait and held times differ. That is useful instrumentation/test evidence, not a reconstructed original incident.

**[Inferred from code] Precise root-cause interleaving A: incomplete snapshot despite a correct shared mutex.**

```text
Initially serving full adapter A.
T exports B as independent per-layer messages.
S receives B.layer1, B.layer2; later tensors have not arrived.
W drains available queue; takes common mutex; writes those two; releases mutex.
R takes same mutex; all of this request sees {B.layer1,B.layer2,A.remaining_layers}.
S/W later receive/apply B.remaining_layers.
```

**[Inferred from code] Precise interleaving B: different locks in the intermediate router revision.**

```text
R holds model_lock_global; starts legacy model.generate on shared serving model.
W acquires router.rw_lock for writing (no router readers were registered).
W load_state_dict copies adapter tensors while R is reading model parameters.
R can read old parameters before the update and new ones afterward,
  possibly within one generation / across different forward calls.
```

**[Inferred from code] Neither proves the claimed symptom/frequency.** Snapshot assembly fixes A; putting every live model reader and writer in one locking domain fixes B; PEFT destination resolution fixes an additional no-op/key-mismatch hazard. Calling all three “a mutex collision” loses the useful technical distinctions. P/C/T/export integrity, S/W synchronization, R consistency, and V quality need separate assertions.

## 11. Current fix: prevalidation, writer priority, copy, publication, and cost

**[Inferred from code] Current default router's success path.** [Router][router] lines224–318 validates nonempty state/version, matches the complete expected PEFT adapter key set, resolves each exported key to exactly one live tensor (including `.default.` normalization), checks shape/type, converts to target device/dtype, and computes an expected digest. It then requests the exclusive writer lock, copies every tensor with `copy_`, sets version/run/sequence and increments swap count, releases the lock in `finally`, and computes/compares a live digest. It logs a mismatch; it does not roll back. Protocol validation and router validation are separate layers.

```python
# [Inferred from code] Success-path pseudocode (exception semantics in §14).
destinations = validate_complete_keys_and_shapes(candidate, live_model)
prepared = convert_to_destination_dtype_and_device(candidate)
expected_digest = sha256_of_adapter_state(prepared)

t_request = clock()
rw.acquire_write()                 # blocks fresh readers, drains existing readers
t_acquired = clock()
try:
    for key in all_candidate_keys:
        destinations[key].copy_(prepared[key])
    active_version, run_id, seq = candidate_identity
    swap_count += 1
finally:
    rw.release_write()
    t_released = clock()

lock_wait = t_acquired - t_request
lock_held = t_released - t_acquired
swap_total = lock_wait + lock_held
```

**[Inferred from code] Writer-priority rules.** `acquire_read` waits while `_writing` **or `_writers_waiting>0`**. `acquire_write` increments waiting writers and waits for zero readers/no active writer. `release_write` wakes another writer if present, otherwise wakes all readers. Existing requests finish on the old state; queued/new readers wait until the whole write finishes. The version is read before the request releases its shared lock. These semantics give request-level consistency on successful CPU copies through the default path, not concurrent old/new adapter generations during the write.

**[Recorded] Why writer priority.** The [audit review][audit_review] explicitly credits writer preference “to avoid starvation.” **[Estimated] Mechanism:** an uninterrupted stream of readers could otherwise keep an update waiting indefinitely. The cost is that arriving readers wait behind a queued writer and long pre-existing generation; sustained writers can starve readers, and the implementation is not a FIFO fairness guarantee. No measured reader-vs-writer-priority benchmark establishes an optimal policy.

**[Recorded] Actual adapter sizes in retained safetensors, inspected without loading a base model.** IMDb final:36 tensors,811,008 FP32 parameters,3,244,032 raw tensor bytes,3,248,616-byte file (~3.10MiB file). E2E final:144 tensors,2,162,688 FP32 parameters,8,650,752 raw bytes,8,669,080-byte file (~8.27MiB). These are measurements of saved files on this checkout, not network envelopes or peak memory. They also show why the report's generic5–20MB adapter range is not a universal measured range. [IMDb adapter directory][imdb_adapter], [E2E adapter directory][e2e_adapter].

**[Estimated] Cost model.** For each adapted matrix, `P_adapter=r*(d_in+d_out)`, and bytes `A=b*Σr*(d_in+d_out)`; alpha scales the low-rank contribution but not storage. Copy work is O(A); many small tensor copies add per-tensor overhead. A rough lower bound is `A/effective_copy_bandwidth`, not a promised latency. Serialization, hashing, device conversion, name resolution, and GPU→CPU digest copies add further work. Staging needs O(A) extra memory beyond the live adapter; the producer can retain serialized copies and the consumer can retain up to eight pending snapshots plus an unbounded update queue. The base/model parameters are not duplicated by the router itself.

**[Estimated] User-visible delay.** A request arriving behind an update can wait for the remaining duration of existing generations **plus** the full copy, preparation contention, and any further queued writers. Preparation occurs outside the RW write lock, but still consumes memory bandwidth/GPU resources. A140ms `swap_total` does not mean140ms of memory-copy work; conversely a2ms copy does not imply a2ms request pause. Current digest work outside the measured critical section also costs wall time. At larger ranks/modules, bytes/transfer/staging/hold time grow; see §13.

**[Inferred from code] Whole-path safety requirement.** A validated Kafka snapshot prevents malformed E→S data, shared locks protect W↔R, and version/digest metadata supports diagnostics. They do not establish model quality; V still needs an actual held-out evaluation and a promotion decision. `status="APPROVED"` in a saved manifest is assigned by the checkpoint writer, not evidence a canary evaluated it.

## 12. Alternatives: what is recorded, memory/latency/complexity, and when each wins

**[Recorded] Important history distinction.** The [production evaluation plan][production_plan] §4.2 literally describes an atomic-pointer/double-buffer design. The current class was named `DoubleBufferedAdapterRouter`, but neither its first implementation nor today's code maintains two live model replicas or a per-request immutable adapter binding. The current class docstring explicitly calls it one live model. Do not equate a plan, class name, or commit title with an implemented design.

**[Estimated] Cost notation.** M=one serving base/model footprint excluding transient activation/KV; A=one adapter's bytes; K=request KV/activation state. Separate trainer/evaluator memory is additional. Switching a Python reference is cheap only after an engine actually binds the intended tensors and keeps old references alive. Ordinary PEFT's forward uses parameters owned by modules; changing a dictionary variable does not redirect those reads.

| Alternative | Evidence it was considered | Memory cost | Latency and complexity; comparison at project scale |
|---|---|---|---|
| **Chosen one-model RW lock / complete copy** | **[Recorded]** Actual code and context §11; later review records starvation rationale |≈M+live A+candidate A+active K, plus transport/digest copies | **[Estimated]** Straightforward thread-level exclusion and low extra adapter memory. Readers pause for drain+copy; incomplete rollback. Reasonable prototype compromise, not proven fastest. |
| **Two complete model replicas + pointer/router swap** | **[Recorded]** Generic duplicate-serving cost in final introduction/context; standby/active pointer design in production plan. No completed two-replica implementation found |≈2(M+A), plus old/new in-flight KV and trainer | **[Estimated]** Load/validate standby while old serves; publish routing reference; drain old requests before reclamation. Can avoid a global copy pause, but doubles serving base memory if implemented literally. On small distilgpt2 this might be affordable; even here no controlled comparison was done. |
| **Shared immutable base + two adapter states with request binding** | **[Recorded]** Plan says adapter buffers; no working engine-level binding found. **[Estimated]** The specific correct design here is a recommendation |≈M+2A+K, rather than two bases | **[Estimated]** Efficient target for compatible engines: requests retain adapter version through all decode steps. Requires scheduler/forward support, GPU lifetime/events and reclamation; not achieved by swapping a PEFT state-dict reference. |
| **Copy-on-write** | **[Recorded]** No explicit project selection discussion found |≈M+live A+new A and retained old versions; pages may copy | **[Estimated]** Can preserve old states only if forward paths use immutable versioned parameters. OS COW alone does not make GPU tensors/version publication safe; gradients/mutation break sharing. More complex than this prototype's lock. |
| **Pause serving / single mutex** | **[Recorded]** Explicit preproposal §2.3, original code, status §1, current `legacy_lock` mode |≈M+A+candidate | **[Estimated]** Easiest exclusion, but serializes requests even between swaps in current legacy implementation. A pause/drain admission gate could allow concurrent steady-state requests while pausing only updates, resembling RW semantics. Original record does not benchmark these variants. |
| **Per-request snapshot** | **[Recorded]** No explicit implemented snapshot-per-request design found |Naive copy≈M+A+concurrent_requests*A+K; sharing immutable versions is cheaper | **[Estimated]** Copying at each request is O(A) latency/bandwidth and only works if computation binds that private snapshot. A version string is not a tensor snapshot; `state_dict()` without clones contains tensor references. |
| **Separate serving processes behind a router** | **[Recorded]** Multi-replica tests/skew are requested in plans/review; report proposes Docker/Kubernetes. No working replicated rollout found |Typically one base/KV footprint per process/replica | **[Estimated]** Stronger failure isolation; roll candidates, health/check digest, canary then shift traffic and drain old workers. Network hop, replicated GPU memory, version skew and deployment control complexity. Useful when availability requirements exceed one process. |
| **vLLM multi-LoRA / runtime reload** | **[Recorded]** Later review asks why not vLLM; independently verified §2. No project A/B with it found |Shared base, adapter cache, KV budgets; engine/config dependent | **[Estimated]** Likely better for GPU batching/replicas/many adapters, but validate supported architectures and reload semantics. InfiniTune still owns training/data/eval/promotion. More integration, much less custom serving-engine work. |
| **LoRAX, S-LoRA, Punica** | **[Recorded]** Independently researched for this answer; no record of original team consideration found |Share base; adapter caching/paging rather than base per adapter | **[Estimated]** Designed for heterogeneous adapter batching/scheduling. Appropriate scale alternative, not a fair claim of superiority without compatible hardware/workload measurements. |
| **Parameter server / artifact store + small update notification** | **[Recorded]** Final §8 explicitly proposes parameter server to address Kafka message-size limits |Artifact store/cache copies; no need for model-sized Kafka frames | **[Estimated]** Keep Kafka for version/control events, fetch immutable artifacts out-of-band. Adds object availability/checksum/retry/caching control; avoids making one Kafka partition the large-weight data plane. |

**[Inferred from code] Whole-path comparison discipline.** Changing W/R serving synchronization does not remove producer filtering, consumer correctness, training labels, export completeness or evaluation validity. Conversely replacing Kafka with REST for publication would not by itself fix a torn snapshot, half-copy failure, or invalid F1 calculation. End-to-end complexity is distributed across the whole chain.

## 13. Is it optimal/scalable? 7B/70B, GPUs, workers, replicas, and many adapters

**[Inferred from code] Current assessment.** The design is understandable and useful for a single-model prototype; no evidence establishes optimality. The main path has one trainer, a single serving model, a Flask process with threads, partition0 weight publication, an unbounded application queue, no transactional weight rollback, and no serving scheduler/admission limits. Real multi-GPU, multi-process and large-adapter behavior is not measured by CPU/tiny-model concurrency tests.

**[Estimated] Base-memory scale, before adapters, KV caches, activations, gradients, optimizer states or allocator reserve:**

| Model | One FP16/BF16 base | One FP32 base | Trainer base + one serving base at16-bit | Trainer base + two serving bases at16-bit |
|---|---:|---:|---:|---:|
|7B |≈14GB|≈28GB|≈28GB|≈42GB|
|70B |≈140GB|≈280GB|≈280GB|≈420GB|

**[Estimated] These are decimal-byte parameter-count approximations**, not measured allocations. Quantization/tensor parallelism change the budget; no such70B system is implemented here. Frozen training weights reduce optimizer storage, but training still needs activation/backpropagation memory. Adapter size scales with rank, adapted dimensions/layers and dtype, not simply total base-model parameter count; one cannot extrapolate the measured3.25MB adapter or140ms smoke timer linearly to70B.

**[Inferred from code] Several GPUs.** Trainer `device_map="auto"` can place layers, but this is not DDP/FSDP/ZeRO or a coordinated training cluster. Inference maps the whole model to one selected device. A model sharded across GPUs needs consistent adapter identity on every shard, collective readiness, synchronized publication and GPU completion/lifetime control. The Python lock alone does not coordinate devices or processes. No explicit CUDA-event/synchronize protocol accompanies swaps; `.to()`/`copy_` and subsequent CPU digest transfers have device-dependent synchronization behavior. CPU timing cannot certify safe cross-stream CUDA execution or true copy duration.

**[Inferred from code] Real concurrent GPU requests.** RW readers can enter simultaneously, but that does not prove model/tokenizer generation is reentrant under every backend or that kernels execute efficiently. HF per-thread `generate` calls are not continuous batching, and KV/activation memory grows with concurrency and context length. The shared tokenizer and engine are not per-request isolated. Long decodes delay writers; new reads queue behind them. Training on the same GPU can cause contention/OOM even with separate model copies and correct serving locks. Add bounded admission and measure GPU memory/latency under actual simultaneous training, generation, and swaps.

**[Inferred from code] Several worker processes/replicas.** `threading.Lock`/`ReadWriteLock` protect only one process's objects. Simply adding Gunicorn workers creates independent models/locks/versions; with this script's initialization inside `if __name__ == "__main__"`, a naive WSGI import can also leave model globals uninitialized. Kafka consumers in the same group split partitions: they do not each receive every update. With all weight frames on partition0, at most one member in that group gets that partition. Each inference replica requires its own update subscription/group or an explicit rollout controller, plus bootstrap recovery and skew checks. Current `latest` listener plus local checkpoint recovery does not guarantee that a fresh machine immediately has the newest adapter.

**[Inferred from code] Many adapters.** There is no per-request tenant/adapter ID selection; the single active state is overwritten. Loading N adapters into a Python dictionary would not create heterogeneous batched inference. Multi-producer use also needs composite `(base_revision,adapter_id,run_id,seq)` identities: current pending maps and response history keyed mainly by step/version can collide across runs, and commit-time ordering needs strengthening. Capacity eviction, version retention and reference lifetime are absent.

**[Inferred from code] Another current synchronization edge.** `checkpoint_watcher_thread` always writes through `router_global`, even if the server runs in `legacy_lock` mode. Combining legacy generation with the directory watcher therefore reintroduces distinct synchronization domains. Enabling both Kafka and watcher updates also creates multiple writer sources without one global promotion/order policy. These CLI combinations need explicit exclusion or a shared serving interface; the default router-only path does not excuse the edge.

**[Estimated] What I would build, in order:**

1. Repair measurement first: make every evaluation fail on missing inference/data, preserve actual predictions, unify F1 and holdouts, stop auto-PASS fallbacks. This protects the whole P→V evidence chain.
2. For the small prototype, use one promotion interface for every writer; version by base/adapter/run/sequence; verify complete immutable candidates, finite tensors and compatibility; bound pending bytes/queue; recheck monotonicity at promotion. Keep the RW design if its measured pause fits the requirement.
3. Prevent half-updated serving: build/validate a standby adapter/model with request-bound versions, or stop admission and restore an old snapshot on failure. Fail closed if restoration fails; don't keep answering with old version metadata on mixed weights.
4. For7B+/many-adapter serving, use a suitable existing LoRA-capable engine with batching/KV management and immutable adapter versions. Publish artifacts to a store; send small authenticated version notifications through Kafka. Separate training GPU capacity from serving when latency matters.
5. For replicas, implement readiness/digest acknowledgements, canary evaluation, staged traffic shift, old-version draining, rollback, and replica-skew observability. For70B, use an engine-supported tensor-parallel deployment and validate cross-rank adapter lifecycle.
6. Benchmark actual same-load legacy/chosen/engine baselines with changed adapter weights, open-loop arrivals, realistic prompt/output lengths, GPU concurrency, failure injection and multiple trials. Report client latency, throughput, model-state integrity and semantic quality separately.

**[Estimated] Why not implement everything now?** Each step adds infrastructure, GPU memory, failure modes and operations. At a single-CPU/class-project scale, transparent constraints and measured pauses can be the right tradeoff. At production multi-tenant/70B scale, the one-process in-place-copy design loses its simplicity advantage because the missing scheduling, rollout and safety machinery becomes mandatory.

## 14. What if copying fails halfway? Exception/OOM, state, and rollback

**[Inferred from code] Prevalidation failure is safe for live tensor contents; mid-copy failure is not transactional.** Key/shape/type checks and most device conversion happen before taking the writer lock, so many bad candidates fail before mutation. But the `copy_` loop mutates live tensors sequentially. If copyj fails after copies1…j−1 succeed, the `finally` releases the writer. Version/run/sequence publication and swap-count increment are after the loop, so they remain old. No backup clone, reverse copy, rollback pointer, or reload of the last good state runs on that exception. [Router][router] lines224–318.

**[Recorded] Isolated reproduction performed2026-11-25 on the current source.** A randomly initialized one-layer GPT-2 with two LoRA tensors was given candidate tensors equal to old+1. The audit patched `torch.Tensor.copy_` to raise on the second copy, invoked the real `router.swap_weights`, caught the error, and read the live adapter. It required no model download, Kafka, or change to production code:

```text
device/runtime: CPU, torch2.10.0+cpu; tiny GPT-2 hidden16, heads2, vocab100
LoRA: r2, alpha4, target c_attn
injected exception: AUDIT injected failure on second adapter tensor copy
copy calls:2; adapter tensors:2
lora_A.weight: equals candidate (changed)
lora_B.weight: equals old state (unchanged)
active_version: v0_base
swap_count:0
write lock released:true
```

**[Recorded] This confirms the half-update scenario for an injected CPU exception.** It does not claim that an actual production OOM happened, nor measure its likelihood. The reproduction script/result/log were saved under the ignored audit scratch directory; the construction and outcome are recorded here so this one document carries the finding. Existing focused tests passed separately, demonstrating that a passing suite does not cover this failure mode.

**[Inferred from code] Runtime aftermath.** The Kafka applier catches the exception, records `applier_error` and stops. `/health` returns503 when streaming is enabled and a background worker error is set. **`/generate` does not gate on that health error**, so the process can continue returning answers from mixed tensors with the **old version label**. A checksum mismatch after an otherwise completed swap is logged, not rolled back. The directory watcher retries/rejects after errors; it also lacks restoration, so retry policy is not rollback.

**[Inferred from code] Digest caveat.** Expected-digest assignment and cache invalidation occur before acquiring the write lock. Concurrent digest reads and multiple writer sources can race with this metadata; the live digest is cached and the post-copy check runs after releasing the writer. These diagnostics are not a transactional state certificate. They also do not reject NaN/Inf values merely because shapes/hashes match. Hashes certify bytes relative to a manifest, not model quality.

**[Estimated] Repair options and cost.** A rollback clone costs anotherO(A) memory and copying; restoration can itself fail and requires refusing requests until state is known good. Immutable candidate adapter/model construction plus request-bound promotion keeps the old version available, with extra adapter or model memory and more complex lifecycle. A separate healthy replica provides process failure isolation at a larger base-memory cost. A robust promotion controller should treat export verification, copy/install, publication, health, requests and evaluation as one state machine with explicit failed/rollback states.

## 15. Results: swap_stress, legacy_lock A/B, conditions, and what was confirmed

### Historical swap_stress observations

**[Recorded] Primary artifact:** [verified smoke manifest][smoke_manifest], stage `swap_stress/concurrent`, plus its [raw20 request records][swap_raw]. Date:2026-10-06 UTC / Oct5 PDT. Runtime/source boundary: Windows CPU,18 logical CPUs, Python3.10.16/torch2.10.0 CPU, distilgpt2 saved IMDb final adapter, concurrency2; manifest base SHA`06e3e17147c8bcb3ef6ebd5a70a5e501b322dcd4` **with dirty/untracked source**, fingerprint `f28aee1cb3f0c2a4ab790eb3997855a0683151e886b6b1d345948b458521c88a`. The enclosing runner spec has max_seq_length64 and seed42. This stage directly invokes the model/router in process rather than HTTP/Kafka; prompt `Review: Excellent film.\nSentiment:`, greedy generation, max_new_tokens6.

| Recorded quantity | Value | Correct interpretation |
|---|---:|---|
|Requests / swaps / concurrency |20 /5 /2 | One small closed-loop/threaded diagnostic |
|Failures / router dropped requests |0 /0 | No captured exceptions in this run |
|Median swap timer |139.9628999934066ms |≈140ms **wait+write**, not isolated copy/lock-held time |
|p95 / maximum swap timer |306.7239999945741ms / same |≈307ms; with5 swaps p95 is effectively maximum |
|Active stage duration |3.405481599998893s | Concurrent operation time; manifest stage duration≈4.37s includes stage work |
|Versions observed |`v0_base`, `stress_1`…`stress_5` | Requests returned these labels |
|Router-reported request p50/p95/p99 |340.39 /549.32 /549.32ms | Historical router percentile indexing, tiny sample; descriptive only |
|Raw-file SHA-256 |`91f567a7a5b2c41850995edebab14b370fbb8badbc7f745fe146e6d5828269d9` | Binds the retained request file, not an independent semantic oracle |

**[Inferred from code] Why “140ms lock-held” is wrong.** The historical router begins its timer **before** `acquire_write` and stops after release. It includes waiting for active readers. [f89b14f] on2026-10-15 separates wait/held/preparation. Context §13.1 still calls the old140/307ms measurement “lock-held”; the audit plan itself identifies that timing defect. There is no way to reconstruct separate copy/wait distributions from the old aggregate.

**[Inferred from code] What the stress workload actually changes.** The original suite obtains `get_peft_model_state_dict(model)` once and repeatedly swaps the **same adapter values** under new tags; those tensors may alias the live state. The current extended suite clones those same values, but still does not create behaviorally different A/B adapters. Thus success/version transitions test synchronization/liveness and attribution plumbing; they are weak evidence against semantically mixed model versions. Raw requests in the verified smoke all returned `positive`. That is recorded normal output, not proof a previously observed garbling incident stopped.

**[Recorded] Other retained small runs, not independent production replications.** `swap_smoke` logs20 requests/5 swaps,0 failures, median161.0681ms/max414.1780ms; `final_smoke_20261006` logs20/5,0 failures, median204.4386ms/max437.4096ms. These use the earlier CPU smoke harness and same general small-model workload. Their variation is why one140ms median is not a guarantee. Their own manifests contain their source/environment records; no standard/full run result is established here.

### Initial unequal-load HTTP A/B

**[Recorded] Source:** [A/B manifest][ab_manifest] and its two raw aggregate JSONs. Windows CPU, distilgpt2 final checkpoint, prompt `Review: Outstanding film with brilliant acting.\nSentiment:`, greedy sentiment configuration, `/generate` at localhost8000; no live updates (`swap_count=0`). Both requests and concurrency differ between arms.

| Mode |Requests|Concurrency|Success/fail|QPS|Client p50/p95/p99 ms|Server p50/p95/p99 ms|
|---|---:|---:|---|---:|---|---|
|Legacy lock|10|2|10/0|.90|2166.77 /2475.44 /2475.44|109.95 /384.85 /384.85|
|Router|20|4|20/0|1.57|2391.22 /2930.81 /2930.81|332.54 /875.16 /875.16|

**[Inferred from code] No+74.4% capacity result follows.** `(1.57/.90)-1≈74.4%` is arithmetic across different concurrency/sample sizes, not an isolated router effect. Both were static-checkpoint runs. Zero observed failures is not zero failure probability. Legacy headers reported `v0_base` despite a loaded `final` adapter, while `/metrics` read a separately initialized router. Legacy internal duration and client latency have different boundaries; neither measures client TTFT.

### Same-checkpoint, equal-load local audit

**[Recorded] Source:** [local audit README][local_audit] and four JSONs, `06e3e17...`, Windows CPU, Python3.10.16/torch2.10.0+cpu/transformers5.5.3/PEFT.18.1. Server restarted between modes, localhost8011, default load-tester prompt,20 requests per arm, no Kafka traffic or live swaps.

|Mode|Concurrency|Success|QPS|Client p95 ms|
|---|---:|---:|---:|---:|
|Router|2|20/20|.80|3219.59|
|Legacy|2|20/20|.88|2481.18|
|Router|4|20/20|1.52|2702.53|
|Legacy|4|20/20|1.70|2729.51|

**[Recorded] Later matched smoke pair.** In [verified smoke][smoke_manifest], both HTTP arms use20 requests, concurrency2 and3 warmup requests; no swaps. Router7.09QPS, client p50/p95/p99=285.93/409.83/431.24ms; legacy8.95QPS,218.07/344.74/369.91ms. An earlier `final_smoke_20261006` pair reverses ordering: router4.41QPS versus legacy3.86QPS. These runs have dirty-source provenance, short closed-loop loads and different host/cache conditions. They establish no stable speedup; p99 fields explicitly mark unreliability on such small samples.

### Current suite/test coverage versus executed evidence

**[Inferred from code] Current `suite_swap_stress` adds a control window, configurable concurrency levels (smoke default2; standard/full default1,2,4,8),100/500 planned swaps for standard/full, separate wait/held timers, returned-version validity checks and a final digest.** The current schema differs from the old executed artifact. Do not present “implemented100/500 swaps” as “executed100/500 swaps.” [Benchmark runner][bench_run] lines1579–1745; [f41b97f] (2026-10-15, Rohan).

**[Recorded] Unit-test reality.** `test_serving_router.py::test_concurrent_generation_during_swap` uses MagicMock generation with4 threads×15 requests and5 swaps. `test_swap_stress.py` contains a timestamp-validity logic check and a one-swap mock-router check; it does **not** execute a real1/2/4/8-worker GPU sweep. The digest test uses a tiny in-memory PEFT GPT-2. The context's attribution of a completed multi-threaded real-state sweep to that test file overstates its contents. The audit's46-test command passed; it validates the particular tests, not unexecuted acceptance benchmarks. [Router tests][router_tests], [stress tests][stress_tests].

**[Recorded] Did garbling stop?** No before/after garbling dataset, load-controlled corruption count, or matching incident reproduction was found. What was confirmed is narrower:20 successful generated responses during five reapplications in a CPU smoke; expected version tags; passing locking/protocol tests; real eight-record Kafka propagation; and this audit's46 passing tests. **[Inferred from code]** Default router read/write exclusion plus complete snapshots removes identified interleavings on successful CPU application, but §14 demonstrates an unhandled partial failure and §13 identifies unsupported configurations/concurrency. There is no basis for claiming a universal “garbled output eliminated” rate.

**[Inferred from code] Whole-path result boundary.** `swap_stress` bypasses P/C/T/Kafka export; HTTP A/B measures R against static S/W state; pipeline smoke exercises P→C→T→E→S→W and version visibility, but not mature task quality; historical V scores evaluate saved adapters. Joining these separate observations into one end-to-end production reliability/quality claim would exceed the evidence.

## 16. Stories from another document: Kafka versus REST, missed demo/extension, atomic pointer swap

**[Recorded] Search scope and results.** The three supplied course reports, all current relevant source/docs, ignored helper/run material, and reachable Git history were searched. No external person's story document was supplied, so the findings concern matches in the project record, not verification of every statement in that unseen document.

| Proposed story | What the record supports | Safe verdict |
|---|---|---|
|**Kafka-versus-REST debate**|Proposal chooses Kafka; status/final explain asynchronous services; REST appears as the user-facing Flask API. No team debate, rejected REST ingestion design, decision log, or participant quote was found.|**[Recorded] Not found in the searched record.** A Kafka transport rationale is not evidence of interpersonal disagreement. |
|**Missed demo or deadline extension**|Proposal gives a12-week plan. No missed-demo account, extension approval, changed course deadline or associated email/issue is present.|**[Recorded] Not found.** Do not turn implementation delays, consumer stalls or future-work tables into a deadline story. |
|**Atomic pointer swap**|The production evaluation plan and old context explicitly describe it; later code/docs correct the semantics. An untracked RL plan repeats the phrase.|**[Recorded] Yes as planned/claimed wording; [Inferred from code] no implemented true pointer-swapped replica/request-bound adapter architecture found.** |

**[Recorded] Exact relevant quotations:**

> “The specific implementation strategies regarding the communication between these distributed services remain subject to investigation.”

— [Preproposal][proposal] §2, p.1. This records an open implementation question, not a Kafka-versus-REST debate.

> “pauses the inference cycle briefly to ensure parameter consistency.”

— Preproposal §2.3, p.1. A recorded consistency/brief-pause design intent.

> “serializes all weight-write and inference-read operations.”

— [Status report][status] §1, p.1, description of the shared threading lock. It does not record one of those operations being outside it.

> “Weeks 8–12 — Framework evaluation and comprehensive benchmarking”

— Preproposal timeline, p.1 (table text with punctuation normalized). No extension is stated.

> “Reads atomic pointer”

> “Atomic Pointer Swap (< 2.0ms)”

> “No mutex or global lock wraps generation!”

— [Production evaluation plan][production_plan] §4.2, lines160–168, added in [aadac4d] (**2026-10-05, Rohan Sharma**). These are planned architecture/performance assertions, not measured implemented behavior.

> “The historical class name is retained for API compatibility. This is a single-model router, not a two-replica double buffer.”

— [Current router][router] lines102–104, correction introduced by [aaaca24] (**2026-10-14, Rohan Sharma**).

**[Recorded] Additional local proposal.** The pre-existing untracked `docs/ImplementationPlan/06_Streaming_Reinforcement_Learning_Master_Implementation_Plan.md`, F-07, calls for “Double-Buffered Atomic Pointer Swap” and `<1ms`. It has no commit hash/author history in this checkout. Its agent report's grand claims and approval wording are not empirical approval/run evidence. Neither file establishes an implemented RL or pointer-swap system.

**[Estimated] Interview use.** Say “We considered brief pauses for consistency; later plans discussed standby buffers, but the implemented router copies one adapter into one model under writer-priority locking.” For a behavioral conflict/deadline story, use a different supported event unless personal evidence is added. The technically defensible path remains P→C→T→export→validated S/W→versioned R→honest V, with the documented gaps above.

## Source register and complete Git history
**[Recorded] Course-document provenance.** All three PDFs list Rohan Sharma, Akshay Mathur, Manas Tiwari, Sparsh Gupta, Aaradhya Goyal and Partha Yashraj. Proposal/status are external supplied files with no repository commit history. PDF compilation metadata is listed only as file provenance. The supplied final report and repository copy have the same SHA-256.
|Document|PDF creation metadata (Pacific time)|SHA-256|Git provenance|
|---|---|---|---|
|[Preproposal][proposal]|2026-02-05 17:38:36 PST|`9d239831755c8f935045ba810663c614635b4f363f3b15be138a76cd29365335`|External user-supplied file; no Git author/commit|
|[Status report][status]|2026-03-23 12:40:56 PDT|`1b10f7ae27c697f5a4498b6a05a3ab4768e22311d06a55488570ece0778dfd12`|External user-supplied file; no Git author/commit|
|[Final report][final]|2026-09-29 21:00:32 PDT|`a66deea58747ec5d810edccbc0d59cd2181e651132453188128c917a53771cad`|Added [aadac4d],2026-10-05,Rohan Sharma; PDF has six named authors|

**[Recorded] File locators.** The following links resolve to absolute local paths. For tracked files, the table gives the last HEAD-lineage commit touching the path, author date and author; it does not attribute every line to that author. Historical changes cited in the answers have their own commits. Ignored local evidence has no Git authorship; source/runtime fingerprints and hashes are stronger than a guessed author.
|Local source path (clickable)|Last tracked change or local-evidence boundary|
|---|---|
|[producer.py][producer]|fbb9ee6 / 2026-10-15T14:40:32-07:00 / Rohan Sharma|
|[trainer.py][trainer]|fbb9ee6 / 2026-10-15T14:40:32-07:00 / Rohan Sharma|
|[inference.py][inference]|fbb9ee6 / 2026-10-15T14:40:32-07:00 / Rohan Sharma|
|[docs/Infinitune_Project_Context.md][context]|d916d31 / 2026-10-15T14:59:04-07:00 / Rohan Sharma|
|[infinitune_colab.ipynb][notebook]|78058f0 / 2026-04-19T00:53:28-07:00 / Rohan Sharma|
|[configs][configs]|Directory locator; see specific configurations/artifacts in the answers.|
|[utils/stream_protocol.py][protocol]|684a84a / 2026-10-15T01:37:36-07:00 / Rohan Sharma|
|[utils/serving_router.py][router]|f043384 / 2026-10-15T03:30:55-07:00 / Rohan Sharma|
|[evaluate.py][evaluate]|fbb9ee6 / 2026-10-15T14:40:32-07:00 / Rohan Sharma|
|[utils/precision_manager.py][precision]|fbb9ee6 / 2026-10-15T14:40:32-07:00 / Rohan Sharma|
|[utils/serving_policy.py][policy]|5c7aa1e / 2026-10-14T23:25:14-07:00 / Rohan Sharma|
|[utils/checkpoint_manager.py][checkpoint]|fbb9ee6 / 2026-10-15T14:40:32-07:00 / Rohan Sharma|
|[reports/env/Rohan_20261014-224253.json][env]|7e70a20 / 2026-10-14T22:43:15-07:00 / Rohan Sharma|
|[reports/local_audit_2026-10-05/README.md][local_audit]|aaaca24 / 2026-10-14T19:56:42-07:00 / Rohan Sharma|
|[run_evaluation.ps1][launcher_ps]|aaaca24 / 2026-10-14T19:56:42-07:00 / Rohan Sharma|
|[run_evaluation.sh][launcher_sh]|aaaca24 / 2026-10-14T19:56:42-07:00 / Rohan Sharma|
|[scripts/colab/start_kafka.sh][kafka_start]|fbb9ee6 / 2026-10-15T14:40:32-07:00 / Rohan Sharma|
|[notebooks/infinitune_colab_v2.ipynb][notebook_v2]|fbb9ee6 / 2026-10-15T14:40:32-07:00 / Rohan Sharma|
|[requirements-eval.txt][requirements_eval]|f043384 / 2026-10-15T03:30:55-07:00 / Rohan Sharma|
|[reports/dataset_census.json][census]|840478e / 2026-10-14T22:49:32-07:00 / Rohan Sharma|
|[utils/eval_metrics_train.py][quant]|66766fe / 2026-10-15T03:08:24-07:00 / Rohan Sharma|
|[utils/eval_qualitative.py][qual]|cadb9b4 / 2026-10-15T02:57:31-07:00 / Rohan Sharma|
|[output/imdb/outputs/run10/metrics_clean.csv][run10]|Ignored/local evidence; no Git commit/author. SHA-256 `2337ba552288fc611dd0cbf95ef2832ef031e7fd6f563b3c4e6fb00262c427f7`.|
|[output/imdb/outputs/run10/offline_metrics.csv][run10_offline]|Ignored/local evidence; no Git commit/author. SHA-256 `19d0c3c75798a1be20388007828b611788f5efebfdc4a7b6c097240123b64d89`.|
|[configs/alpaca_qualitative.yaml][alpaca_config]|66766fe / 2026-10-15T03:08:24-07:00 / Rohan Sharma|
|[utils/holdout.py][holdout]|66766fe / 2026-10-15T03:08:24-07:00 / Rohan Sharma|
|[helper/Docs/Walkthroughs/E2E_Bug_Fixes_&_Bug_Fixes_walkthrough][e2e_walkthrough]|Ignored/local evidence; no Git commit/author. SHA-256 `52a70b9479bf88cef176ae46c624cd4dd9d0155e56e4a4513d0f86674085ad49`.|
|[reports/benchmark_runs/verified_smoke_20261006/server_logs/pipeline_trainer.log][pipeline_trainer]|Ignored/local evidence; no Git commit/author. SHA-256 `37eb874e641be08a9adb1f7580d3494cd01c7b234b597ca7e20589693720c1fa`.|
|[output/e2e/outputs/run5/metrics_clean.csv][e2e_run5]|Ignored/local evidence; no Git commit/author. SHA-256 `0df67f2d6c8c26fff6b5206502a990ced4a84f844c97b8701f186ca4e595014e`.|
|[reports/e2e_evaluation_audit_2026-10-13/README.md][e2e_audit]|a5985df / 2026-10-15T14:16:05-07:00 / Rohan Sharma|
|[docs/ImplementationPlan/04_Benchmark_Implementation_and_Verification_Plan.md][benchmark_plan]|a5985df / 2026-10-15T14:16:05-07:00 / Rohan Sharma|
|[reports/e2e_evaluation_audit_2026-10-13/recalculate.py][e2e_recalc]|a5985df / 2026-10-15T14:16:05-07:00 / Rohan Sharma|
|[reports/claims/CLAIMS.md][claims]|a5985df / 2026-10-15T14:16:05-07:00 / Rohan Sharma|
|[benchmarks/repro_eval.py][repro]|07eebb2 / 2026-10-15T03:16:41-07:00 / Rohan Sharma|
|[benchmarks/streaming_quality.py][stream_quality]|db2e466 / 2026-10-15T03:49:28-07:00 / Rohan Sharma|
|[benchmarks/claims.py][claims_code]|a5985df / 2026-10-15T14:16:05-07:00 / Rohan Sharma|
|[benchmarks/rescore_run.py][rescore]|2c45de9 / 2026-10-15T02:17:36-07:00 / Rohan Sharma|
|[benchmarks/e2e_facts.py][e2e_facts]|cadb9b4 / 2026-10-15T02:57:31-07:00 / Rohan Sharma|
|[docs/Reviews/InfiniTune_Audit_Report.md][audit_review]|a5985df / 2026-10-15T14:16:05-07:00 / Rohan Sharma|
|[output/imdb/checkpoints/distilgpt2__imdb/final][imdb_adapter]|Directory locator; see specific configurations/artifacts in the answers.|
|[output/e2e/checkpoints/gpt2-medium__parquet/run_20260414-220458_974a/final][e2e_adapter]|Directory locator; see specific configurations/artifacts in the answers.|
|[docs/ImplementationPlan/03_Production_Evaluation_and_Metrics_Master_Plan.md][production_plan]|a5985df / 2026-10-15T14:16:05-07:00 / Rohan Sharma|
|[reports/benchmark_runs/verified_smoke_20261006/server_logs/pipeline_inference.log][pipeline_inference]|Ignored/local evidence; no Git commit/author. SHA-256 `1cbed1c75e4c834b366b41178a41ea6ff1244b1b0a209022b4b90a8749339317`.|
|[reports/benchmark_runs/verified_smoke_20261006/run_manifest.json][smoke_manifest]|Ignored/local evidence; no Git commit/author. SHA-256 `741b27ae57f1525e45723642f18462690d744e13b11b47df9cf77ecc881f3658`.|
|[reports/benchmark_runs/verified_smoke_20261006/raw_requests/swap_stress.jsonl][swap_raw]|Ignored/local evidence; no Git commit/author. SHA-256 `91f567a7a5b2c41850995edebab14b370fbb8badbc7f745fe146e6d5828269d9`.|
|[reports/serving_ab/run_manifest.json][ab_manifest]|aa00fc2 / 2026-10-05T18:28:46-07:00 / Rohan Sharma|
|[benchmarks/run.py][bench_run]|fbb9ee6 / 2026-10-15T14:40:32-07:00 / Rohan Sharma|
|[tests/test_serving_router.py][router_tests]|dfc148f / 2026-10-15T00:47:36-07:00 / Rohan Sharma|
|[tests/test_swap_stress.py][stress_tests]|f41b97f / 2026-10-15T01:28:00-07:00 / Rohan Sharma|

**[Recorded] Complete commit inventory.** Sorted by recorded author timestamp; SHA is full-length. Merge/import/stash subjects are preserved. This is every distinct commit reachable by `git log --all` at audit time, including six outside HEAD. No original pre-import history, Git notes or tags were available. The remote heads were checked without changing the checkout.
|Full commit SHA|Author timestamp|Exact author name|Subject|
|---|---|---|---|
|`cefd843506e6585a8f5d7dcaeec0239a6cdb5e00`|2025-09-28T17:18:30-07:00|Rohan Sharma|Added Readme|
|`e7359f64a382a9138881d169a39240d1b8efddd3`|2025-09-28T17:31:14-07:00|Rohan Sharma|Infinitune base level working code imported from the project's repository|
|`c05a962faa6d8f5dd3e5bc1214be27d31d88909a`|2026-02-01T19:04:07-08:00|Manas Tiwari| Added mac requirements and debug logs|
|`a1dffc92b4394a5b20b24a6dfe1e8527a89439fd`|2026-02-08T22:24:39-08:00|Rohan Sharma|Updated Gitignore|
|`2411f339aa6285996cb232509d4fb38c33e3168e`|2026-02-09T13:15:06-08:00|Akshay3119|config file and inference bug fix|
|`4fc81000183ab066693fe84850482b7710583699`|2026-03-18T09:24:10-07:00|Sparshg3011|refactor: Improve Kafka message processing and loss accumulation, and adjust the learning rate.|
|`c6afdd3afa82306f6a5cac822730a87ce9639c92`|2026-03-18T11:07:35-07:00|Rohan Sharma|Basic Filtering code added in producer|
|`0001b283dc1727fddbac4e6cf92bc6887f18893c`|2026-03-19T15:09:18-07:00|Rohan Sharma|Added filtering changes and fixed test mode lifecycle, metrics persistence, and stale Kafka data handling|
|`45272a65db8c1d789429c0a51f1e906cf99a9730`|2026-03-19T17:40:48-07:00|Akshay3119|Added adaptive learning rate and made training evaluation metrics configurable|
|`0bd844f7647a97a2d62b6401f1ecf720a3819b6a`|2026-03-19T19:52:59-07:00|Sparshg3011|feat: Added F1, MCC, Kappa, exact match, gradient norm, and tokens per second metrics to the trainer and plotting utilities|
|`f57cd4696cd3350329cce7c0a6b3e870b0ebd434`|2026-03-29T16:14:08-07:00|Rohan Sharma|Merge pull request #1 from rohang1411/SG/Evaluation-New-Metrics|
|`d87ee532f8b1130f4084cb4085adf77c13e49e46`|2026-03-29T17:48:47-07:00|Akshay3119|refactor: move Evaluator class to a separate utility module for improved maintainability|
|`62c279aadd326166a58c6696bf5237b94b04222c`|2026-03-29T18:03:09-07:00|Rohan Sharma|Feat: Enhance evaluation metrics by adding F1, MCC, Kappa, and exact match support in trainer and configuration files|
|`801f3c58607c614aeba498da65ada264316bbdf7`|2026-03-29T23:01:52-07:00|Akshay3119|feat: add backward transfer metric calculation and tracking to evaluation framework|
|`0eda60b054c34187285b261babaf4d22e058e7a9`|2026-03-29T23:05:41-07:00|Rohan Sharma|index on dev-changes-rs: 62c279a Feat: Enhance evaluation metrics by adding F1, MCC, Kappa, and exact match support in trainer and configuration files|
|`c7ea28b3c7a03fbbcd8ff0f493f48f972112733d`|2026-03-29T23:05:41-07:00|Rohan Sharma|WIP on dev-changes-rs: 62c279a Feat: Enhance evaluation metrics by adding F1, MCC, Kappa, and exact match support in trainer and configuration files|
|`bed75477cc828ef1222a56f8840f03bae511a1a0`|2026-03-29T23:23:08-07:00|Rohan Sharma|Feat: add forgetting, update latency and backward transfer metrics to evaluation framework and configuration files|
|`0463bfffc3c6f29af6cdf04b3b916669b3f3b49a`|2026-03-31T09:57:08-07:00|Sparshg3011|Feat: Add QAFactEval qualitative metric with graph support|
|`87f9c3cd268263a2ad6432d0f6a5fa6fec95652e`|2026-04-01T17:52:10-07:00|Manas Tiwari|added auac metric|
|`281cf4b1c99b0aea33fb54474793bd7d2bc45fb1`|2026-04-01T18:03:46-07:00|mt431|Merge branch 'dev-changes-rs' into MT/AAUC_metric_change|
|`9aa8ff7f416dd5f045caca95c1ce5c61759d07da`|2026-04-01T18:04:01-07:00|mt431|Merge pull request #2 from rohang1411/MT/AAUC_metric_change|
|`49cd30e3fa5bcf2ff4238e45068f5137cb8692c1`|2026-04-01T18:09:50-07:00|Rohan Sharma|Merge branch 'SG/eval-metrics-visualization' of https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework into dev-changes-rs|
|`24b28ad07acbbdc757dec7a9fd61f58299aad94e`|2026-04-04T16:51:28-07:00|Sparshg3011|fix: enable QAFactEval and add it to need_generation gate|
|`b9a2de35e59a73096d9ee0c4b21e0e6e457537fc`|2026-04-11T21:40:53-07:00|Rohan Sharma|Merge pull request #3 from rohang1411/dev-changes-rs|
|`0c364d7e31a50f4f74a61d50c45087fb5e824a6b`|2026-04-11T22:55:57-07:00|Rohan Sharma|feat: add GSM8K and IMDb configurations, evaluation utilities, and update trainer for polymorphic evaluation support|
|`87585150f37f267d70c002a0dc482679333e7d4b`|2026-04-11T23:27:28-07:00|Rohan Sharma|Decoupled Evaluation Added - Checkpoint management system and multiple configuration profiles for qualitative evaluation tasks|
|`33538cbee006c432429d958de956ecd092c87719`|2026-04-11T23:31:37-07:00|Rohan Sharma|docs: enhance README with project branding, status badges, and navigation links|
|`b273c511b6d9edd01fa64d72d2b469abf7a783b4`|2026-04-11T23:50:41-07:00|Rohan Sharma|feat: add fp16 precision support, implement checkpoint manager, and introduce multiple task-specific configuration files.|
|`17d36725b05399ff3faf6f8464d3f67253ee1126`|2026-04-12T00:10:45-07:00|Rohan Sharma|docs: add comprehensive testing guides for all InfiniTune configurations|
|`0b6974fea27b6d7b92063508107ffcbe745cba08`|2026-04-12T00:23:41-07:00|Rohan Sharma|feat: add qualitative and quantitative configuration files for Alpaca, GSM8k, and IMDB datasets and update trainer for improved configuration handling.|
|`500ce530ddc842bf2034f7e37bd20250171c3050`|2026-04-12T00:26:55-07:00|Rohan Sharma|docs: add comprehensive qualitative and quantitative testing guides for GSM8K, IMDB, and Alpaca datasets and update README|
|`ef57177b84df6e20270cf5d44394d908aa5e12d4`|2026-04-12T00:45:21-07:00|Rohan Sharma|feat: add quantitative and qualitative configuration files for gsm8k, imdb, and alpaca datasets|
|`6979851a3c4b6337b9d18326a6db42a3c2e7cfc6`|2026-04-12T01:10:24-07:00|Rohan Sharma|feat: implement qualitative evaluation framework with structural CoT metrics and expanded configuration support|
|`42d9794702ff2fc1c89dff5ebfc6aaacd1d9b867`|2026-04-12T01:26:12-07:00|Rohan Sharma|feat: add multiple task configurations and optimize memory management in trainer and inference modules.|
|`9b5a2e249638ff3eb2a4448e5d89da068ba2fb5c`|2026-04-13T19:01:11-07:00|Rohan Sharma|feat: implement robust checkpoint management, add qualitative evaluation utilities, and modernize training metrics.|
|`1ecd5bc581e5881136e09d964c1e6cd65c95979a`|2026-04-13T22:58:28-07:00|Manas Tiwari|added changes|
|`e4880bcfa5ac882572fe7a818ef21f4f97da947d`|2026-04-13T23:04:09-07:00|Manas Tiwari|colab file changes|
|`76d927d31d23444c0f3432b3e1eb120891eeb58c`|2026-04-14T00:27:35-07:00|Rohan Sharma|feat: enhance evaluation logging with verbose Markdown samples, clean CSV generation, and E2E NLG metrics while improving Kafka consumer reliability in test mode.|
|`4197fa1bb4186a017507dd19ecdbf32056250dfa`|2026-04-14T00:27:49-07:00|Rohan Sharma|Merge branch 'MT/qualitative_debugging' of https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework into MT/qualitative_debugging|
|`0b987169032b13b53b55d0f90b5ca10026324230`|2026-04-14T11:02:36-07:00|Rohan Sharma|feat: add E2E qualitative configuration and update checkpoint output directory in Colab notebook|
|`38d0fb1d9e48047848d871af04f2d9257a756eec`|2026-04-14T11:04:49-07:00|Rohan Sharma|Merge pull request #4 from rohang1411/MT/qualitative_debugging|
|`0311b336b33e968cafeeff17ae3cf4867ab1d422`|2026-04-14T13:03:01-07:00|Rohan Sharma|refactor: modularize training pipeline with new checkpoint, evaluation, and plotting utilities and update notebook integration.|
|`4ffd2aff54ef868de4c64e1152c599c7bd58b3e0`|2026-04-14T13:55:26-07:00|Rohan Sharma|feat: add E2E NLG qualitative configuration for structured data generation tasks|
|`f1406bcb35e27bb40164656d71f4458ea9a0d933`|2026-04-14T17:23:58-07:00|Rohan Sharma|feat: add zero-shot baseline evaluation support and introduce E2E NLG qualitative configuration|
|`ea9cbb9488eabe144d803d3d4d11693e9271a375`|2026-04-14T18:11:02-07:00|Rohan Sharma|feat: add qualitative evaluation suite for E2E NLG structured slot coverage|
|`d785eacdf105754512664364d28526238a0d6d3b`|2026-04-15T00:31:34-07:00|Rohan Sharma|Updated the evaluation logic for E2E Usecase & optmized E2E eval config for speed|
|`ca90937c1773afd200e070827d10d4774a452459`|2026-04-15T00:48:31-07:00|Rohan Sharma|Evaluation Code Memory Optimization by moving the model.generate operation from for loop to CUDA|
|`448a341ddbc72cb1ed51e63fcb0cb2ce1ac3de90`|2026-04-16T01:39:14-07:00|Rohan Sharma|Enhance evaluation framework with label mapping support, improved metrics logging, and updated configuration for qualitative evaluation. Added new utility functions for better handling of dataset labels and refined plotting aesthetics for clarity.|
|`af1f5b554869530e3df81a6573f7a867281d70d7`|2026-04-16T02:05:33-07:00|Rohan Sharma|Update .gitignore to include additional patterns for Python cache files and temporary directories, enhancing project cleanliness and build efficiency.|
|`a3320fddf6f89a08173d1b773b2469a3816c07c4`|2026-04-16T02:07:11-07:00|Rohan Sharma|Merge pull request #5 from rohang1411/qualitative-metrics-changes-rs|
|`026893e25c06f3bc11d03a27362aa4cf7ba54308`|2026-04-17T21:24:22-07:00|Rohan Sharma|feat: implement modular evaluation metrics framework and strategy-based reporting utilities|
|`6b8f6b5dc6b958f61b1d326d7db9ca5a8912c7e2`|2026-04-17T22:03:59-07:00|Rohan Sharma|Merge pull request #6 from rohang1411/qualitative-metrics-changes-rs|
|`ccdcdf9be9153df3516f01c277e2015a146606b3`|2026-04-18T03:48:57-07:00|Rohan Sharma|feat: implement evaluation reporting framework with structured metrics, visualization specs, and automated KPI analysis|
|`3f285c8f72849587dcd94cf32b7a6b6979c27a84`|2026-04-18T14:00:16-07:00|sparsh gupta|Refactor README.md for clarity and formatting|
|`78058f0bb7c05188f13edc33e001f0e5b717dbdd`|2026-04-19T00:53:28-07:00|Rohan Sharma|feat: enhance evaluation framework with configurable evaluation intervals and improved evaluator state management|
|`436670df8e062defe34377e42049c32abce7645a`|2026-04-19T00:53:52-07:00|Rohan Sharma|Merge branch 'qualitative-metrics-changes-rs' of https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework into qualitative-metrics-changes-rs|
|`dd5cd7db1896a6a903eed3e5b4d8a0facc4f193f`|2026-04-19T01:53:45-07:00|Rohan Sharma|Update Infinitune_Project_Context.md to enhance documentation structure and clarity. Added new sections for decoupled evaluation architecture, hierarchical checkpoint management, and various config walkthroughs. Revised existing sections for improved organization and updated use case examples to reflect recent changes in configuration naming conventions.|
|`5085ae60108fd53ff187fc7f2f32fdfcbcfd5d44`|2026-04-21T14:54:22-07:00|Rohan Sharma|Merge pull request #7 from rohang1411/qualitative-metrics-changes-rs|
|`4abdba3e2650a61eacf2cb2cb21ecbf905e41f59`|2026-04-21T16:24:47-07:00|Rohan Sharma|Enhance documentation by adding a new section in README.md for configuration guides and release notes. Update docs/README.md to include a link to the Infinitune v2 Release Notes for a version-oriented summary.|
|`f5c975d73fa8f125fe522164bc04d350fafae44d`|2026-04-21T16:27:28-07:00|Rohan Sharma|Merge pull request #8 from rohang1411/infinitune-v2-changes-rs|
|`b9ed9d2897fe3eaaa50a94b30ff3da16c3de16f6`|2026-04-21T16:28:10-07:00|Rohan Sharma|Merge pull request #9 from rohang1411/qualitative-metrics-changes-rs|
|`e779db953dc3a50aa4cbdd2c43572dd36b0a9e80`|2026-04-21T16:29:40-07:00|Rohan Sharma|Merge pull request #10 from rohang1411/infinitune-v2-changes-rs|
|`b3aa510c72117c716971bdb1ba1994529e5741c6`|2026-06-21T02:07:58-07:00|Rohan Sharma|Update .gitignore to include .ipynb_checkpoints and new documentation directories for ImplementationPlan and AnalysisReports.|
|`c2eea126786db748ec8a182b2be68044a66507bd`|2026-10-05T15:54:55-07:00|Rohan Sharma|fix(eval): resolve phantom class F1 dilution, add other_rate and ECE metrics|
|`eba5261f552696c8f7ac6a3a4b10a58946338271`|2026-10-05T15:56:18-07:00|Rohan Sharma|feat(security): implement signed adapter manifest protocol with safetensors and SHA-256 verification|
|`51d0addf169dc373d8ee464200edf8bbe3d18450`|2026-10-05T16:00:36-07:00|Rohan Sharma|feat(inference): implement atomic double-buffered hot-swap router and lock-free serving|
|`0874db840c3e25101df6df3be15b3661e8b2927a`|2026-10-05T16:03:53-07:00|Rohan Sharma|feat(training): add precision manager with BF16 AMP, FP16 GradScaler, and torch.compile support|
|`377f8e9be9a40f10f0273d1fc5acaf2122e71bde`|2026-10-05T16:05:49-07:00|Rohan Sharma|feat(continual-learning): implement reservoir replay buffer, golden canary regression gate, and drift detection|
|`8a4a230daa64c28b01fcace8bfca2f1c1019345e`|2026-10-05T16:08:10-07:00|Rohan Sharma|feat(benchmarks): add concurrent serving load tester, canary freshness probe, and CL benchmark runner|
|`6036d5e6109d8d72f05ef9dcd4ac081ed42a0b72`|2026-10-05T16:16:07-07:00|Rohan Sharma|feat(streaming): eliminate torn updates via commit markers, close pickle exploit, and add cold-start recovery|
|`aadac4d99972cfc39fc36e9713dc1aa8a8a666f3`|2026-10-05T16:16:41-07:00|Rohan Sharma|docs: add production evaluation master plan, forensic audit reports, and final report|
|`c6cb2365c15de6f2460e70ab2662ebc0b90f2d74`|2026-10-05T17:40:38-07:00|Rohan Sharma|docs: document comprehensive production evaluation, forensic audit, and SLA reference|
|`aa00fc25c4fec075b4cc71e15f7640bd190bd956`|2026-10-05T18:28:46-07:00|Rohan Sharma|fix(eval): reconcile audit findings, ground metrics in real artifacts, and add serving A/B harness|
|`06e3e17147c8bcb3ef6ebd5a70a5e501b322dcd4`|2026-10-05T18:55:34-07:00|Rohan Sharma|docs: purge all remaining fluff, zero-copy claims, and unverified numbers across all chapters|
|`aaaca245b9c6e4f164ee2929de04150f5174544e`|2026-10-14T19:56:42-07:00|Rohan Sharma|feat(eval): add reproducible benchmark harness, web dashboard, and streaming runtime fixes|
|`0dfb728cfdc0c6f74f3e79182e18077cb7ed9619`|2026-10-14T20:00:33-07:00|Rohan Sharma|Merge pull request #11 from rohang1411/evaluation-changes-rs|
|`7e70a2006c16c553bfe9f8e0397ebf9585c68f8d`|2026-10-14T22:43:15-07:00|Rohan Sharma|WP-00: environment and version census|
|`840478e1014219b8f3e67d4198f322bf9e3bf5fb`|2026-10-14T22:49:32-07:00|Rohan Sharma|WP-01: dataset census|
|`8f3c41e4868473f7c1c8990a3d3c238e7353d764`|2026-10-14T22:55:22-07:00|Rohan Sharma|WP-02: deterministic checkpoint ordering and latest|
|`e39cc4855a0b4c1ef7bd037530ecaba9aaac3ade`|2026-10-14T23:00:43-07:00|Rohan Sharma|WP-08: CheckpointManager.load respects precision, revision and device|
|`5c7aa1ed73b53c1c6455a08c204417999cb2e61d`|2026-10-14T23:25:14-07:00|Rohan Sharma|WP-03: inference keeps streaming after cold-start recovery|
|`abb4c36328a7b7f3b97e72b26cef701cff99652a`|2026-10-14T23:29:47-07:00|Rohan Sharma|WP-04: inference listener survives malformed frames|
|`77ccd2d3fc02d614888c0176002d083219d4bafb`|2026-10-14T23:34:14-07:00|Rohan Sharma|WP-05: trainer survives malformed records|
|`eb0c33a4e65e933fe2006ea7a6351d757cb38379`|2026-10-14T23:37:37-07:00|Rohan Sharma|WP-06: StreamFilter fails closed and counts per stage|
|`74d41e6a654c0c7fa30566323700ea0a3e2b2118`|2026-10-15T00:13:26-07:00|Rohan Sharma|WP-07: evaluate.py finds old runs, uses real steps and fails loudly|
|`f89b14f7532c8bce564c8c018a9b60531bbcf502`|2026-10-15T00:18:36-07:00|Rohan Sharma|WP-09: separate lock-wait from lock-held time and nearest-rank percentiles|
|`31afae7de9ca378c0617b91c022a38fbfbb22f4f`|2026-10-15T00:21:25-07:00|Rohan Sharma|WP-21: fix the AAUC definition and add uniform mean helper|
|`d4e89dede586331b85126ef90d6133e287ac7192`|2026-10-15T00:38:39-07:00|Rohan Sharma|WP-10: per-tensor SHA-256, manifest digest, optional HMAC, and monotonic versions|
|`dfc148f0426686e35c93d4a5e0cf6ef00ba66a18`|2026-10-15T00:47:36-07:00|Rohan Sharma|WP-11: adapter-state digest endpoint and live verification|
|`84dfee186ae5e38a385b7e1a9a83f46863e2a6f8`|2026-10-15T01:07:05-07:00|Rohan Sharma|WP-12: Kafka client config passthrough and secret isolation|
|`df490657ef7011b0d49d43548a8e44548aab07c0`|2026-10-15T01:18:05-07:00|Rohan Sharma|WP-13: propagation suite and adapter latency breakdown|
|`8d51404b57c1ac7d0166d61f3c460c03bc579756`|2026-10-15T01:23:13-07:00|Rohan Sharma|WP-14: cold_start suite and checkpoint recovery metrics|
|`f41b97fc1e579c7481c5e5ea720eac137a279e17`|2026-10-15T01:28:00-07:00|Rohan Sharma|WP-15: extend swap_stress with concurrency sweep and version validity|
|`684a84a8ff849dd90c6627f5ff36a4b70e7e880d`|2026-10-15T01:37:36-07:00|Rohan Sharma|WP-16: fault_injection suite with full fault catalogue F01-F16|
|`0960da37a553f3316734904caac947174639ba1a`|2026-10-15T01:48:06-07:00|Rohan Sharma|WP-17: eval_speed suite and sequential vs batched generation|
|`185b49f3306fbd33685ddea438fea516656b1a73`|2026-10-15T02:00:55-07:00|Rohan Sharma|WP-18: offline checkpoint auditing service evaluate.py --watch|
|`9e93726ac5a1533b69cf06ab3531c663d3855151`|2026-10-15T02:08:11-07:00|Rohan Sharma|WP-19: filter_benchmark suite and live no-stall proof|
|`2c45de9afcd00cd30780f4ef6f0809335fe79894`|2026-10-15T02:17:36-07:00|Rohan Sharma|WP-20A: rescore saved imdb run10 checkpoints with bootstrap CIs|
|`51bf99bb23ee6643267d475ceee5d47e4bb8ab4c`|2026-10-15T02:30:52-07:00|Rohan Sharma|docs: update project context with 2026 resume audit, defect resolutions, and empirical results ledger|
|`9425dca0970df38e16c7f1b6fce35d281bbaa20e`|2026-10-15T02:43:54-07:00|Rohan Sharma|WP-22: masking, truncation and clipping tests plus the ablation suite|
|`4969af615ea09b8679f5c88a1feb64c769524bef`|2026-10-15T02:47:25-07:00|Rohan Sharma|WP-23: real ADWIN plus drift detection in the continual suite|
|`cadb9b46bed455d31d20c432e335a7d25ccbfaa1`|2026-10-15T02:57:31-07:00|Rohan Sharma|WP-24: E2E fixed-set before/after with a corrected fact scorer|
|`66766fe2be9b65295808c3138c4f0ed58ef66b76`|2026-10-15T03:08:24-07:00|Rohan Sharma|WP-25: GSM8K and Alpaca fixes plus Qwen suites|
|`07eebb2ac1db672b85dba483832c51cfd372c795`|2026-10-15T03:16:41-07:00|Rohan Sharma|WP-26: resolve_device, half precision on MPS, experimental XPU|
|`5e65c11f4f1974f9fa114131b86b788e5949badb`|2026-10-15T03:22:16-07:00|Rohan Sharma|WP-27: Colab notebook v2 that runs the real framework|
|`f043384054c1e96391665425d914a07862a64f0a`|2026-10-15T03:30:55-07:00|Rohan Sharma|WP-28: split deployment (Colab trains, laptop serves)|
|`db2e4668cc6b96d924037bab2ad65723fdf88e76`|2026-10-15T03:49:28-07:00|Rohan Sharma|WP-20: streaming quality run reproduces offline CI bounds|
|`f0bb1f14490d04a50d17df11301a53b386ed457e`|2026-10-15T03:52:48-07:00|Rohan Sharma|WP-29: evidence ledger mapping every claim to empirical artifacts|
|`c0d6101197caf93e9d07fe07648c5eac37317134`|2026-10-15T04:06:05-07:00|Rohan Sharma|WP-30: align resume claims with empirical evidence|
|`232a8cb54b897a51a0023ff30476c871ca4babcf`|2026-10-15T04:09:57-07:00|Rohan Sharma|WP-31: final cross-suite pass and release verification|
|`fcc1abc3237aa0e02feb63f2a4e44c7f3c8e1fd2`|2026-10-15T04:10:34-07:00|Rohan Sharma|docs: finalize WP-31 completion in project context ledger|
|`13e4f2b964538eb6d4c627dd00f41722882dc8e6`|2026-10-15T09:42:38-07:00|Rohan Sharma|docs: audit and purge unmeasured claims, strictly aligning with CLAIMS.md|
|`bb812e4d77e8ccf7e252bafe1a5edc8054502c2b`|2026-10-15T09:56:09-07:00|Rohan Sharma|Merge pull request #12 from rohang1411/evaluation-changes-rs|
|`a5985df66bce6c53401a8cdfb243fe4a467eebd9`|2026-10-15T14:16:05-07:00|Rohan Sharma|docs: generalize evaluation terminology and purge resume-specific wording across repository|
|`504aad1f08300d948555a72908a3f9f486941066`|2026-10-15T14:17:24-07:00|Rohan Sharma|Merge pull request #13 from rohang1411/evaluation-changes-rs|
|`fbb9ee68a49902e90887d6e64f0d332f1e1edadd`|2026-10-15T14:40:32-07:00|Rohan Sharma|feat(colab): complete Colab integration with split deployment, config overlays, and resilient sync|
|`d916d31b86e6527ae14812e1eec19bc477fe899c`|2026-10-15T14:59:04-07:00|Rohan Sharma|docs: update project context for colab v2 split deployment and config overlays|
|`1b9355180f927a1d8c100c3f1f9bdb44315a8223`|2026-10-15T15:01:40-07:00|Rohan Sharma|Merge pull request #14 from rohang1411/colab-evaluation-changes-rs|

## Couldn't find
**[Recorded] Not found in the available sources/search scope; absence from this record is not proof an event never happened.**

- A saved garbled answer, matching prompt/request ID, corruption denominator, “every few hundred requests” rate, load/concurrency specification, first incident note, or lock-acquisition trace proving that story.
- A recorded Kafka-versus-REST team debate, missed demo, deadline extension, or approval of an extension.
- A measured reason for the exact60-second default or a controlled selection study establishing the rank, alpha, optimizer, LR, dropout or Flask stack as optimal. The proposal does record brief pauses for consistency.
- The original source repository history before the2025 import; individual Git commits for Aaradhya/Partha; a complete per-line personal-authorship record. The final report supplies their team credits.
- An immutable training-code/runtime manifest and exact named accelerator for each historical IMDb/E2E quality result; confirmation that run10 used Kafka rather than its in-process Colab path.
- Genuine full4,000-example current-code rescoring predictions, measured run10 ECE/bootstrap results, or a real full streaming-quality parity run behind the later PASS ledger. Synthetic fallbacks/constant metrics exist in those code paths.
- Reconstructed exact Alpaca qualitative train/eval overlap for an executed run; proof that all evaluators honor the holdout; human-validated full1,484-MR before/after fact scoring.
- A retained timing trace for the reported40-minute→under4-minute evaluation speedup, or a controlled hardware-specific memory trajectory behind the generic25GB→10GB claim. These are report claims, not freshly verified measurements.
- A true two-replica/request-bound immutable-adapter pointer swap, transactional in-place rollback, production quality-gated promotion, or evidence that ADWIN/replay/canary executes in the main Kafka trainer.
- Completed real-GPU swap concurrency,7B/70B, multi-GPU, multi-worker/replica rollout/skew, multi-broker failover,500-swap production reliability or24-hour soak evidence supporting the proposed scale claims.

## Short self-check

- **[Recorded] Coverage:** all16 requested questions have corresponding sections; the P→C→T→export→serving→swap→request→evaluation chain is explicit, including which experiments bypass stages.
- **[Recorded] Provenance:** code paths, immutable historical commits, author dates/names, supplied PDFs, ignored artifact paths/hashes, and external primary-source lookups are distinguished. Recorded claims are not automatically treated as true.
- **[Recorded] Verification:**46 targeted tests passed with4 warnings in51.50s. Command: `.\.venv-eval\Scripts\python.exe -m pytest -q tests/test_serving_router.py tests/test_stream_integrity.py tests/test_stream_protocol_v2.py tests/test_swap_stress.py tests/test_training_core.py tests/test_stream_filter.py tests/test_holdout_split.py tests/test_eval_metrics.py --disable-warnings`. A separate injected second-copy failure left one LoRA tensor new and one old, with old version metadata and the write lock released.
- **[Inferred from code] Claim discipline:** no garbling frequency, universal no-downtime claim, true pointer-swap implementation, validated.8637/.8638 rescore, GPU speedup, or cross-task-forgetting result is inferred from a name, plan, mock test or synthetic output.
- **[Recorded] Changes:** only this interview document is a new reviewable repository deliverable. Production source/configs and historical result files were not edited; pre-existing untracked RL material was preserved. Audit extracts/scripts/logs stay in ignored `scratch/`.

<!-- Absolute local source links and immutable commit links. -->
[proposal]: <C:/Users/rohan/Documents/USC/Courses/CSCI-566 DL/Project/CSCI_566_Pre_Proposal.pdf>
[status]: <C:/Users/rohan/Documents/USC/Courses/CSCI-566 DL/Project/CSCI_566_Status_Report.pdf>
[final]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/docs/Reports/CSCI_566_Final_Report.pdf>
[producer]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/producer.py>
[trainer]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/trainer.py>
[inference]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/inference.py>
[context]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/docs/Infinitune_Project_Context.md>
[notebook]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/infinitune_colab.ipynb>
[configs]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/configs>
[protocol]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/utils/stream_protocol.py>
[router]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/utils/serving_router.py>
[evaluate]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/evaluate.py>
[precision]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/utils/precision_manager.py>
[policy]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/utils/serving_policy.py>
[checkpoint]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/utils/checkpoint_manager.py>
[env]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/reports/env/Rohan_20261014-224253.json>
[local_audit]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/reports/local_audit_2026-10-05/README.md>
[launcher_ps]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/run_evaluation.ps1>
[launcher_sh]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/run_evaluation.sh>
[kafka_start]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/scripts/colab/start_kafka.sh>
[notebook_v2]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/notebooks/infinitune_colab_v2.ipynb>
[requirements_eval]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/requirements-eval.txt>
[census]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/reports/dataset_census.json>
[quant]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/utils/eval_metrics_train.py>
[qual]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/utils/eval_qualitative.py>
[run10]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/output/imdb/outputs/run10/metrics_clean.csv>
[run10_offline]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/output/imdb/outputs/run10/offline_metrics.csv>
[alpaca_config]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/configs/alpaca_qualitative.yaml>
[holdout]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/utils/holdout.py>
[e2e_walkthrough]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/helper/Docs/Walkthroughs/E2E_Bug_Fixes_&_Bug_Fixes_walkthrough>
[pipeline_trainer]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/reports/benchmark_runs/verified_smoke_20261006/server_logs/pipeline_trainer.log>
[e2e_run5]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/output/e2e/outputs/run5/metrics_clean.csv>
[e2e_audit]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/reports/e2e_evaluation_audit_2026-10-13/README.md>
[benchmark_plan]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/docs/ImplementationPlan/04_Benchmark_Implementation_and_Verification_Plan.md>
[e2e_recalc]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/reports/e2e_evaluation_audit_2026-10-13/recalculate.py>
[claims]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/reports/claims/CLAIMS.md>
[repro]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/benchmarks/repro_eval.py>
[stream_quality]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/benchmarks/streaming_quality.py>
[claims_code]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/benchmarks/claims.py>
[rescore]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/benchmarks/rescore_run.py>
[e2e_facts]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/benchmarks/e2e_facts.py>
[audit_review]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/docs/Reviews/InfiniTune_Audit_Report.md>
[imdb_adapter]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/output/imdb/checkpoints/distilgpt2__imdb/final>
[e2e_adapter]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/output/e2e/checkpoints/gpt2-medium__parquet/run_20260414-220458_974a/final>
[production_plan]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/docs/ImplementationPlan/03_Production_Evaluation_and_Metrics_Master_Plan.md>
[pipeline_inference]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/reports/benchmark_runs/verified_smoke_20261006/server_logs/pipeline_inference.log>
[smoke_manifest]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/reports/benchmark_runs/verified_smoke_20261006/run_manifest.json>
[swap_raw]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/reports/benchmark_runs/verified_smoke_20261006/raw_requests/swap_stress.jsonl>
[ab_manifest]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/reports/serving_ab/run_manifest.json>
[bench_run]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/benchmarks/run.py>
[router_tests]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/tests/test_serving_router.py>
[stress_tests]: <C:/Users/rohan/Documents/Projects/Infinitune-Realtime-LLM-Fine-Tuning-Framework/tests/test_swap_stress.py>
[1b93551]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/1b9355180f927a1d8c100c3f1f9bdb44315a8223
[d916d31]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/d916d31b86e6527ae14812e1eec19bc477fe899c
[fbb9ee6]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/fbb9ee68a49902e90887d6e64f0d332f1e1edadd
[504aad1]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/504aad1f08300d948555a72908a3f9f486941066
[a5985df]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/a5985df66bce6c53401a8cdfb243fe4a467eebd9
[bb812e4]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/bb812e4d77e8ccf7e252bafe1a5edc8054502c2b
[13e4f2b]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/13e4f2b964538eb6d4c627dd00f41722882dc8e6
[fcc1abc]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/fcc1abc3237aa0e02feb63f2a4e44c7f3c8e1fd2
[232a8cb]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/232a8cb54b897a51a0023ff30476c871ca4babcf
[c0d6101]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/c0d6101197caf93e9d07fe07648c5eac37317134
[f0bb1f1]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/f0bb1f14490d04a50d17df11301a53b386ed457e
[db2e466]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/db2e4668cc6b96d924037bab2ad65723fdf88e76
[f043384]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/f043384054c1e96391665425d914a07862a64f0a
[5e65c11]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/5e65c11f4f1974f9fa114131b86b788e5949badb
[07eebb2]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/07eebb2ac1db672b85dba483832c51cfd372c795
[66766fe]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/66766fe2be9b65295808c3138c4f0ed58ef66b76
[cadb9b4]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/cadb9b46bed455d31d20c432e335a7d25ccbfaa1
[4969af6]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/4969af615ea09b8679f5c88a1feb64c769524bef
[9425dca]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/9425dca0970df38e16c7f1b6fce35d281bbaa20e
[51bf99b]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/51bf99bb23ee6643267d475ceee5d47e4bb8ab4c
[2c45de9]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/2c45de9afcd00cd30780f4ef6f0809335fe79894
[9e93726]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/9e93726ac5a1533b69cf06ab3531c663d3855151
[185b49f]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/185b49f3306fbd33685ddea438fea516656b1a73
[0960da3]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/0960da37a553f3316734904caac947174639ba1a
[684a84a]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/684a84a8ff849dd90c6627f5ff36a4b70e7e880d
[f41b97f]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/f41b97fc1e579c7481c5e5ea720eac137a279e17
[8d51404]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/8d51404b57c1ac7d0166d61f3c460c03bc579756
[df49065]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/df490657ef7011b0d49d43548a8e44548aab07c0
[84dfee1]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/84dfee186ae5e38a385b7e1a9a83f46863e2a6f8
[dfc148f]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/dfc148f0426686e35c93d4a5e0cf6ef00ba66a18
[d4e89de]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/d4e89dede586331b85126ef90d6133e287ac7192
[31afae7]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/31afae7de9ca378c0617b91c022a38fbfbb22f4f
[f89b14f]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/f89b14f7532c8bce564c8c018a9b60531bbcf502
[74d41e6]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/74d41e6a654c0c7fa30566323700ea0a3e2b2118
[eb0c33a]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/eb0c33a4e65e933fe2006ea7a6351d757cb38379
[77ccd2d]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/77ccd2d3fc02d614888c0176002d083219d4bafb
[abb4c36]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/abb4c36328a7b7f3b97e72b26cef701cff99652a
[5c7aa1e]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/5c7aa1ed73b53c1c6455a08c204417999cb2e61d
[e39cc48]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/e39cc4855a0b4c1ef7bd037530ecaba9aaac3ade
[8f3c41e]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/8f3c41e4868473f7c1c8990a3d3c238e7353d764
[840478e]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/840478e1014219b8f3e67d4198f322bf9e3bf5fb
[7e70a20]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/7e70a2006c16c553bfe9f8e0397ebf9585c68f8d
[0dfb728]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/0dfb728cfdc0c6f74f3e79182e18077cb7ed9619
[aaaca24]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/aaaca245b9c6e4f164ee2929de04150f5174544e
[06e3e17]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/06e3e17147c8bcb3ef6ebd5a70a5e501b322dcd4
[aa00fc2]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/aa00fc25c4fec075b4cc71e15f7640bd190bd956
[c6cb236]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/c6cb2365c15de6f2460e70ab2662ebc0b90f2d74
[aadac4d]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/aadac4d99972cfc39fc36e9713dc1aa8a8a666f3
[6036d5e]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/6036d5e6109d8d72f05ef9dcd4ac081ed42a0b72
[8a4a230]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/8a4a230daa64c28b01fcace8bfca2f1c1019345e
[377f8e9]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/377f8e9be9a40f10f0273d1fc5acaf2122e71bde
[0874db8]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/0874db840c3e25101df6df3be15b3661e8b2927a
[51d0add]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/51d0addf169dc373d8ee464200edf8bbe3d18450
[eba5261]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/eba5261f552696c8f7ac6a3a4b10a58946338271
[c2eea12]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/c2eea126786db748ec8a182b2be68044a66507bd
[b3aa510]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/b3aa510c72117c716971bdb1ba1994529e5741c6
[e779db9]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/e779db953dc3a50aa4cbdd2c43572dd36b0a9e80
[b9ed9d2]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/b9ed9d2897fe3eaaa50a94b30ff3da16c3de16f6
[f5c975d]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/f5c975d73fa8f125fe522164bc04d350fafae44d
[4abdba3]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/4abdba3e2650a61eacf2cb2cb21ecbf905e41f59
[5085ae6]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/5085ae60108fd53ff187fc7f2f32fdfcbcfd5d44
[dd5cd7d]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/dd5cd7db1896a6a903eed3e5b4d8a0facc4f193f
[436670d]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/436670df8e062defe34377e42049c32abce7645a
[78058f0]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/78058f0bb7c05188f13edc33e001f0e5b717dbdd
[3f285c8]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/3f285c8f72849587dcd94cf32b7a6b6979c27a84
[ccdcdf9]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/ccdcdf9be9153df3516f01c277e2015a146606b3
[6b8f6b5]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/6b8f6b5dc6b958f61b1d326d7db9ca5a8912c7e2
[026893e]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/026893e25c06f3bc11d03a27362aa4cf7ba54308
[a3320fd]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/a3320fddf6f89a08173d1b773b2469a3816c07c4
[af1f5b5]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/af1f5b554869530e3df81a6573f7a867281d70d7
[448a341]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/448a341ddbc72cb1ed51e63fcb0cb2ce1ac3de90
[ca90937]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/ca90937c1773afd200e070827d10d4774a452459
[d785eac]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/d785eacdf105754512664364d28526238a0d6d3b
[ea9cbb9]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/ea9cbb9488eabe144d803d3d4d11693e9271a375
[f1406bc]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/f1406bcb35e27bb40164656d71f4458ea9a0d933
[4ffd2af]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/4ffd2aff54ef868de4c64e1152c599c7bd58b3e0
[0311b33]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/0311b336b33e968cafeeff17ae3cf4867ab1d422
[38d0fb1]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/38d0fb1d9e48047848d871af04f2d9257a756eec
[0b98716]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/0b987169032b13b53b55d0f90b5ca10026324230
[4197fa1]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/4197fa1bb4186a017507dd19ecdbf32056250dfa
[76d927d]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/76d927d31d23444c0f3432b3e1eb120891eeb58c
[e4880bc]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/e4880bcfa5ac882572fe7a818ef21f4f97da947d
[1ecd5bc]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/1ecd5bc581e5881136e09d964c1e6cd65c95979a
[9b5a2e2]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/9b5a2e249638ff3eb2a4448e5d89da068ba2fb5c
[42d9794]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/42d9794702ff2fc1c89dff5ebfc6aaacd1d9b867
[6979851]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/6979851a3c4b6337b9d18326a6db42a3c2e7cfc6
[ef57177]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/ef57177b84df6e20270cf5d44394d908aa5e12d4
[500ce53]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/500ce530ddc842bf2034f7e37bd20250171c3050
[0b6974f]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/0b6974fea27b6d7b92063508107ffcbe745cba08
[17d3672]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/17d36725b05399ff3faf6f8464d3f67253ee1126
[b273c51]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/b273c511b6d9edd01fa64d72d2b469abf7a783b4
[33538cb]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/33538cbee006c432429d958de956ecd092c87719
[8758515]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/87585150f37f267d70c002a0dc482679333e7d4b
[0c364d7]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/0c364d7e31a50f4f74a61d50c45087fb5e824a6b
[b9a2de3]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/b9a2de35e59a73096d9ee0c4b21e0e6e457537fc
[24b28ad]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/24b28ad07acbbdc757dec7a9fd61f58299aad94e
[49cd30e]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/49cd30e3fa5bcf2ff4238e45068f5137cb8692c1
[9aa8ff7]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/9aa8ff7f416dd5f045caca95c1ce5c61759d07da
[281cf4b]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/281cf4b1c99b0aea33fb54474793bd7d2bc45fb1
[87f9c3c]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/87f9c3cd268263a2ad6432d0f6a5fa6fec95652e
[0463bff]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/0463bfffc3c6f29af6cdf04b3b916669b3f3b49a
[bed7547]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/bed75477cc828ef1222a56f8840f03bae511a1a0
[c7ea28b]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/c7ea28b3c7a03fbbcd8ff0f493f48f972112733d
[0eda60b]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/0eda60b054c34187285b261babaf4d22e058e7a9
[801f3c5]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/801f3c58607c614aeba498da65ada264316bbdf7
[62c279a]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/62c279aadd326166a58c6696bf5237b94b04222c
[d87ee53]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/d87ee532f8b1130f4084cb4085adf77c13e49e46
[f57cd46]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/f57cd4696cd3350329cce7c0a6b3e870b0ebd434
[0bd844f]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/0bd844f7647a97a2d62b6401f1ecf720a3819b6a
[45272a6]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/45272a65db8c1d789429c0a51f1e906cf99a9730
[0001b28]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/0001b283dc1727fddbac4e6cf92bc6887f18893c
[c6afdd3]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/c6afdd3afa82306f6a5cac822730a87ce9639c92
[4fc8100]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/4fc81000183ab066693fe84850482b7710583699
[2411f33]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/2411f339aa6285996cb232509d4fb38c33e3168e
[a1dffc9]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/a1dffc92b4394a5b20b24a6dfe1e8527a89439fd
[c05a962]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/c05a962faa6d8f5dd3e5bc1214be27d31d88909a
[e7359f6]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/e7359f64a382a9138881d169a39240d1b8efddd3
[cefd843]: https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/commit/cefd843506e6585a8f5d7dcaeec0239a6cdb5e00
