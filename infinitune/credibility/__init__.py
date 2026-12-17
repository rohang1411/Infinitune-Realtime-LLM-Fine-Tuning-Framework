"""The credibility tests: five experiments chosen because a sceptical reviewer would ask for them (docs/ImplementationPlan/06_Credibility_Tests.md).

    baselines        test 2   TF-IDF baselines (IMDb, HuffPost) in the same harness; no GPU
    gsm8k_calibration test 2  the project's GSM8K scorer against lm-evaluation-harness on Qwen2.5-0.5B (4-shot)
    gate_curve       test 4   promote rate against damage level (0 to 40% flipped labels), IMDb and Yelp, rows never used to pick the margin
    propagation      test 5   time from approval to the first answer that names the new version, through a real Kafka broker, 20+ promotions
    clean_stream     test 1   clean HuffPost stream: frozen model vs continual updates vs yearly updates vs gated updates (see streaming/experiment.py design "clean")
    e2e_repro        test 3   GPT-2 medium + LoRA on the full E2E data, beam search, scored the way the LoRA paper reports it

Every result file is written with ``common.write_result`` (status ok / error / not_run, provenance, environment, a report.md) and is ingested into
``reports/studies`` by ``infinitune bench ingest`` like the other studies. A test that has not run has no result file and no number anywhere.
"""
