"""InfiniTune: a local-first fine-tuning suite.

Package layout (plan WP-1.0):

    config      typed, versioned configuration (v1 migration, layered resolution)
    data        sources, format detection, normalization, templates, inspection, splits
    eval        metric registry, task profiles, planner, statistics
    fit         doctor (measure), estimator (static), advisor (verdict and fixes)
    store       run store, event bus, state machine
    train       objectives and the offline LoRA trainer
    service     local HTTP API (FastAPI) plus the static web UI
    cli         the ``infinitune`` command

The legacy top-level scripts (``trainer.py``, ``producer.py``, ``inference.py``,
``evaluate.py``) keep working; see ``utils/`` for the streaming runtime.
"""

__version__ = "0.2.0"
