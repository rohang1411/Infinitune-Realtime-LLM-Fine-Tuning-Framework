"""One-command benchmark presets: train -> generate on held-out rows -> score -> compare with the untuned base model.

``infinitune bench list|run|all``. Every number in a result file comes from a model that ran on this machine; a step that cannot run
is recorded as ``status: error`` with the reason, never filled in.
"""
from infinitune.bench.presets import PRESETS, Preset, build_config, get_preset, quick_variant  # noqa: F401
from infinitune.bench.runner import run_preset  # noqa: F401
