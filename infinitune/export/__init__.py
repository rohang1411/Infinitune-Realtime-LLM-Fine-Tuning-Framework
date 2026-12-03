"""Export: adapter bundles with a verifiable manifest, compatibility checks before serving, model cards, Modelfile text.

Implemented and tested here: adapter bundle + digest verification, compatibility checks, model-card rendering, license
screening, Ollama Modelfile text. NOT implemented or NOT RUN here: merged-weight export, GGUF/MLX conversion (need llama.cpp
and Apple hardware), real Hub upload (outward-facing: it needs an explicit confirm and was never executed).
"""

from infinitune.export.adapter import AdapterBundle, export_adapter, ollama_modelfile, push_to_hub, verify_adapter  # noqa: F401
from infinitune.export.card import LicenseProblem, render_model_card, screen_licenses  # noqa: F401
from infinitune.export.compat import CompatIssue, check_adapter_compat  # noqa: F401
