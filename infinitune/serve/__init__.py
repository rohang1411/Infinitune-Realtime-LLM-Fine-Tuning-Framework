"""Serving: backend interface, micro-batching, canary/shadow routing, OpenAI-compatible API, Prometheus metrics.

Implemented and tested: the interface, the micro-batcher (with a fake backend), routing, the HTTP API, metrics, and a real
PEFT/CPU backend smoke-tested on a small model. vLLM and llama.cpp backends (``remote_backends``) drive a running server over its
OpenAI-compatible API and are tested against a FAKE server only, never against the real engines. NOT implemented: an MLX backend, and
any throughput claim: the micro-batching benefit on real models is NOT MEASURED here.
"""

from infinitune.serve.backend import AdapterRejected, GenRequest, GenResult, ServingBackend  # noqa: F401
from infinitune.serve.batcher import MicroBatcher  # noqa: F401
from infinitune.serve.router import AdapterRouter  # noqa: F401
from infinitune.serve.api import create_serving_app  # noqa: F401
