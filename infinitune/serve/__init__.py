"""Serving: backend interface, micro-batching or direct dispatch, canary/shadow routing, OpenAI-compatible API, Prometheus metrics,
an open-loop load generator (``loadtest``) and a serving capacity estimate (``capacity``).

Implemented and tested: the interface, the micro-batcher and direct dispatcher (with fake and simulated backends), routing, the HTTP
API, metrics, the load generator and capacity calibration against a SIMULATED engine, and a real PEFT/CPU backend smoke-tested on a
small model. vLLM and llama.cpp backends (``remote_backends``) and TensorRT-LLM / Triton backends (``trt_backends``) are tested
against FAKE servers only, never against the real engines. NOT implemented: an MLX backend. NOT MEASURED: any throughput, latency or
QPS-at-SLO figure on real hardware; ``capacity`` returns estimates, not measurements.
"""

from infinitune.serve.backend import AdapterRejected, GenRequest, GenResult, ServingBackend  # noqa: F401
from infinitune.serve.batcher import MicroBatcher  # noqa: F401
from infinitune.serve.router import AdapterRouter  # noqa: F401
from infinitune.serve.api import create_serving_app  # noqa: F401
