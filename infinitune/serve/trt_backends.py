"""TensorRT-LLM backends: ``trtllm-serve`` (OpenAI-compatible) and Triton Inference Server with the TensorRT-LLM backend.

NOT RUN: neither class has been run against a real TensorRT-LLM or Triton server. Both need an NVIDIA GPU with a TensorRT-LLM install or the
Triton container (``nvcr.io/nvidia/tritonserver:<release>-trtllm-python-py3``), which needs Docker; a free Colab VM has no Docker, so the
realistic place to run them is a rented GPU box. They are tested against fake HTTP servers that implement the documented request shapes
(``tests/test_trt_backends.py``), so the first real run may need field-name fixes for a given release. Configuration examples and the steps to
stand a server up are in ``configs/serving/tensorrt_llm/``.

* ``TrtllmServeBackend``: ``trtllm-serve MODEL --config lora.yaml`` serves ``/v1/completions`` and ``/v1/chat/completions``. LoRA is chosen
  per request with ``lora_request: {lora_name, lora_int_id, lora_path}`` in the request body (TensorRT-LLM LoRA docs). Each adapter version
  gets a stable integer id here; the server loads the adapter from ``lora_path`` on first use and caches it (``lora_config.max_loras``).
* ``TritonTrtllmBackend``: Triton's generate extension (``POST /v2/models/<model>/generate``, ``.../generate_stream`` for SSE). Two request
  dialects: ``ensemble`` (the classic ``tensorrtllm_backend`` ensemble: ``text_input``, ``max_tokens``, ``temperature``, ``top_p``,
  ``stop_words``, ``lora_task_id``; output ``text_output``) and ``llmapi`` (the newer LLM-API model: ``sampling_param_*`` fields). LoRA with
  Triton uses adapters converted by TensorRT-LLM's ``hf_lora_convert.py`` and placed in ``lora_prefetch_dir/<task_id>/`` before the server
  starts (``model.lora_weights.npy``, ``model.lora_config.npy``); ``apply_adapter`` therefore checks the bundle, looks for the converted
  files and maps the version to that task id, and refuses with the exact conversion step when they are missing.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

from infinitune.serve.backend import AdapterRejected, GenRequest, GenResult
from infinitune.serve.remote_backends import OpenAICompatBackend


def stable_lora_id(version: str) -> int:
    """A positive 31-bit id that is the same for a version name on every run (TensorRT-LLM counts adapters by this id)."""
    return (zlib.crc32(version.encode("utf-8")) & 0x7FFFFFFF) or 1


class TrtllmServeBackend(OpenAICompatBackend):
    name = "trtllm-serve"

    def _register(self, version: str, uri: str) -> None:
        d = Path(uri)
        if not (d / "adapter_config.json").is_file():
            raise AdapterRejected("trtllm-serve loads a Hugging Face PEFT adapter folder (adapter_config.json + adapter_model.safetensors); this bundle has none")

    def _model_for(self, req: GenRequest) -> str:
        super()._model_for(req)                                 # unknown version -> KeyError
        return self.alias                                       # the adapter goes in lora_request, the model name stays the base

    def _payload(self, req: GenRequest, stream: bool = False) -> Dict[str, Any]:
        p = super()._payload(req, stream)
        if req.adapter and req.adapter not in (None, "promoted") and req.adapter in self._adapters:
            p["lora_request"] = {"lora_name": req.adapter, "lora_int_id": stable_lora_id(req.adapter), "lora_path": str(Path(self._adapters[req.adapter]["uri"]).resolve())}
        return p


DIALECTS: Dict[str, Dict[str, Optional[str]]] = {
    "ensemble": {"max_tokens": "max_tokens", "temperature": "temperature", "top_p": "top_p", "stop": "stop_words", "lora": "lora_task_id",
                 "exclude_input": None, "stream_flag": "stream", "min_tokens": "min_length"},
    "llmapi": {"max_tokens": "sampling_param_max_tokens", "temperature": "sampling_param_temperature", "top_p": "sampling_param_top_p",
               "stop": "sampling_param_stop", "lora": None, "exclude_input": "sampling_param_exclude_input_from_output", "stream_flag": "streaming",
               "min_tokens": "sampling_param_min_tokens"},
}


class TritonTrtllmBackend(OpenAICompatBackend):
    """Triton + TensorRT-LLM over the generate extension. ``triton_model`` is the Triton model name (``ensemble`` or ``tensorrt_llm``)."""

    name = "triton-trtllm"

    def __init__(self, base_url: str, *, base_model: str, triton_model: str = "ensemble", dialect: str = "ensemble",
                 lora_prefetch_dir: Optional[str] = None, **kw: Any):
        super().__init__(base_url, base_model=base_model, **kw)
        if dialect not in DIALECTS:
            raise ValueError(f"dialect must be one of {sorted(DIALECTS)}")
        self.triton_model, self.dialect, self.fields = triton_model, dialect, DIALECTS[dialect]
        self.lora_prefetch_dir = Path(lora_prefetch_dir) if lora_prefetch_dir else None
        self._task_ids: Dict[str, int] = {}

    # ---- control plane
    def _register(self, version: str, uri: str) -> None:
        if self.fields["lora"] is None:
            raise AdapterRejected("the llmapi Triton model takes no per-request LoRA here; use the ensemble dialect with a LoRA-enabled engine, or trtllm-serve")
        tid = stable_lora_id(version)
        converted = [Path(uri) / "trtllm", (self.lora_prefetch_dir / str(tid)) if self.lora_prefetch_dir else None]
        found = next((d for d in converted if d is not None and (d / "model.lora_weights.npy").is_file() and (d / "model.lora_config.npy").is_file()), None)
        if found is None:
            raise AdapterRejected(
                f"Triton's TensorRT-LLM backend needs the adapter converted first: python TensorRT-LLM/examples/hf_lora_convert.py -i {uri} -o "
                f"<lora_prefetch_dir>/{tid} --storage-type float16, then start the server with lora_prefetch_dir set (task id {tid} for version {version!r})")
        self._task_ids[version] = tid

    def health(self) -> Dict[str, Any]:
        try:
            self._call("/v2/health/ready", method="GET")
            ok, err = True, None
        except Exception as exc:                                  # noqa: BLE001 - health reports, it does not raise
            ok, err = False, f"{type(exc).__name__}: {exc}"[:200]
        return {"ok": ok, "backend": self.name, "base_url": self.base_url, "triton_model": self.triton_model, "dialect": self.dialect,
                "adapters": self.versions(), **({"error": err} if err else {})}

    # ---- requests
    def _text(self, req: GenRequest) -> str:
        """The generate route takes raw text: chat messages are flattened (no chat template is applied; send prompts already templated)."""
        if req.messages is None:
            return req.prompt or ""
        return "\n".join(f"{m['role']}: {m['content']}" for m in req.messages) + "\nassistant:"

    def _payload(self, req: GenRequest, stream: bool = False) -> Dict[str, Any]:
        f = self.fields
        self._model_for(req)                                           # unknown version -> KeyError
        p: Dict[str, Any] = {"text_input": self._text(req), f["max_tokens"]: req.max_new_tokens, f["temperature"]: req.temperature, f["top_p"]: req.top_p}
        if f["exclude_input"]:
            p[f["exclude_input"]] = True
        if stream and f["stream_flag"]:
            p[f["stream_flag"]] = True
        if req.stop and f["stop"]:
            p[f["stop"]] = list(req.stop)
        if req.ignore_eos and f["min_tokens"]:
            p[f["min_tokens"]] = req.max_new_tokens
        if req.adapter and req.adapter not in (None, "promoted") and f["lora"]:
            p[f["lora"]] = self._task_ids[req.adapter]
        return p

    def _one(self, req: GenRequest) -> GenResult:
        try:
            r = self._call(f"/v2/models/{self.triton_model}/generate", self._payload(req))
        except KeyError:
            raise
        except Exception as exc:                                       # noqa: BLE001 - one failed request must not fail its whole batch
            return GenResult(text="", prompt_tokens=0, completion_tokens=0, adapter=req.adapter, error=f"{type(exc).__name__}: {exc}"[:300])
        text = _text_output(r)
        if text is None:
            return GenResult(text="", prompt_tokens=0, completion_tokens=0, adapter=req.adapter, error=f"no text_output in Triton's answer: {str(r)[:200]}")
        return GenResult(text=text, prompt_tokens=0, completion_tokens=len(text.split()), finish_reason="length", adapter=req.adapter)   # Triton reports no token usage here: completion_tokens is a WORD count

    def stream(self, request: GenRequest) -> Iterator[str]:
        resp = self._call(f"/v2/models/{self.triton_model}/generate_stream", self._payload(request, stream=True), stream=True)
        with resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                try:
                    piece = _text_output(json.loads(line[5:].strip()))
                except ValueError:
                    continue
                if piece:
                    yield piece


def _text_output(r: Any) -> Optional[str]:
    if not isinstance(r, dict):
        return None
    v = r.get("text_output")
    if isinstance(v, list):
        v = v[0] if v else ""
    return v if isinstance(v, str) else None
