"""Backends that drive an already-running inference server over its OpenAI-compatible HTTP API: vLLM, llama.cpp ``llama-server``,
Ollama and anything else that speaks ``/v1/chat/completions``.

What is and is not verified: these classes are tested against a fake server that implements the documented endpoints. They have
NOT been run against a real vLLM, llama.cpp or Ollama (none is installed on the development machine), so adapter-loading
details are written from those projects' documentation and may need adjusting for a given server version. Throughput is not
measured. The control plane (digest check, compatibility check, versions) runs here, before anything is sent to the server.

* ``VllmBackend``: needs the server started with ``--enable-lora`` and ``VLLM_ALLOW_RUNTIME_LORA_UPDATING=True``; adapters are
  loaded through ``POST /v1/load_lora_adapter`` and addressed by name in the ``model`` field.
* ``LlamaCppBackend``: llama.cpp loads LoRA adapters (GGUF) when the server starts (``--lora FILE``); at run time it can only
  rescale them (``POST /lora-adapters``). ``apply_adapter`` therefore matches the adapter path against the server's list and
  refuses with the exact restart flag when it is not loaded.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from infinitune.export.adapter import verify_adapter
from infinitune.export.compat import check_adapter_compat
from infinitune.serve.backend import AdapterRejected, GenRequest, GenResult, ServingBackend


class ServerError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"server answered {status}: {message}")
        self.status = status


class OpenAICompatBackend(ServingBackend):
    name = "openai-compat"
    continuous_batching = True            # the server schedules its own batches: the API dispatches each request at once (see serve/dispatch.py)

    def __init__(self, base_url: str, *, base_model: str, api_key: Optional[str] = None, timeout: float = 120.0, retries: int = 2, workers: int = 16,
                 base_model_alias: Optional[str] = None, serving_info: Optional[Dict[str, Any]] = None):
        self.base_url = base_url.rstrip("/")
        self.base_model = base_model
        self.api_key = api_key
        self.timeout, self.retries = timeout, retries
        self.alias = base_model_alias or base_model          # what the server calls the base model
        self.serving_info = serving_info or {}
        self._adapters: Dict[str, Dict[str, Any]] = {}
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="remote-gen")

    # ---- http
    def _headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _call(self, path: str, payload: Optional[Any] = None, *, method: str = "POST", stream: bool = False, want_json: bool = True):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        last: Optional[Exception] = None
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(self.base_url + path, data=data, method=method, headers=self._headers())
            try:
                resp = urllib.request.urlopen(req, timeout=self.timeout)                         # noqa: S310 - the operator chose base_url
                if stream:
                    return resp
                body = resp.read().decode("utf-8")
                return json.loads(body or "null") if want_json else body        # vLLM's adapter endpoints answer 200 with a plain sentence
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", "replace")[:300]
                if exc.code < 500 and exc.code != 429:
                    raise ServerError(exc.code, body) from exc                                  # a client error will not get better on retry
                last = ServerError(exc.code, body)
            except (urllib.error.URLError, OSError) as exc:
                last = exc
            time.sleep(min(0.2 * 2 ** attempt, 2.0))
        raise ConnectionError(f"{self.base_url}{path} failed after {self.retries + 1} attempts: {last}")

    # ---- control plane
    def _check_bundle(self, uri: str, digest: Optional[str]) -> Dict[str, Any]:
        d = Path(uri)
        problems = verify_adapter(d)
        if problems:
            raise AdapterRejected("adapter bundle failed verification: " + "; ".join(problems))
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        if digest:
            have = (manifest.get("files") or {}).get("adapter_model.safetensors", {}).get("sha256")
            if have != digest:
                raise AdapterRejected("adapter weights digest does not match the digest the registry recorded")
        fatal = [i for i in check_adapter_compat(manifest, {"base_model": self.base_model, **self.serving_info}) if i.fatal]
        if fatal:
            raise AdapterRejected("; ".join(f"{i.code}: {i.message}" for i in fatal))
        return manifest

    def apply_adapter(self, version: str, uri: str, digest: Optional[str] = None, *, pin: bool = False) -> None:
        manifest = self._check_bundle(uri, digest)
        self._register(version, uri)
        self._adapters[version] = {"manifest": manifest, "uri": uri, "loaded_at": time.time()}

    def _register(self, version: str, uri: str) -> None:
        """Engines that need no explicit load (the adapter is already known to the server under ``version``)."""

    def versions(self) -> List[str]:
        return list(self._adapters)

    def health(self) -> Dict[str, Any]:
        try:
            self._call("/v1/models", method="GET")
            ok, err = True, None
        except Exception as exc:                              # noqa: BLE001 - health reports, it does not raise
            ok, err = False, f"{type(exc).__name__}: {exc}"[:200]
        return {"ok": ok, "backend": self.name, "base_url": self.base_url, "adapters": self.versions(), **({"error": err} if err else {})}

    # ---- generation
    def _model_for(self, req: GenRequest) -> str:
        if req.adapter and req.adapter not in (None, "promoted"):
            if req.adapter not in self._adapters:
                raise KeyError(req.adapter)
            return req.adapter
        return self.alias

    def _payload(self, req: GenRequest, stream: bool = False) -> Dict[str, Any]:
        p: Dict[str, Any] = {"model": self._model_for(req), "max_tokens": req.max_new_tokens, "temperature": req.temperature, "top_p": req.top_p, "stream": stream}
        if req.stop:
            p["stop"] = list(req.stop)
        if req.ignore_eos:
            p["ignore_eos"] = True                            # vLLM and llama.cpp's server accept it; it fixes the output length
        if req.messages is not None:
            p["messages"] = req.messages
        else:
            p["prompt"] = req.prompt or ""
        return p

    def _one(self, req: GenRequest) -> GenResult:
        chat = req.messages is not None
        try:
            r = self._call("/v1/chat/completions" if chat else "/v1/completions", self._payload(req))
        except KeyError:
            raise
        except Exception as exc:                              # noqa: BLE001 - one failed request must not fail its whole batch
            return GenResult(text="", prompt_tokens=0, completion_tokens=0, adapter=req.adapter, error=f"{type(exc).__name__}: {exc}"[:300])
        ch = (r.get("choices") or [{}])[0]
        text = ch["message"]["content"] if chat else ch.get("text", "")
        u = r.get("usage") or {}
        return GenResult(text=text or "", prompt_tokens=int(u.get("prompt_tokens", 0)), completion_tokens=int(u.get("completion_tokens", 0)),
                         finish_reason=ch.get("finish_reason") or "stop", adapter=req.adapter)       # time to first token needs streaming; not measured here

    def submit_one(self, req: GenRequest):
        """One request, sent at once on the worker pool (``workers`` bounds how many are in flight to the server)."""
        self._model_for(req)                                  # unknown adapter: refused here, before anything is sent
        return self._pool.submit(self._one, req)

    def generate_batch(self, requests: List[GenRequest]) -> List[GenResult]:
        for r in requests:
            self._model_for(r)                                # unknown adapter: fail the batch before any request is sent
        return list(self._pool.map(self._one, requests))     # the server batches continuously; we only fan out

    def stream(self, request: GenRequest) -> Iterator[str]:
        resp = self._call("/v1/chat/completions" if request.messages is not None else "/v1/completions", self._payload(request, stream=True), stream=True)
        with resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    return
                try:
                    ch = (json.loads(body).get("choices") or [{}])[0]
                except ValueError:
                    continue
                piece = (ch.get("delta") or {}).get("content") or ch.get("text") or ""
                if piece:
                    yield piece

    def close(self) -> None:
        self._pool.shutdown(wait=False)


class VllmBackend(OpenAICompatBackend):
    name = "vllm"

    def _register(self, version: str, uri: str) -> None:
        try:
            self._call("/v1/load_lora_adapter", {"lora_name": version, "lora_path": str(uri)}, want_json=False)
        except ServerError as exc:
            hint = " (start vLLM with --enable-lora and VLLM_ALLOW_RUNTIME_LORA_UPDATING=True)" if exc.status in (400, 404) else ""
            raise AdapterRejected(f"vLLM refused to load the adapter: {exc}{hint}") from exc

    def unload(self, version: str) -> None:
        self._call("/v1/unload_lora_adapter", {"lora_name": version}, want_json=False)
        self._adapters.pop(version, None)


class LlamaCppBackend(OpenAICompatBackend):
    name = "llama.cpp"

    def _register(self, version: str, uri: str) -> None:
        gguf = [p for p in Path(uri).glob("*.gguf")] if Path(uri).is_dir() else ([Path(uri)] if str(uri).endswith(".gguf") else [])
        if not gguf:
            raise AdapterRejected("llama.cpp needs a GGUF LoRA adapter; convert the adapter with llama.cpp's convert_lora_to_gguf.py and pass the .gguf file (or a folder that contains it)")
        try:
            listed = self._call("/lora-adapters", method="GET")
        except (ServerError, ConnectionError) as exc:
            raise AdapterRejected(f"cannot list llama.cpp adapters: {exc}") from exc
        want = {str(p.resolve()).lower() for p in gguf} | {p.name.lower() for p in gguf}
        entry = next((a for a in listed or [] if str(a.get("path", "")).lower() in want or Path(str(a.get("path", ""))).name.lower() in want), None)
        if entry is None:
            raise AdapterRejected(f"llama.cpp loads LoRA adapters at start-up: restart llama-server with `--lora {gguf[0]}` (it is not in the server's list now)")
        self._call("/lora-adapters", [{"id": a["id"], "scale": 1.0 if a["id"] == entry["id"] else 0.0} for a in listed])
