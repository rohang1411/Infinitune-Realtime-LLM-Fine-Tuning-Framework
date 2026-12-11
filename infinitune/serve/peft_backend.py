"""A real backend: HF transformers + PEFT, multi-adapter with an LRU, left-padded batches grouped per adapter.

It is the reference engine (CPU/GPU, correct, not fast). Production throughput belongs to vLLM / llama.cpp backends, which are NOT
implemented here. An adapter is only loaded after its bundle digest, its base model and its template hash have been checked.
"""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from infinitune.export import check_adapter_compat, verify_adapter
from infinitune.serve.backend import AdapterRejected, GenRequest, GenResult, ServingBackend




def _truncate_at_stop(text: str, stops) -> tuple[str, bool]:
    cut = min((text.find(s) for s in stops if s and s in text), default=-1)
    return (text[:cut], True) if cut >= 0 else (text, False)


class _FirstTokenClock:
    """Records when ``generate`` produced its first new token: a stopping criterion is called once per generated step and never stops anything.
    (Before this, the batch's mean time per token was reported as time to first token, which it is not.)"""

    def __init__(self):
        self.at: Optional[float] = None

    def criteria(self):
        from transformers import StoppingCriteria, StoppingCriteriaList
        clock = self

        class _C(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                import torch
                if clock.at is None:
                    clock.at = time.perf_counter()
                return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        return StoppingCriteriaList([_C()])


class PeftBackend(ServingBackend):
    name = "peft"

    def __init__(self, base_model: str, *, engine=None, device: str = "cpu", dtype: str = "float32", max_adapters: int = 4, revision: Optional[str] = None,
                 max_seq_length: int = 512, max_lora_rank: Optional[int] = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from infinitune.data.templates import TemplateEngine
        self.base_model, self.device, self.max_adapters, self.max_lora_rank = base_model, device, max_adapters, max_lora_rank
        self.tok = AutoTokenizer.from_pretrained(base_model, revision=revision)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        dt = getattr(torch, dtype)
        self.model = AutoModelForCausalLM.from_pretrained(base_model, revision=revision, torch_dtype=dt).to(device).eval()
        self.engine = engine or TemplateEngine(self.tok, max_seq_length=max_seq_length)
        self._peft = None                                   # PeftModel once the first adapter is loaded
        self._adapters: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._lock = threading.RLock()
        self._pinned: set = set()

    # ------------------------------------------------------------------ adapters

    def apply_adapter(self, version: str, uri: str, digest: Optional[str] = None, *, pin: bool = False) -> None:
        from peft import PeftModel
        d = Path(uri)
        problems = verify_adapter(d)
        if problems:
            raise AdapterRejected("adapter bundle failed verification: " + "; ".join(problems))
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        if digest:
            have = (manifest.get("files") or {}).get("adapter_model.safetensors", {}).get("sha256")
            if have != digest:
                raise AdapterRejected("adapter weights digest does not match the digest the registry recorded")
        serving = {"base_model": self.base_model, "template_hash": self.engine.template_hash, "max_lora_rank": self.max_lora_rank}
        fatal = [i for i in check_adapter_compat(manifest, serving) if i.fatal]
        if fatal:
            raise AdapterRejected("; ".join(f"{i.code}: {i.message}" for i in fatal))
        with self._lock:
            if version in self._adapters:
                return
            while len(self._adapters) >= self.max_adapters:
                victim = next((v for v in self._adapters if v not in self._pinned), None)
                if victim is None:
                    raise AdapterRejected(f"all {self.max_adapters} adapter slots are pinned; unpin one or raise max_adapters")
                self._evict(victim)
            if self._peft is None:
                self._peft = PeftModel.from_pretrained(self.model, str(d), adapter_name=version, is_trainable=False)
            else:
                self._peft.load_adapter(str(d), adapter_name=version, is_trainable=False)
            self._peft.eval()
            self._adapters[version] = {"manifest": manifest, "loaded_at": time.time()}
            if pin:
                self._pinned.add(version)

    def _evict(self, version: str) -> None:
        try:
            self._peft.delete_adapter(version)
        except Exception:                                    # noqa: BLE001 - peft versions differ on this call
            pass
        self._adapters.pop(version, None)
        self._pinned.discard(version)

    def versions(self) -> List[str]:
        with self._lock:
            return list(self._adapters)

    def health(self) -> Dict[str, Any]:
        return {"ok": True, "backend": self.name, "base_model": self.base_model, "device": self.device, "adapters": self.versions(), "template_hash": self.engine.template_hash}

    # ------------------------------------------------------------------ generation

    def _inputs(self, req: GenRequest) -> List[int]:
        return self.engine.generation_prompt_ids(req.messages if req.messages is not None else (req.prompt or ""))

    def _gen_kwargs(self, req: GenRequest) -> Dict[str, Any]:
        kw: Dict[str, Any] = {"max_new_tokens": req.max_new_tokens, "pad_token_id": self.tok.pad_token_id}
        if req.ignore_eos:
            kw["min_new_tokens"] = req.max_new_tokens          # fixed-length output (load tests compare engines on the same work)
        if req.temperature and req.temperature > 0:
            kw.update(do_sample=True, temperature=req.temperature, top_p=req.top_p)
        else:
            kw.update(do_sample=False)
        return kw

    def _use(self, version: Optional[str]):
        """Context: the named adapter active (LRU touch), or the bare base model for ``None``/'base'."""
        from contextlib import contextmanager

        @contextmanager
        def cm():
            with self._lock:
                if version in (None, "base", "promoted") or self._peft is None:
                    if self._peft is not None:
                        with self._peft.disable_adapter():
                            yield self._peft
                    else:
                        yield self.model
                else:
                    if version not in self._adapters:
                        raise KeyError(version)
                    self._adapters.move_to_end(version)
                    self._peft.set_adapter(version)
                    yield self._peft
        return cm()

    def generate_batch(self, requests: List[GenRequest]) -> List[GenResult]:
        import torch
        results: List[Optional[GenResult]] = [None] * len(requests)
        groups: Dict[Any, List[int]] = {}
        for i, r in enumerate(requests):                      # one forward batch per (adapter, sampling settings)
            groups.setdefault((r.adapter, r.temperature, r.top_p, r.max_new_tokens, r.ignore_eos), []).append(i)
        for (adapter, *_), idxs in groups.items():
            try:
                id_lists = [self._inputs(requests[i]) for i in idxs]
                width = max(len(x) for x in id_lists)
                pad = self.tok.pad_token_id
                input_ids = torch.tensor([[pad] * (width - len(x)) + x for x in id_lists], device=self.device)
                attn = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in id_lists], device=self.device)
                t0 = time.perf_counter()
                first = _FirstTokenClock()
                with self._use(adapter) as m, torch.no_grad():
                    out = m.generate(input_ids=input_ids, attention_mask=attn, stopping_criteria=first.criteria(), **self._gen_kwargs(requests[idxs[0]]))
                ttft = (first.at - t0) if first.at is not None else None
                for row, i in enumerate(idxs):
                    new = out[row, width:].tolist()
                    eos = self.tok.eos_token_id
                    hit_eos = eos is not None and eos in new
                    if hit_eos:
                        new = new[:new.index(eos)]
                    text, stopped = _truncate_at_stop(self.tok.decode(new, skip_special_tokens=True), requests[i].stop)
                    reason = "stop" if (hit_eos or stopped) else "length"
                    results[i] = GenResult(text=text, prompt_tokens=len(id_lists[row]), completion_tokens=len(new), finish_reason=reason,
                                           adapter=adapter or "promoted", ttft_seconds=ttft)
            except Exception as exc:                          # noqa: BLE001 - one bad group must not fail the others
                for i in idxs:
                    results[i] = GenResult(text="", prompt_tokens=0, completion_tokens=0, adapter=adapter, error=f"{type(exc).__name__}: {exc}")
        return [r for r in results if r is not None]

    def stream(self, request: GenRequest) -> Iterator[str]:
        from transformers import TextIteratorStreamer
        ids = self._inputs(request)
        import torch
        input_ids = torch.tensor([ids], device=self.device)
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        err: List[BaseException] = []

        def work():
            try:
                with self._use(request.adapter) as m, torch.no_grad():
                    m.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), streamer=streamer, **self._gen_kwargs(request))
            except BaseException as exc:                      # noqa: BLE001
                err.append(exc)
                streamer.end()
        t = threading.Thread(target=work, daemon=True)
        t.start()
        sent = ""
        for piece in streamer:
            sent += piece
            text, stopped = _truncate_at_stop(sent, request.stop)
            if stopped:
                yield text[len(sent) - len(piece):] if len(text) > len(sent) - len(piece) else ""
                break
            yield piece
        t.join(timeout=5)
        if err:
            raise err[0]
