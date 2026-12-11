"""OpenAI-compatible HTTP API over a backend + micro-batcher + router. ``model`` selects an adapter version; "promoted" follows the registry."""

from __future__ import annotations

import hmac
import json
import time
import uuid
from typing import Any, Dict, Iterator, List, Optional

from fastapi import Body, FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from infinitune.serve.backend import GenRequest, ServingBackend
from infinitune.serve.batcher import MicroBatcher, QueueFull
from infinitune.serve.dispatch import DirectDispatcher, InflightLimiter
from infinitune.serve.metrics import Metrics
from infinitune.serve.router import AdapterRouter

MAX_TOKENS_CAP = 2048


def _err(status: int, message: str, typ: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": typ}}, status_code=status)


def create_serving_app(backend: ServingBackend, router: AdapterRouter, *, api_key: Optional[str] = None, max_batch: int = 8, batch_window_ms: float = 8.0,
                       max_tokens_cap: int = MAX_TOKENS_CAP, feedback=None, max_inflight: int = 256) -> FastAPI:
    """``feedback``: an optional ``infinitune.feedback.FeedbackStore``; when given, ``POST /v1/feedback`` ingests events (same API key as generation).

    A backend with ``continuous_batching = True`` (vLLM, llama.cpp, TensorRT-LLM, the simulated engine) gets a ``DirectDispatcher``: requests go to
    the engine at once and at most ``max_inflight`` are in flight. Other backends (the PEFT engine) get the ``MicroBatcher``. Streaming requests
    count against the same limit; past it the API answers 429 instead of queueing without bound."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    if getattr(backend, "continuous_batching", False):
        batcher = DirectDispatcher(backend, max_inflight=max_inflight)
        stream_limiter = batcher.limiter
    else:
        batcher = MicroBatcher(backend, max_batch=max_batch, batch_window_ms=batch_window_ms, max_queue=max_inflight)
        stream_limiter = InflightLimiter(max_inflight)
    metrics = Metrics()
    app.state.batcher, app.state.metrics, app.state.router = batcher, metrics, router

    @app.middleware("http")
    async def auth(request: Request, call_next):
        if api_key and request.url.path.startswith("/v1"):
            given = request.headers.get("authorization", "")[7:].strip() if request.headers.get("authorization", "").lower().startswith("bearer ") else ""
            if not hmac.compare_digest(given.encode(), api_key.encode()):
                return _err(401, "invalid or missing API key", "authentication_error")
        return await call_next(request)

    def build(body: Dict[str, Any], chat: bool) -> GenRequest:
        if body.get("n", 1) != 1:
            raise ValueError("only n=1 is supported")
        mt = body.get("max_tokens", 64)
        if isinstance(mt, bool) or not isinstance(mt, int) or mt < 1:
            raise ValueError("max_tokens must be a positive integer")
        temp = body.get("temperature", 0.0)
        if not isinstance(temp, (int, float)) or isinstance(temp, bool) or not 0 <= temp <= 2:
            raise ValueError("temperature must be a number from 0 to 2")
        stop = body.get("stop") or []
        stop = [stop] if isinstance(stop, str) else list(stop)
        if len(stop) > 4 or not all(isinstance(s, str) for s in stop):
            raise ValueError("stop must be up to 4 strings")
        ie = body.get("ignore_eos", False)
        if not isinstance(ie, bool):
            raise ValueError("ignore_eos must be true or false")
        req = GenRequest(max_new_tokens=min(mt, max_tokens_cap), temperature=float(temp), top_p=float(body.get("top_p", 1.0)), stop=stop,
                         request_id=str(body.get("user") or uuid.uuid4().hex), ignore_eos=ie)
        if chat:
            msgs = body.get("messages")
            if not isinstance(msgs, list) or not msgs or not all(isinstance(m, dict) and isinstance(m.get("content"), str) and m.get("role") in ("system", "user", "assistant") for m in msgs):
                raise ValueError("messages must be a non-empty list of {role: system|user|assistant, content: string}")
            req.messages = msgs
        else:
            if not isinstance(body.get("prompt"), str):
                raise ValueError("prompt must be a string")
            req.prompt = body["prompt"]
        model = body.get("model")
        explicit = None if model in (None, "", "promoted") else str(model)
        req.adapter = router.choose(req.request_id, explicit, known=set(backend.versions()))
        return req

    def respond(body: Dict[str, Any], chat: bool):
        try:
            req = build(body, chat)
        except KeyError as exc:
            return _err(404, f"model {exc.args[0]!r} is not loaded", "not_found_error")
        except ValueError as exc:
            return _err(400, str(exc))
        created, rid = int(time.time()), f"{'chatcmpl' if chat else 'cmpl'}-{uuid.uuid4().hex[:12]}"
        obj = "chat.completion" if chat else "text_completion"
        t0 = time.perf_counter()
        if body.get("stream"):
            if not stream_limiter.try_acquire():
                metrics.reject(req.adapter or "?")
                return _err(429, "server is at capacity; retry shortly", "rate_limit_error")

            def gen() -> Iterator[str]:
                first, n = None, 0
                try:
                    for piece in backend.stream(req):
                        if first is None:
                            first = time.perf_counter() - t0
                        n += 1
                        delta = {"index": 0, "delta": {"content": piece}, "finish_reason": None} if chat else {"index": 0, "text": piece, "finish_reason": None}
                        yield "data: " + json.dumps({"id": rid, "object": obj + ".chunk", "created": created, "model": req.adapter, "choices": [delta]}) + "\n\n"
                    done = {"index": 0, "delta": {}, "finish_reason": "stop"} if chat else {"index": 0, "text": "", "finish_reason": "stop"}
                    yield "data: " + json.dumps({"id": rid, "object": obj + ".chunk", "created": created, "model": req.adapter, "choices": [done]}) + "\n\ndata: [DONE]\n\n"
                    metrics.observe(req.adapter, queue=0.0, total=time.perf_counter() - t0, tokens=n, ttft=first)
                except Exception as exc:                           # noqa: BLE001
                    metrics.observe(req.adapter, queue=0.0, total=0.0, tokens=0, error=True)
                    yield "data: " + json.dumps({"error": {"message": f"generation failed: {type(exc).__name__}", "type": "server_error"}}) + "\n\n"
                finally:
                    stream_limiter.release()
            return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})
        try:
            res = batcher.submit(req).result(timeout=300)
        except QueueFull as exc:
            metrics.reject(req.adapter or "?")
            return _err(429, str(exc), "rate_limit_error")
        except Exception as exc:                                   # noqa: BLE001
            metrics.observe(req.adapter or "?", queue=0.0, total=0.0, tokens=0, error=True)
            return _err(500, f"generation failed: {type(exc).__name__}", "server_error")
        if res.error:
            metrics.observe(req.adapter or "?", queue=res.queue_seconds, total=0.0, tokens=0, error=True)
            return _err(500, res.error, "server_error")
        total = time.perf_counter() - t0
        metrics.observe(req.adapter or "?", queue=res.queue_seconds, total=total, tokens=res.completion_tokens, ttft=res.ttft_seconds)
        if router.shadow and router.candidate:
            shadow_req = GenRequest(messages=req.messages, prompt=req.prompt, max_new_tokens=req.max_new_tokens, adapter=router.candidate, request_id=req.request_id)
            router.mirror(lambda: batcher.submit(shadow_req))
        choice = {"index": 0, "finish_reason": res.finish_reason, **({"message": {"role": "assistant", "content": res.text}} if chat else {"text": res.text})}
        return {"id": rid, "object": obj, "created": created, "model": res.adapter or req.adapter, "choices": [choice],
                "usage": {"prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens, "total_tokens": res.prompt_tokens + res.completion_tokens}}

    @app.post("/v1/chat/completions")
    def chat(body: Dict[str, Any] = Body(...)):
        return respond(body, True)

    @app.post("/v1/completions")
    def completions(body: Dict[str, Any] = Body(...)):
        return respond(body, False)

    @app.post("/v1/feedback")
    def feedback_ingest(body: Dict[str, Any] = Body(...)):
        """One feedback event (rating / correction / preference) about a response this server produced. Re-sending an event_id is a safe no-op."""
        if feedback is None:
            return _err(404, "feedback collection is not enabled on this server (start it with --feedback-dir)", "not_found")
        from infinitune.feedback.schema import FeedbackError
        try:
            return feedback.ingest(body)
        except FeedbackError as exc:
            return _err(400, str(exc))

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": v, "object": "model", "owned_by": "infinitune"} for v in ["promoted"] + backend.versions()]}

    @app.get("/healthz")
    def healthz():
        return {**backend.health(), "promoted": router.promoted, "batcher": batcher.stats(),
                "streams": {"inflight": stream_limiter.inflight, "max_inflight": stream_limiter.limit}}

    @app.get("/metrics")
    def prom():
        return PlainTextResponse(metrics.prometheus(), media_type="text/plain; version=0.0.4")

    @app.on_event("shutdown")
    def _stop():
        batcher.close()

    return app
