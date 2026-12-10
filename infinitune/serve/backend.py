"""Backend interface. Engines differ; the control plane (versions, gate, routing) does not."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence


class AdapterRejected(RuntimeError):
    """An adapter bundle was refused (failed verification, digest or compatibility checks, or the engine would not load it)."""


@dataclass
class GenRequest:
    messages: Optional[List[Dict[str, str]]] = None
    prompt: Optional[str] = None
    max_new_tokens: int = 64
    temperature: float = 0.0
    top_p: float = 1.0
    stop: Sequence[str] = ()
    adapter: Optional[str] = None            # version name; None = the promoted one
    request_id: str = ""
    enqueued_at: float = 0.0
    ignore_eos: bool = False                 # keep generating to max_new_tokens (fixed-length output for load tests)


@dataclass
class GenResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str = "stop"              # stop | length
    adapter: Optional[str] = None
    queue_seconds: float = 0.0
    ttft_seconds: Optional[float] = None
    error: Optional[str] = None


class ServingBackend(ABC):
    name = "abstract"

    @abstractmethod
    def apply_adapter(self, version: str, uri: str, digest: Optional[str] = None) -> None:
        """Load an adapter under ``version``. Must verify the digest and compatibility before it can serve."""

    @abstractmethod
    def generate_batch(self, requests: List[GenRequest]) -> List[GenResult]:
        """One call for the whole batch (requests may name different adapters)."""

    def stream(self, request: GenRequest) -> Iterator[str]:
        """Yield text pieces. Default: one piece (backends that can stream override this)."""
        yield self.generate_batch([request])[0].text

    @abstractmethod
    def versions(self) -> List[str]:
        ...

    def health(self) -> Dict[str, Any]:
        return {"ok": True, "backend": self.name, "adapters": self.versions()}
