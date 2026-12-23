"""Why did a step stop, in plain words, and is trying again worth anything? Pure functions over the exit code and the end of the log."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

BACKOFF, ONCE, NEVER, STOP_RUN = "backoff", "once", "never", "stop_run"      # what to do next: wait and retry several times | one more try | do not retry | stop the whole run


@dataclass(frozen=True)
class Diagnosis:
    cause: str                     # short id, also used to notice "the same failure again"
    what: str                      # one plain sentence
    do: str                        # what Rohan (or nobody) has to do
    retry: str
    evidence: str = ""             # the log line it was read from

    @property
    def signature(self) -> str:
        return self.cause + "|" + re.sub(r"0x[0-9a-f]+|\d+", "#", self.evidence)[:160]

    def text(self) -> str:
        return f"{self.what}{' Log line: ' + self.evidence if self.evidence else ''}"


SECOND_CHANCE = ("network", "hang", "stall", "timeout", "crash", "ram_oom", "port", "kafka")     # causes that may be gone hours later: tried once more after everything else

NOTHING = "Nothing to do: it is retried automatically."
_SEND = "Send back the progress zip: the full log is in it. The other steps go on."
# (id, pattern, what, do, retry). Order matters: the first match on the final error line wins, then the first match anywhere in the tail.
RULES: Sequence[Tuple[str, str, str, str, str]] = (
    ("gpu_lost", r"No CUDA GPUs are available|NVIDIA-SMI has failed|Found no NVIDIA driver|GPU is lost|fallen off the bus|CUDA unknown error",
     "The GPU disappeared from this machine.", "Runtime -> Disconnect and delete runtime, connect again with the same GPU type, put the newest progress zip in /content and Run all.", STOP_RUN),
    ("gpu_oom", r"CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|OutOfMemoryAtMinimum", "The GPU ran out of memory.",
     "Trying again on the same GPU would fail the same way. Use a GPU with more memory for this step only. The other steps go on.", ONCE),
    ("disk_full", r"No space left on device|Disk quota exceeded|errno 28\b", "The disk is full.", "Download caches of this run are cleared and it is tried once more.", ONCE),
    ("auth", r"GatedRepoError|401 Client Error|403 Client Error|gated repo|Invalid user token|RepositoryNotFoundError|Unauthorized", "Hugging Face refused access to a model or dataset.",
     "If the log names a gated model, accept its licence on huggingface.co and add HF_TOKEN to the Colab secrets, then Run all again.", NEVER),
    ("not_found", r"\bEntryNotFoundError|RevisionNotFoundError|DatasetNotFoundError|404 Client Error", "A model, dataset or file does not exist where the code looks for it.", _SEND, NEVER),
    ("network", r"ConnectionError|ConnectionReset|Connection reset|Connection aborted|Connection refused.*huggingface|Temporary failure in name resolution|Name or service not known|Max retries exceeded|"
                r"ReadTimeout|Read timed out|ConnectTimeout|RemoteDisconnected|IncompleteRead|ProtocolError|LocalEntryNotFoundError|ChunkedEncodingError|SSLError|SSLEOFError|"
                r"ProxyError|URLError|could not download|could not load dataset split|\b(429|500|502|503|504) (Client|Server) Error|HTTP Error (429|5\d\d)|Too Many Requests|apt-get failed|Consistency check failed|couldn't connect to|offline mode",
     "A download or network request failed.", NOTHING, BACKOFF),
    ("port", r"Address already in use|port \d+ is in use", "A port was still held by an earlier process.", NOTHING, ONCE),
    ("diverged", r"diverged|non-finite|loss is nan|RunDiverged|contains NaN", "Training diverged (the loss became NaN or exploded).", "This is a real outcome of the settings, not a glitch. " + _SEND, NEVER),
    ("changed_settings", r"changed experiment setting|require_same_experiment|prereg.*(differ|mismatch|does not match)|not the same experiment", "The saved progress belongs to other settings or other code.",
     "Use the notebook with the saved commit (USE_LATEST_CODE = False). " + _SEND, NEVER),
    ("kafka", r"LiveError|\[kafka\] FAILED|kafka-storage|broker (exited|did not answer)|NoBrokersAvailable|KafkaTimeoutError", "The local Kafka part failed.", NOTHING, ONCE),
    ("code", r"ModuleNotFoundError|ImportError|AttributeError|NameError|SyntaxError|TypeError|KeyError|IndexError|UnboundLocalError|AssertionError|NotImplementedError|unrecognized arguments|No such option|No such command",
     "This looks like a bug in the code or a package version that does not fit.", "Retrying cannot help. " + _SEND, NEVER),
)
_ERR_LINE = re.compile(r"^\s*(?:[\w.]+\.)?\w*(?:Error|Exception|Exit|NotRun|Diverged|RunFailed)\b.*|^.*\b(?:FAILED|error:)\b.*", re.I)


def _match(text: str) -> Optional[Tuple[str, str, str, str, str]]:
    return next((r for r in RULES if re.search(r[1], text, re.I if r[0] in ("gpu_oom", "disk_full", "network") else 0)), None)


def diagnose(code: int, why: str, tail: str, note: str = "") -> Diagnosis:
    """``why``: exit | timeout | hang | stall. ``note``: the reason a result file gives, when the process itself ended normally; it outranks the log."""
    lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
    errs = [ln for ln in lines if _ERR_LINE.match(ln)]
    last = (note.strip() or (errs[-1] if errs else (lines[-1] if lines else "")))[:300]
    if why == "timeout":
        return Diagnosis("timeout", "The step ran longer than its time limit.", "It is started once more and continues from its last save.", ONCE, "")
    if why in ("hang", "stall"):
        return Diagnosis(why, "The step stopped doing anything (no output, no CPU or GPU work)." if why == "hang" else "The step printed nothing for too long.", NOTHING, BACKOFF, last)
    for text in ([note] if note else []) + errs[::-1][:3] + ["\n".join(lines[-60:])]:
        r = _match(text)
        if r:
            ev = next((ln for ln in reversed(lines) if re.search(r[1], ln, re.I)), last)[:300]
            return Diagnosis(r[0], r[2], r[3], r[4], note[:300] or ev)
    if code in (-9, 137):
        return Diagnosis("ram_oom", "The system killed the step, almost always because the machine ran out of ordinary memory (RAM).", NOTHING + " If it repeats, choose a High-RAM runtime.", ONCE, last)
    if code in (-11, 139, -6, 134, -4, 132, -7, 135):
        return Diagnosis("crash", "The process crashed inside native code.", NOTHING, ONCE, last)
    return Diagnosis("unknown", f"The step ended with exit code {code}." if code else "The step ended without a usable result.", _SEND, ONCE, last)
