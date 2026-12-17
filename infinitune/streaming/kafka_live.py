"""The gated live loop through a REAL broker: ``producer.py`` -> Kafka -> ``trainer.py`` (gate inside) -> Kafka -> ``inference.py``,
with a client that keeps asking the server for answers and a verifier that checks what it saw.

Everything here runs the repository's own scripts as separate processes, exactly as an operator would. The only code in this module is
plumbing (broker, config, processes) and the checks on the outcome. A result from this module is the only one that may be called "via Kafka".

What is verified (all from raw files written to ``<run>/live``):
  V1 every ``X-Adapter-Version`` the client saw is the base model or a version the publishing policy approved
  V2 no refused version was ever published to the topic or served
  V3 the versions published to the topic are exactly the approved ones, in order
  V4 the server's final adapter digest equals the registry's digest for the last approved version (and the server says ``match``)
  V5 the header and the body of every answer name the same version, and versions never go backwards
  V6 the server rejected no frame, its consumer and applier reported no error
  V7 no consumer rebalance or restart in the trainer (one partition assignment) and every training record reached the trainer
"""

from __future__ import annotations

import atexit
import contextlib
import dataclasses
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

KAFKA_VERSION = "3.9.0"
SCALA_VERSION = "2.13"
ARCHIVE_NAME = f"kafka_{SCALA_VERSION}-{KAFKA_VERSION}"
DOWNLOAD_URLS = (f"https://archive.apache.org/dist/kafka/{KAFKA_VERSION}/{ARCHIVE_NAME}.tgz", f"https://downloads.apache.org/kafka/{KAFKA_VERSION}/{ARCHIVE_NAME}.tgz")
BASE_VERSION = "v0_base"
PUBLISHER = "C_two_set"


class LiveError(RuntimeError):
    """A live run could not be completed; the message says what and where to look."""


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


# --------------------------------------------------------------------------------------------------------------- Kafka install + broker
def find_kafka_home(extra: Sequence[Path] = ()) -> Optional[Path]:
    """An existing Kafka install: $INFINITUNE_KAFKA_HOME, the Colab script's location, or this module's cache."""
    cands: List[Path] = [Path(p) for p in extra]
    if os.environ.get("INFINITUNE_KAFKA_HOME"):
        cands.append(Path(os.environ["INFINITUNE_KAFKA_HOME"]))
    cands += [Path("/content") / ARCHIVE_NAME, Path.home() / ".cache" / "infinitune" / ARCHIVE_NAME]
    for c in cands:
        if (c / "bin" / "kafka-server-start.sh").is_file() and (c / "bin" / "kafka-storage.sh").is_file():
            return c
    return None


def parse_sha512(text: str) -> str:
    """Apache's .sha512 files come as ``name: AAAA BBBB ...`` over several lines; return the 128 hex digits, lowercase."""
    body = text.split(":", 1)[1] if ":" in text else text
    digits = re.sub(r"[^0-9a-fA-F]", "", body).lower()
    if len(digits) != 128:
        raise LiveError(f"cannot read a SHA-512 from the checksum file (found {len(digits)} hex digits, expected 128)")
    return digits


def _download(url: str, dest: Path, log: Callable[[str], None], retries: int = 3) -> None:
    last: Optional[BaseException] = None
    for attempt in range(1, retries + 1):
        try:
            tmp = dest.with_suffix(dest.suffix + ".part")
            with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as fh:
                shutil.copyfileobj(r, fh, 1 << 20)
            os.replace(tmp, dest)
            return
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            last = exc
            log(f"[kafka] download attempt {attempt}/{retries} of {url} failed: {type(exc).__name__}: {exc}")
            time.sleep(2 * attempt)
    raise LiveError(f"could not download {url}: {last}")


def safe_extract(archive: Path, dest: Path) -> None:
    """Extract a tarball without letting a member escape ``dest`` (absolute paths, ``..``, links pointing outside)."""
    dest = dest.resolve()
    with tarfile.open(archive) as tf:
        for m in tf.getmembers():
            target = (dest / m.name).resolve()
            if dest != target and dest not in target.parents:
                raise LiveError(f"refusing to extract {m.name!r}: it would land outside {dest}")
            if m.issym() or m.islnk():
                link = (target.parent / m.linkname).resolve() if m.issym() else (dest / m.linkname).resolve()
                if dest != link and dest not in link.parents:
                    raise LiveError(f"refusing to extract link {m.name!r} -> {m.linkname!r}: it points outside {dest}")
            if m.isdev():
                raise LiveError(f"refusing to extract device file {m.name!r}")
        tf.extractall(dest)


def install_kafka(root: Path, log: Callable[[str], None] = print) -> Path:
    """Download Kafka (SHA-512 verified against Apache's published checksum) into ``root`` and return its home directory."""
    root.mkdir(parents=True, exist_ok=True)
    home = root / ARCHIVE_NAME
    if (home / "bin" / "kafka-server-start.sh").is_file():
        return home
    tgz = root / f"{ARCHIVE_NAME}.tgz"
    errs = []
    for url in DOWNLOAD_URLS:
        try:
            _download(url, tgz, log)
            _download(url + ".sha512", root / "kafka.sha512", log)
            want = parse_sha512((root / "kafka.sha512").read_text())
            h = hashlib.sha512()
            with tgz.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != want:
                raise LiveError(f"SHA-512 mismatch for {url}: got {h.hexdigest()[:16]}..., Apache publishes {want[:16]}...")
            safe_extract(tgz, root)
            tgz.unlink()
            log(f"[kafka] installed {ARCHIVE_NAME} into {root} (SHA-512 verified)")
            return home
        except LiveError as exc:
            errs.append(str(exc))
    raise LiveError("Kafka could not be installed: " + " | ".join(errs))


def server_properties(*, port: int, data_dir: Path) -> str:
    """One combined broker+controller KRaft node, bound to 127.0.0.1, one partition per topic by default, no replication."""
    ctl = port + 1
    return "\n".join([
        "process.roles=broker,controller", "node.id=1", f"controller.quorum.voters=1@127.0.0.1:{ctl}",
        f"listeners=PLAINTEXT://127.0.0.1:{port},CONTROLLER://127.0.0.1:{ctl}", f"advertised.listeners=PLAINTEXT://127.0.0.1:{port}",
        "inter.broker.listener.name=PLAINTEXT", "controller.listener.names=CONTROLLER",
        "listener.security.protocol.map=CONTROLLER:PLAINTEXT,PLAINTEXT:PLAINTEXT",
        "num.network.threads=3", "num.io.threads=4", f"log.dirs={data_dir}", "num.partitions=1",
        "offsets.topic.replication.factor=1", "transaction.state.log.replication.factor=1", "transaction.state.log.min.isr=1",
        "group.initial.rebalance.delay.ms=0", "log.retention.hours=168", "auto.create.topics.enable=true", "delete.topic.enable=true", ""])


def port_open(host: str, port: int, timeout: float = 1.0) -> bool:
    with contextlib.suppress(OSError):
        with socket.create_connection((host, port), timeout=timeout):
            return True
    return False


def broker_ready(bootstrap: str, timeout_s: float = 5.0) -> bool:
    """True when a Kafka broker answers a metadata request at ``bootstrap``."""
    from kafka import KafkaConsumer
    from kafka.errors import KafkaConfigurationError, KafkaError
    c = None
    try:
        c = KafkaConsumer(bootstrap_servers=bootstrap, request_timeout_ms=int(timeout_s * 1000))
        c.topics()
        return True
    except KafkaConfigurationError:
        raise                          # a wrong client argument is a bug here, not 'no broker yet'
    except (KafkaError, OSError):      # no broker yet (the exception class for it differs between kafka-python 2.x and 3.x); the caller reports a timeout with the broker log
        return False
    finally:
        if c is not None:
            with contextlib.suppress(Exception):
                c.close()


class Broker:
    """A single-node KRaft broker that this module started (``owned``) or one that was already listening (reused, never stopped by us)."""

    def __init__(self, bootstrap: str, *, owned: bool, proc: Optional[subprocess.Popen] = None, log_path: Optional[Path] = None) -> None:
        self.bootstrap, self.owned, self.proc, self.log_path = bootstrap, owned, proc, log_path

    def stop(self) -> None:
        if self.owned and self.proc is not None and self.proc.poll() is None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)

    def tail(self, n: int = 30) -> str:
        if self.log_path and self.log_path.is_file():
            return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-n:])
        return ""


def ensure_broker(workdir: Path, *, port: int = 9092, kafka_home: Optional[Path] = None, install_root: Optional[Path] = None, startup_timeout_s: float = 120.0,
                  log: Callable[[str], None] = print) -> Broker:
    """Reuse a broker already listening on ``port`` (for instance the one ``scripts/colab/start_kafka.sh`` started); otherwise start our own."""
    bootstrap = f"127.0.0.1:{port}"
    if port_open("127.0.0.1", port):
        if broker_ready(bootstrap):
            log(f"[kafka] a broker already answers on {bootstrap}; reusing it (it will not be stopped)")
            return Broker(bootstrap, owned=False)
        raise LiveError(f"port {port} is in use by something that is not answering as a Kafka broker. Free it or pass another --kafka-port.")
    if shutil.which("java") is None:
        raise LiveError("Java is not installed (Kafka needs a JRE). On Colab run scripts/colab/start_kafka.sh first, or: apt-get install -y openjdk-17-jre-headless")
    home = kafka_home or find_kafka_home() or install_kafka(install_root or (Path.home() / ".cache" / "infinitune"), log)
    work = workdir / "broker"
    data = work / "data"
    if data.exists():
        shutil.rmtree(data)          # a fresh log directory: stale topics from an older run must not exist
    data.mkdir(parents=True)
    props = work / "server.properties"
    props.write_text(server_properties(port=port, data_dir=data), encoding="utf-8")
    env = {**os.environ, "KAFKA_HEAP_OPTS": "-Xmx1G -Xms512M", "LOG_DIR": str(work / "logs")}
    uuid = subprocess.run([str(home / "bin" / "kafka-storage.sh"), "random-uuid"], capture_output=True, text=True, env=env, timeout=120)
    cluster = [ln for ln in uuid.stdout.splitlines() if re.fullmatch(r"[A-Za-z0-9_-]{22}", ln.strip())]
    if uuid.returncode != 0 or not cluster:
        raise LiveError(f"kafka-storage random-uuid failed: {uuid.stdout[-300:]} {uuid.stderr[-300:]}")
    fmt = subprocess.run([str(home / "bin" / "kafka-storage.sh"), "format", "-t", cluster[0].strip(), "-c", str(props)], capture_output=True, text=True, env=env, timeout=120)
    if fmt.returncode != 0:
        raise LiveError(f"kafka-storage format failed: {fmt.stdout[-500:]} {fmt.stderr[-500:]}")
    log_path = work / "broker.log"
    fh = log_path.open("wb")
    proc = subprocess.Popen([str(home / "bin" / "kafka-server-start.sh"), str(props)], stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    broker = Broker(bootstrap, owned=True, proc=proc, log_path=log_path)
    atexit.register(broker.stop)
    deadline = time.time() + startup_timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise LiveError(f"the Kafka broker exited with code {proc.returncode} during startup. Log tail:\n{broker.tail()}")
        if broker_ready(bootstrap, 3.0):
            log(f"[kafka] broker {ARCHIVE_NAME} is up on {bootstrap} (single-node KRaft; log {log_path})")
            return broker
        time.sleep(1.0)
    broker.stop()
    raise LiveError(f"the Kafka broker did not answer within {startup_timeout_s:.0f}s. Log tail:\n{broker.tail()}")


def create_topics(bootstrap: str, names: Sequence[str], *, max_message_bytes: int = 8 * 2 ** 20) -> None:
    """One partition each (the protocol relies on one ordered partition). ``max.message.bytes`` is raised so an adapter tensor can never be refused by the broker."""
    from kafka import KafkaAdminClient
    from kafka.admin import NewTopic
    from kafka.errors import TopicAlreadyExistsError
    admin = KafkaAdminClient(bootstrap_servers=bootstrap, request_timeout_ms=30000)
    try:
        for n in names:
            try:
                admin.create_topics([NewTopic(name=n, num_partitions=1, replication_factor=1, topic_configs={"max.message.bytes": str(max_message_bytes)})])
            except TopicAlreadyExistsError:
                raise LiveError(f"topic {n!r} already exists: topics are named per run and must be new")
    finally:
        admin.close()


# --------------------------------------------------------------------------------------------------------------- processes
class Proc:
    """A child process this module started: own session (so it can be stopped as a group), output to a file, always cleaned up."""

    def __init__(self, name: str, argv: Sequence[str], log_path: Path, *, cwd: Path, env: Optional[Dict[str, str]] = None) -> None:
        self.name, self.log_path = name, log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = log_path.open("wb")
        self.proc = subprocess.Popen(list(argv), stdout=self._fh, stderr=subprocess.STDOUT, cwd=str(cwd), env=env, start_new_session=True)
        atexit.register(self.stop)

    def poll(self) -> Optional[int]:
        return self.proc.poll()

    def stop(self, grace_s: float = 20.0) -> None:
        if self.proc.poll() is None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            try:
                self.proc.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                self.proc.wait(timeout=10)
        with contextlib.suppress(Exception):
            self._fh.close()

    def tail(self, n: int = 40) -> str:
        return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-n:]) if self.log_path.is_file() else ""


def free_port(preferred: int) -> int:
    if not port_open("127.0.0.1", preferred, 0.3):
        return preferred
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http(url: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 60.0) -> Tuple[int, Dict[str, Any], Dict[str, str]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {}, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8") or "{}"), {k: v for k, v in r.headers.items()}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        with contextlib.suppress(ValueError):
            return exc.code, json.loads(body), dict(exc.headers.items())
        return exc.code, {"raw": body[:300]}, dict(exc.headers.items())


class Client(threading.Thread):
    """Asks the server for an answer every ``interval_s`` seconds for the whole run and logs which version answered. The raw log is the evidence for V1, V2, V5."""

    def __init__(self, base_url: str, prompts: Sequence[str], out: Path, interval_s: float = 1.0, timeout_s: float = 60.0) -> None:
        super().__init__(daemon=True)
        self.base_url, self.prompts, self.out, self.interval_s, self.timeout_s = base_url, list(prompts), out, interval_s, timeout_s
        self.stop_event = threading.Event()
        self.n = 0
        self.errors = 0

    def run(self) -> None:
        self.out.parent.mkdir(parents=True, exist_ok=True)
        with self.out.open("a", encoding="utf-8", newline="\n") as fh:
            while not self.stop_event.is_set():
                prompt = self.prompts[self.n % len(self.prompts)]
                row: Dict[str, Any] = {"i": self.n, "t": time.time()}
                t0 = time.time()
                try:
                    code, body, headers = _http(f"{self.base_url}/generate", {"prompt": prompt}, self.timeout_s)
                    row.update({"status": code, "version_header": headers.get("X-Adapter-Version"), "version_body": body.get("adapter_version"),
                                "text": str(body.get("generated_text", ""))[:80], "latency_ms": round((time.time() - t0) * 1000, 1)})
                    if code != 200:
                        self.errors += 1
                        row["error"] = body
                except Exception as exc:  # the log must show the failure, and the run goes on: a busy server is a finding, not a crash
                    self.errors += 1
                    row.update({"status": None, "error": f"{type(exc).__name__}: {exc}"})
                self.n += 1
                fh.write(json.dumps(row, sort_keys=True) + "\n")
                fh.flush()
                self.stop_event.wait(self.interval_s)

    def stop(self) -> None:
        self.stop_event.set()
        self.join(timeout=self.timeout_s + 5)


# --------------------------------------------------------------------------------------------------------------- config
def live_config(base: Dict[str, Any], *, stream: Path, run_dir: Path, bootstrap: str, rid: str, port: int, server_device: Optional[str],
                prompt_max_new_tokens: int = 8, max_message_bytes: int = 8 * 2 ** 20, publisher: str = PUBLISHER) -> Dict[str, Any]:
    """Turn the in-process trainer config of the experiment into the config the three scripts share. Training hyper-parameters are copied, never re-typed,
    so the Kafka run trains exactly like the in-process run of the same seed."""
    cfg = json.loads(json.dumps(base))        # deep copy, JSON-safe on purpose
    cfg["training"].pop("replay_path", None)
    cfg["training"]["stream_source"] = "kafka"
    cfg["training"]["test_mode"] = True       # stop at the end-of-stream marker; unique consumer group per trainer
    cfg["kafka"] = {"bootstrap_servers": bootstrap, "training_topic": f"gate-train-{rid}", "lora_updates_topic": f"gate-lora-{rid}", "enable_lora_streaming": True,
                    "integrity": "sha256", "require_gate": True, "producer_send_interval": 0, "consumer_group_inference": f"gate-infer-{rid}",
                    "consumer_group_trainer": f"gate-trainer-{rid}", "poll_timeout_ms": 500,
                    "client": {"max_request_size": max_message_bytes, "max_partition_fetch_bytes": max_message_bytes}}
    cfg["dataset"] = {"name": "json", "split": "train", "data_files": str(stream), "column_mapping": {"input_col": "input", "target_col": "target"}, "label_map": None,
                      "shuffle": False, "passthrough_columns": ["id", "date"]}
    cfg["inference"] = {"host": "127.0.0.1", "port": port, "max_new_tokens": prompt_max_new_tokens, "do_sample": False, "auto_load_latest_checkpoint": False}
    cfg["project"]["output_dir"] = str(run_dir / "trainer_out")
    if "gate" in cfg:
        cfg["gate"]["resume"] = False         # kept as the pre-registered Kafka runs were made: a failed Kafka run starts again from the beginning (trainer resume through Kafka now exists: training.run_state / gate.resume with consumer_offsets, see scripts/kafka_resume_smoke.py)
        cfg["gate"]["save_run_state"] = False
        for p in cfg["gate"]["policies"]:
            p["publish"] = p["name"] == publisher
    return cfg


def archive_failed_attempt(run_dir: Path) -> Optional[Path]:
    """A previous attempt that did not finish is kept (evidence) under a new name; the run starts on an empty folder."""
    if not run_dir.exists() or not any(run_dir.iterdir()):
        return None
    meta = run_dir / "run_meta.json"
    if meta.is_file() and json.loads(meta.read_text()).get("status") == "done":
        return None
    dest = run_dir.with_name(run_dir.name + time.strftime(".failed_%Y%m%d_%H%M%S"))
    run_dir.rename(dest)
    return dest


# --------------------------------------------------------------------------------------------------------------- reading the topics
def read_topic_frames(bootstrap: str, topic: str) -> List[Dict[str, Any]]:
    """Every record on the weights topic from the beginning: key, size, and for manifests the parsed gate block. Uses a throw-away consumer group."""
    from kafka import KafkaConsumer, TopicPartition
    c = KafkaConsumer(bootstrap_servers=bootstrap, group_id=None, enable_auto_commit=False, auto_offset_reset="earliest", consumer_timeout_ms=3000,
                      max_partition_fetch_bytes=16 * 2 ** 20, fetch_max_bytes=64 * 2 ** 20)
    out: List[Dict[str, Any]] = []
    try:
        tp = TopicPartition(topic, 0)
        c.assign([tp])
        c.seek_to_beginning(tp)
        end = c.end_offsets([tp])[tp]
        while c.position(tp) < end:
            polled = c.poll(timeout_ms=2000)
            for _, recs in polled.items():
                for r in recs:
                    key = r.key.decode("utf-8", "replace") if r.key else None
                    row: Dict[str, Any] = {"offset": r.offset, "key": key, "bytes": len(r.value or b"")}
                    if key and key.startswith("__manifest__:"):
                        with contextlib.suppress(ValueError):
                            m = json.loads(r.value.decode("utf-8"))
                            row["manifest"] = {k: m.get(k) for k in ("step_id", "run_id", "seq", "num_tensors", "integrity", "gate")}
                    out.append(row)
            if not polled and c.position(tp) < end:
                time.sleep(0.2)
    finally:
        c.close()
    return out


def count_topic(bootstrap: str, topic: str) -> int:
    from kafka import KafkaConsumer, TopicPartition
    c = KafkaConsumer(bootstrap_servers=bootstrap, group_id=None)
    try:
        tp = TopicPartition(topic, 0)
        return int(c.end_offsets([tp])[tp] - c.beginning_offsets([tp])[tp])
    finally:
        c.close()


# --------------------------------------------------------------------------------------------------------------- verification
def _jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _step_of(version: str) -> Optional[int]:
    m = re.fullmatch(r"(?:step_)?0*(\d+)", str(version))
    return int(m.group(1)) if m else None


def verify_live(run_dir: Path, *, publisher: str = PUBLISHER, expected_training_records: Optional[int] = None) -> Dict[str, Any]:
    """Apply V1-V7 to the raw files of a finished live run. Returns every check with its evidence; ``passed`` is true only if all of them hold."""
    live = run_dir / "live"
    decisions = [d for d in _jsonl(run_dir / "gate" / "gate_decisions.jsonl") if d.get("policy") == publisher]
    approved = [d["version"] for d in decisions if d.get("promoted")]
    refused = [d["version"] for d in decisions if not d.get("promoted")]
    registry = json.loads((run_dir / "gate" / f"registry_{publisher}.json").read_text()) if (run_dir / "gate" / f"registry_{publisher}.json").is_file() else {"versions": {}}
    client = _jsonl(live / "client.jsonl")
    frames = json.loads((live / "topic_frames.json").read_text()) if (live / "topic_frames.json").is_file() else []
    final = json.loads((live / "adapter_final.json").read_text()) if (live / "adapter_final.json").is_file() else {}
    metrics = json.loads((live / "metrics_final.json").read_text()) if (live / "metrics_final.json").is_file() else {}
    health = json.loads((live / "health_final.json").read_text()) if (live / "health_final.json").is_file() else {}
    checks: List[Dict[str, Any]] = []

    def add(cid: str, ok: bool, what: str, **evidence: Any) -> None:
        checks.append({"id": cid, "ok": bool(ok), "what": what, **evidence})

    ok_rows = [r for r in client if r.get("status") == 200]
    seen = sorted({r["version_header"] for r in ok_rows if r.get("version_header")}, key=lambda v: (v != BASE_VERSION, _step_of(v) or 0, v))
    allowed = {BASE_VERSION, *approved}
    add("V0", len(ok_rows) >= 3, "the client got answers throughout the run", answers=len(ok_rows), requests=len(client), failed=len(client) - len(ok_rows))
    add("V1", set(seen) <= allowed, "every version a client was served is the base model or an approved version", seen=seen, approved=approved,
        not_allowed=sorted(set(seen) - allowed))
    pub_norm = [f"step_{f['manifest'].get('step_id')}" for f in frames if f.get("manifest")]
    add("V2", not (set(refused) & (set(seen) | set(pub_norm))), "no refused version reached the topic or a client", refused_count=len(refused),
        refused_but_seen=sorted(set(refused) & set(seen)), refused_but_published=sorted(set(refused) & set(pub_norm)))
    add("V3", pub_norm == approved, "the versions on the topic are exactly the approved ones, in order", on_topic=pub_norm, approved=approved)
    gates = [f["manifest"].get("gate") for f in frames if f.get("manifest")]
    add("V3b", all(isinstance(g, dict) and g.get("approved") is True and g.get("policy") == publisher for g in gates) and len(gates) == len(approved),
        "every manifest on the topic carries an approval from the publishing policy", manifests=len(gates))
    last = approved[-1] if approved else BASE_VERSION
    reg_sha = (registry.get("versions", {}).get(last) or {}).get("adapter_sha") if approved else None
    if approved:
        add("V4", bool(final.get("match")) and final.get("adapter_state_sha256") == reg_sha and _step_of(final.get("active_version", "")) == _step_of(last),
            "the server ends on the last approved version and its adapter digest equals the registry's", active=final.get("active_version"), last_approved=last,
            server_digest=final.get("adapter_state_sha256"), registry_digest=reg_sha, server_match=final.get("match"))
    else:
        add("V4", final.get("active_version") in (BASE_VERSION, None), "nothing was approved, so the server still serves the base model", active=final.get("active_version"))
    mism = [r["i"] for r in ok_rows if r.get("version_header") != r.get("version_body")]
    order = [_step_of(r["version_header"]) for r in ok_rows if r.get("version_header") and r["version_header"] != BASE_VERSION]
    base_after = False
    seen_non_base = False
    for r in ok_rows:
        if r.get("version_header") == BASE_VERSION and seen_non_base:
            base_after = True
        elif r.get("version_header") and r["version_header"] != BASE_VERSION:
            seen_non_base = True
    add("V5", not mism and all(a <= b for a, b in zip(order, order[1:]) if a is not None and b is not None) and not base_after,
        "header and body name the same version on every answer, and versions never go backwards", header_body_mismatches=mism[:10], backwards=base_after)
    counters = (metrics.get("stream") or {}).get("counters") or {}
    rejected = {k: v for k, v in counters.items() if "reject" in k and v}
    add("V6", not rejected and not (metrics.get("stream") or {}).get("consumer_error") and not (metrics.get("stream") or {}).get("applier_error") and health.get("status") == "ok",
        "the server rejected no frame and reported no consumer or applier error", rejected=rejected, health=health.get("status"),
        consumer_error=(metrics.get("stream") or {}).get("consumer_error"), applier_error=(metrics.get("stream") or {}).get("applier_error"))
    tlog = (live / "trainer.log").read_text(errors="replace") if (live / "trainer.log").is_file() else ""
    assigns = len(re.findall(r"Partition assignment:", tlog))
    rebal = len(re.findall(r"(?i)rebalanc|Revoking previously assigned|Discarding", tlog))
    got = re.findall(r"total_messages_seen=(\d+)", tlog)
    seen_n = int(got[-1]) if got else None
    ok7 = assigns == 1 and rebal == 0 and (expected_training_records is None or seen_n == expected_training_records)
    add("V7", ok7, "one partition assignment, no rebalance, and every training record reached the trainer", assignments=assigns, rebalance_lines=rebal,
        trainer_total_messages_seen=seen_n, expected_records=expected_training_records)
    return {"passed": all(c["ok"] for c in checks), "checks": checks, "served_versions": seen, "approved": approved, "refused": refused, "answers": len(ok_rows)}


def compare_with_in_process(live_dir: Path, ref_dir: Path) -> Dict[str, Any]:
    """Decision-by-decision comparison of a Kafka run with the in-process run of the same seed (every policy, every check)."""
    def load(d: Path) -> Dict[Tuple[str, int], Dict[str, Any]]:
        return {(r["policy"], r["step"]): r for r in _jsonl(d / "gate" / "gate_decisions.jsonl") if r.get("policy") != "record_only"}

    def shas(d: Path) -> Dict[Tuple[str, str], str]:
        out: Dict[Tuple[str, str], str] = {}
        for f in (d / "gate").glob("registry_*.json"):
            pol = f.stem[len("registry_"):]
            for v, e in json.loads(f.read_text()).get("versions", {}).items():
                out[(pol, v)] = e.get("adapter_sha")
        return out

    a, b = load(live_dir), load(ref_dir)
    only_live = sorted({k[0] for k in a} - {k[0] for k in b})            # policies that exist in only one of the runs (the exploratory shadow arms of the live run) are not compared
    only_ref = sorted({k[0] for k in b} - {k[0] for k in a})
    common = {k[0] for k in a} & {k[0] for k in b}
    a, b = {k: v for k, v in a.items() if k[0] in common}, {k: v for k, v in b.items() if k[0] in common}
    keys = sorted(set(a) | set(b))
    diffs, same = [], 0
    for k in keys:
        ra, rb = a.get(k), b.get(k)
        if ra is None or rb is None:
            diffs.append({"policy": k[0], "step": k[1], "what": "missing in " + ("kafka" if ra is None else "in-process")})
        elif bool(ra["promoted"]) != bool(rb["promoted"]) or ra.get("status") != rb.get("status"):
            diffs.append({"policy": k[0], "step": k[1], "what": "decision differs", "kafka": [ra["promoted"], ra.get("status")], "in_process": [rb["promoted"], rb.get("status")]})
        else:
            same += 1
    sa, sb = shas(live_dir), shas(ref_dir)
    common = sorted(set(sa) & set(sb))
    identical = sum(1 for k in common if sa[k] == sb[k])
    return {"decisions_compared": len(keys), "decisions_identical": same, "differences": diffs, "policies_only_in_live_run": only_live, "policies_only_in_in_process_run": only_ref, "candidate_digests_compared": len(common), "candidate_digests_identical": identical,
            "note": "identical digests mean the two runs trained bit-identically (expected on CPU; on a GPU, kernels are not bit-deterministic and small differences are normal)"}


# --------------------------------------------------------------------------------------------------------------- the run
@dataclasses.dataclass
class LiveSettings:
    kafka_port: int = 9092
    server_port: int = 8000
    client_interval_s: float = 1.0
    startup_timeout_s: float = 1500.0       # Qwen from the Hugging Face cache on a fresh Colab VM
    max_wall_s: float = 4 * 3600.0
    settle_timeout_s: float = 180.0
    kafka_home: Optional[str] = None
    keep_broker: bool = False
    publisher: str = PUBLISHER          # the policy whose approved versions are sent to the server; the clean-stream latency test uses A_no_gate (every candidate, many promotions)


def _prompts_from_stream(stream: Path, template: str, n: int = 40) -> List[str]:
    from jinja2 import Template
    tpl = Template(template)
    out: List[str] = []
    with stream.open(encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                out.append(tpl.render(input=json.loads(ln)["input"]))
            if len(out) >= n:
                break
    if not out:
        raise LiveError(f"the stream file {stream} is empty")
    return out


def _wait(pred: Callable[[], bool], timeout_s: float, what: str, procs: Sequence[Proc] = (), poll_s: float = 1.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        for p in procs:
            if p.poll() is not None:
                raise LiveError(f"{p.name} exited with code {p.poll()} while waiting for {what}. Log tail:\n{p.tail()}")
        if pred():
            return
        time.sleep(poll_s)
    raise LiveError(f"timed out after {timeout_s:.0f}s waiting for {what}")


def run_live(work: Path, run_dir: Path, base_cfg: Dict[str, Any], stream: Path, *, settings: LiveSettings, device: Optional[str], prompt_template: str,
             log: Callable[[str], None] = print) -> Dict[str, Any]:
    """Start broker, server, client, trainer and producer; wait for the trainer to finish; collect raw evidence. Raises LiveError with the failing process's log tail."""
    root = repo_root()
    archived = archive_failed_attempt(run_dir)
    if archived:
        log(f"[live] an unfinished earlier attempt was kept as {archived.name}; starting again from the beginning")
    live = run_dir / "live"
    live.mkdir(parents=True, exist_ok=True)
    rid = time.strftime("%Y%m%d%H%M%S") + "-" + hashlib.sha1(os.urandom(8)).hexdigest()[:6]
    broker = ensure_broker(work, port=settings.kafka_port, kafka_home=Path(settings.kafka_home) if settings.kafka_home else None, log=log)
    procs: List[Proc] = []
    client: Optional[Client] = None
    t0 = time.time()
    try:
        port = free_port(settings.server_port)
        cfg = live_config(base_cfg, stream=stream, run_dir=run_dir, bootstrap=broker.bootstrap, rid=rid, port=port, server_device=device, publisher=settings.publisher)
        cfg_path = live / "live_config.yaml"
        import yaml
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=True), encoding="utf-8")
        create_topics(broker.bootstrap, [cfg["kafka"]["training_topic"], cfg["kafka"]["lora_updates_topic"]])
        env = {**os.environ, "PYTHONPATH": str(root) + os.pathsep + os.environ.get("PYTHONPATH", ""), "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
        dev_args = ["--device", device] if device else []
        server = Proc("inference server", [sys.executable, str(root / "inference.py"), "--config", str(cfg_path), "--port", str(port), *dev_args], live / "server.log", cwd=root, env=env)
        procs.append(server)
        base_url = f"http://127.0.0.1:{port}"

        def server_ready() -> bool:
            try:
                code, _, _ = _http(base_url + "/health", timeout=5)
                if code != 200:
                    return False
                _, m, _ = _http(base_url + "/metrics", timeout=5)
                return bool((m.get("stream") or {}).get("consumer_ready"))
            except (urllib.error.URLError, OSError, ValueError):
                return False
        log(f"[live] waiting for the inference server on {base_url} (loads the base model, then joins the weights topic)...")
        _wait(server_ready, settings.startup_timeout_s, "the inference server to be healthy with its Kafka listener assigned", [server])
        log(f"[live] server ready after {time.time() - t0:.0f}s")
        client = Client(base_url, _prompts_from_stream(stream, prompt_template), live / "client.jsonl", settings.client_interval_s)
        client.start()
        trainer = Proc("trainer", [sys.executable, str(root / "trainer.py"), "--config", str(cfg_path), *dev_args], live / "trainer.log", cwd=root, env=env)
        procs.append(trainer)
        producer = Proc("producer", [sys.executable, str(root / "producer.py"), "--config", str(cfg_path)], live / "producer.log", cwd=root, env=env)
        procs.append(producer)
        t_train = time.time()
        deadline = t_train + settings.max_wall_s
        while trainer.poll() is None:
            if server.poll() is not None:
                raise LiveError(f"the inference server died during training (exit {server.poll()}). Log tail:\n{server.tail()}")
            if producer.poll() not in (None, 0):
                raise LiveError(f"the producer failed (exit {producer.poll()}). Log tail:\n{producer.tail()}")
            if time.time() > deadline:
                raise LiveError(f"the trainer did not finish within {settings.max_wall_s:.0f}s")
            time.sleep(2.0)
        if trainer.poll() != 0:
            raise LiveError(f"the trainer exited with code {trainer.poll()}. Log tail:\n{trainer.tail()}")
        producer.proc.wait(timeout=120)
        if producer.poll() != 0:
            raise LiveError(f"the producer exited with code {producer.poll()}. Log tail:\n{producer.tail()}")
        train_wall = time.time() - t_train
        log(f"[live] trainer finished after {train_wall / 60:.1f} min; waiting for the server to apply the last approved version")
        last_approved = None
        dec = [d for d in _jsonl(run_dir / "gate" / "gate_decisions.jsonl") if d.get("policy") == settings.publisher and d.get("promoted")]
        if dec:
            last_approved = dec[-1]["version"]

        def settled() -> bool:
            _, a, _ = _http(base_url + "/adapter", timeout=10)
            return last_approved is None or _step_of(a.get("active_version", "")) == _step_of(last_approved)
        _wait(settled, settings.settle_timeout_s, f"the server to serve {last_approved}", [server], poll_s=1.0)
        time.sleep(max(2 * settings.client_interval_s, 2.0))   # a few more answers from the final version
        client.stop()
        for name, path in (("adapter_final", "/adapter"), ("adapter_history", "/adapter/history"), ("metrics_final", "/metrics"), ("health_final", "/health")):
            _, body, _ = _http(base_url + path, timeout=30)
            (live / f"{name}.json").write_text(json.dumps(body, indent=1, sort_keys=True, default=str), encoding="utf-8")
        frames = read_topic_frames(broker.bootstrap, cfg["kafka"]["lora_updates_topic"])
        (live / "topic_frames.json").write_text(json.dumps(frames, indent=1, default=str), encoding="utf-8")
        n_train_topic = count_topic(broker.bootstrap, cfg["kafka"]["training_topic"])
        return {"rid": rid, "bootstrap": broker.bootstrap, "broker_owned": broker.owned, "server_url": base_url, "topics": [cfg["kafka"]["training_topic"], cfg["kafka"]["lora_updates_topic"]],
                "training_topic_records": n_train_topic, "train_wall_s": train_wall, "wall_s": time.time() - t0, "client_requests": client.n, "client_errors": client.errors,
                "exit_codes": {"trainer": trainer.poll(), "producer": producer.poll()}, "config_path": str(cfg_path), "archived_attempt": archived.name if archived else None}
    finally:
        if client is not None and client.is_alive():
            client.stop()
        for p in reversed(procs):
            p.stop()
        if not settings.keep_broker:
            broker.stop()
