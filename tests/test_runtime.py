import sys

import pytest

from infinitune.train.runtime import (OutOfMemoryAtMinimum, SleepInhibitor, StepProfiler, SwapWatch, is_oom, run_with_auto_batch, runtime_findings,
                                      throughput_drop)


class FakeOOM(RuntimeError):
    pass


def test_is_oom_recognises_framework_messages_and_memory_errors():
    assert is_oom(MemoryError()) and is_oom(RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"))
    assert is_oom(RuntimeError("MPS backend out of memory (MPS allocated: 9 GB)")) and is_oom(type("OutOfMemoryError", (Exception,), {})("x"))
    assert not is_oom(ValueError("out of memory")) and not is_oom(RuntimeError("shape mismatch"))


def test_auto_batch_halves_keeps_effective_batch_and_logs_each_step():
    events, calls = [], []

    def step(mb, acc):
        calls.append((mb, acc))
        if mb > 2:
            raise RuntimeError("CUDA out of memory")
        return "done"

    res, mb, acc, hist = run_with_auto_batch(step, 8, 2, on_event=lambda k, d: events.append((k, d)), free_memory=lambda: events.append(("freed", {})))
    assert res == "done" and (mb, acc) == (2, 8) and mb * acc == 16
    assert calls == [(8, 2), (4, 4), (2, 8)] and [h["to_micro_batch"] for h in hist] == [4, 2]
    assert [k for k, _ in events].count("auto_batch") == 2 and [k for k, _ in events].count("freed") == 2


def test_auto_batch_raises_a_clear_error_at_the_floor_and_passes_other_errors_through():
    with pytest.raises(OutOfMemoryAtMinimum, match="memory fix"):
        run_with_auto_batch(lambda mb, acc: (_ for _ in ()).throw(RuntimeError("out of memory")), 2, 1)
    with pytest.raises(KeyError):
        run_with_auto_batch(lambda mb, acc: (_ for _ in ()).throw(KeyError("bug")), 4, 1)
    with pytest.raises(ValueError):
        run_with_auto_batch(lambda mb, acc: 1, 0, 1)


def test_auto_batch_odd_effective_batches_are_preserved_or_rounded_and_logged():
    seen = []

    def step(mb, acc):
        seen.append((mb, acc))
        if mb > 1:
            raise RuntimeError("out of memory")

    _, mb, acc, hist = run_with_auto_batch(step, 3, 5)
    assert (mb, acc) == (1, 15) and mb * acc == 15


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_profiler_breakdown_and_pad_share():
    c = Clock()
    p = StepProfiler(clock=c)
    for _ in range(4):
        with p.section("data_wait"):
            c.t += 0.1
        with p.section("forward"):
            c.t += 0.5
        with p.section("backward"):
            c.t += 0.4
        p.note_batch(300, 400)
        p.end_step()
    b = p.breakdown()
    assert b["data_wait"] == pytest.approx(0.1) and b["forward"] == pytest.approx(0.5) and sum(b.values()) == pytest.approx(1.0)
    assert p.pad_share() == pytest.approx(0.25)
    sig = p.signals(measured_peak=2e9, usable=16e9, micro_batch=2)
    assert sig["step_time"] == pytest.approx(1.0) and sig["micro_batch_small"] is True


def test_runtime_findings_come_from_the_catalog_rules():
    ids = {f["id"] for f in runtime_findings({"data_wait": 0.2, "step_time": 1.0, "pad_share": 0.4, "measured_peak": 2e9, "usable": 16e9, "micro_batch_small": True})}
    assert {"input_bound", "padding_waste", "memory_headroom_unused"} <= ids and "compute_bound" not in ids
    quiet = runtime_findings({"data_wait": 0.01, "step_time": 1.0, "pad_share": 0.05})
    assert quiet == []
    assert runtime_findings({}) == []                                                   # nothing measured -> nothing claimed


def test_swap_watch_fires_only_when_swap_grows_and_steps_slow_down():
    swap = iter([0, 0, 0, 0, 0, 0, 0.3e9, 0.7e9, 1.2e9, 1.9e9])
    w = SwapWatch(lambda: next(swap), warmup=5, window=4)
    fired = [w.check(t) for t in [1.0] * 6 + [1.2, 3.5, 4.5, 6.0]]
    assert fired[:7] == [None] * 7 and any(f and f["id"] == "swapping" for f in fired[7:])
    # slow steps but no swap growth (e.g. a heavy eval) must not fire
    w2 = SwapWatch(lambda: 1e9, warmup=3)
    assert all(w2.check(t) is None for t in [1, 1, 1, 5, 6, 7])


def test_throughput_drop():
    hist = [100.0] * 10 + [100.0] * 5 + [60.0] * 10
    assert throughput_drop(hist) == pytest.approx(0.4)
    assert throughput_drop([100.0] * 30) is None and throughput_drop([100.0] * 5) is None


def test_sleep_inhibitor_platform_paths_and_failure_is_reported_not_raised():
    started = []

    class P:
        def __init__(self, cmd):
            started.append(cmd)
            self.terminated = False

        def terminate(self):
            self.terminated = True

    with SleepInhibitor("darwin", popen=P) as s:
        assert s.active and started[0][0] == "caffeinate"
    assert not s.active
    with SleepInhibitor("linux", popen=P) as s2:
        assert s2.active and started[-1][0] == "systemd-inhibit"

    def boom(cmd):
        raise FileNotFoundError("no such program")
    with SleepInhibitor("linux", popen=boom) as s3:
        assert not s3.active and "could not inhibit" in s3.reason
    with SleepInhibitor("plan9") as s4:
        assert not s4.active and "no sleep inhibitor" in s4.reason


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows API")
def test_sleep_inhibitor_real_windows_call():
    with SleepInhibitor() as s:
        assert s.active
    assert not s.active
