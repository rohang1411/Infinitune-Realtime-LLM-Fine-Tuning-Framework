"""Fit: will this run on this machine, how long, and what to change (plan Phase 3)."""

from infinitune.fit.advisor import Advice, Settings, advise, render_text
from infinitune.fit.doctor import Device, Machine, cpu_machine, doctor, machine_from_catalog
from infinitune.fit.estimator import (Arch, Calibration, UnsupportedModel, arch_from_catalog, arch_from_hf_config, disk_estimate, eta_seconds,
                                      train_memory, verdict)

__all__ = ["Advice", "Settings", "advise", "render_text", "Device", "Machine", "cpu_machine", "doctor", "machine_from_catalog",
           "Arch", "Calibration", "UnsupportedModel", "arch_from_catalog", "arch_from_hf_config", "disk_estimate", "eta_seconds",
           "train_memory", "verdict"]
