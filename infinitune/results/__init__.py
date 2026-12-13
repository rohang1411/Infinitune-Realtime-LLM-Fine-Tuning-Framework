"""Results dashboard data layer: find result files, read them (folders, zips, CSV, Excel, JSON/JSONL, Parquet), turn known
formats into tidy tables, and compute the headline facts. The browser page (``service/static/results.*``) draws them."""

from .bundle import build_bundle, compute_fact, default_roots, load_registry, select

__all__ = ["build_bundle", "compute_fact", "default_roots", "load_registry", "select"]
