"""Typed configuration v2: schema, v1 migration, layered resolution with source tracking."""

from infinitune.config.migrate import detect_version, migrate, to_legacy_dict  # noqa: F401
from infinitune.config.resolve import ConfigError, Resolved, diff_against, explain, resolve  # noqa: F401
from infinitune.config.schema import SCHEMA_VERSION, ConfigV2, field_meta, json_schema  # noqa: F401
