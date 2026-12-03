"""Local HTTP service (FastAPI) and the static web UI. Binds to loopback only; see app.py for the security model."""

from infinitune.service.app import create_app, new_token  # noqa: F401
