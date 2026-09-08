"""Spotify AI Assistant Gateway Entrypoint.

Provides backwards-compatible entrypoint forwarding to the modular `app.main:app` instance.
"""
from app.main import app

__all__ = ["app"]
