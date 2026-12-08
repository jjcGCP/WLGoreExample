"""ASGI entrypoint used exclusively by the Cloud Run container image."""

from gore_demo.server import create_app

app = create_app()
