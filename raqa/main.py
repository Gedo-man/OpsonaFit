"""ASGI entry point: `uvicorn raqa.main:app`."""

import logging

from raqa.api.app import create_app
from raqa.config import get_settings

logging.basicConfig(
    level=get_settings().log_level.upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

app = create_app()
