"""ASGI entry point: `uvicorn opsonafit.main:app`."""

import logging

from opsonafit.api.app import create_app
from opsonafit.config import get_settings

logging.basicConfig(
    level=get_settings().log_level.upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

app = create_app()
