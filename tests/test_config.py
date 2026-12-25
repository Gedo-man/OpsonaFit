import re
from pathlib import Path

from opsonafit.config import Settings

ROOT = Path(__file__).resolve().parents[1]
ENV_ONLY = {"GROQ_MODELS", "OTEL_TRACES_EXPORTER"}  # read with os.getenv, not Settings


def test_env_example_lists_only_settings_the_app_reads():
    text = (ROOT / ".env.example").read_text()
    names = set(re.findall(r"^#?\s*([A-Z][A-Z0-9_]+)=", text, re.M))
    known = {f.upper() for f in Settings.model_fields} | ENV_ONLY
    assert names - known == set()
