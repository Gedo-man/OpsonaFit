from pydantic import BaseModel

from app.config import get_settings


_settings = get_settings()


class QueryRequest(BaseModel):
    question: str
    k: int = _settings.default_k
    llm_id: str | None = None


class Doc(BaseModel):
    id: str
    title: str = ""
    text: str
    score: float = 0.0
