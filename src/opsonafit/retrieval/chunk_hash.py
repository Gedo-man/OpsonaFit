import hashlib


def content_sha256(text: str) -> str:
    """Identity of chunk text. Same characters always produce the same digest."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()
