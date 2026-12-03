"""Shared by every approach: SHA-256 hashes used as content identifiers."""

import hashlib


def sha256_bytes(data: bytes) -> str:
    """Lower-case hex SHA-256 of the bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Lower-case hex SHA-256 of the UTF-8 encoded text."""
    return sha256_bytes(text.encode("utf-8"))
