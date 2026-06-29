from __future__ import annotations


def basic_generation_valid(text: str, expected_tokens: int) -> bool:
    if not text or not text.strip():
        return False
    if expected_tokens <= 0:
        return False
    if "\x00" in text:
        return False
    return True

