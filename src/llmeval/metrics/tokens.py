"""Token accounting when a backend does not report usage."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"\S+")


def count_tokens(text: str) -> int:
    """Count whitespace-separated tokens.

    Real backends report BPE usage. This estimate is only used when they do not,
    and those results are flagged ``tokens_estimated``.
    """
    if not text or not text.strip():
        return 0
    return len(_TOKEN_RE.findall(text))
