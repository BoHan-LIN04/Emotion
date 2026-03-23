from __future__ import annotations

from collections import Counter
from typing import Iterable


def normalize_token(token: str) -> str:
    return token.strip(".,!?;:()[]{}\"'`-_/").lower()


def keyword_summary(texts: Iterable[str], top_k: int = 8) -> list[str]:
    counter: Counter[str] = Counter()
    for text in texts:
        for token in text.split():
            norm = normalize_token(token)
            if len(norm) >= 3:
                counter[norm] += 1
    return [token for token, _ in counter.most_common(top_k)]
