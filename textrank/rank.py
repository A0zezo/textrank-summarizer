"""TextRank: rank sentences by how much they overlap with the other sentences, then take the top ones.

The graph has one node per sentence and an edge weighted by word overlap. PageRank's iteration runs on
that graph, so a sentence scores highly when it is similar to many others, or similar to sentences that
are themselves similar to many. The summary is the highest-scoring sentences put back in their original
order, which is the usual convention and the only way the result reads like prose.
"""
from __future__ import annotations

import math
import re

_WORD = re.compile(r"[a-z0-9']+")
_BOUNDARY = re.compile(r"(?<=[.!?])\s+")

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "of", "to", "in", "on", "for", "with",
    "is", "are", "was", "were", "be", "been", "it", "its", "this", "that", "these", "those",
    "as", "at", "by", "from", "we", "you", "they", "he", "she", "i", "not", "no", "do", "does",
}


def split_sentences(text: str) -> list[str]:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    return [part.strip() for part in _BOUNDARY.split(cleaned) if part.strip()]


def _words(sentence: str) -> set[str]:
    return {word for word in _WORD.findall(sentence.lower()) if word not in STOPWORDS}


def similarity(first: str, second: str) -> float:
    """Overlap of the two sentences' content words, normalised by their lengths."""
    left, right = _words(first), _words(second)
    if not left or not right:
        return 0.0
    return len(left & right) / math.sqrt(len(left) * len(right))


def rank(text: str, damping: float = 0.85, iterations: int = 50, tolerance: float = 1e-8):
    """Return [(sentence, score)] in original order."""
    if not 0 < damping < 1:
        raise ValueError("damping must be between 0 and 1")
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    sentences = split_sentences(text)
    if not sentences:
        raise ValueError("no sentences to rank")
    count = len(sentences)
    weights = [[0.0] * count for _ in range(count)]
    for i in range(count):
        for j in range(i + 1, count):
            weight = similarity(sentences[i], sentences[j])
            weights[i][j] = weights[j][i] = weight
    scores = [1.0 / count] * count
    for _ in range(iterations):
        updated = []
        for i in range(count):
            total = 0.0
            for j in range(count):
                if weights[j][i] == 0:
                    continue
                outgoing = sum(weights[j])
                if outgoing:
                    total += weights[j][i] / outgoing * scores[j]
            updated.append((1 - damping) / count + damping * total)
        change = sum(abs(new - old) for new, old in zip(updated, scores))
        scores = updated
        if change < tolerance:
            break
    return list(zip(sentences, scores))


def summarize(text: str, sentences: int = 3) -> list[str]:
    if sentences < 1:
        raise ValueError("sentences must be at least 1")
    ranked = rank(text)
    chosen = sorted(ranked, key=lambda item: item[1], reverse=True)[:sentences]
    order = {sentence: index for index, (sentence, _) in enumerate(ranked)}
    return [sentence for sentence, _ in sorted(chosen, key=lambda item: order[item[0]])]
