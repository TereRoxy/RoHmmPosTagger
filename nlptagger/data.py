from __future__ import annotations

"""Data utilities: CoNLL-U loader and simple train/dev splitting.

The loader extracts FORM (column 2) and UPOS (column 4) from CoNLL-U files and
returns sentences as lists of (word, upos) tuples. Lines beginning with `#` are
treated as comments and empty lines separate sentences.

Note: this project expects already split datasets (train/dev/test). The
split_sentences helper is only provided for small experiments when a separate
dev set is not available.
"""

import random
from pathlib import Path
from typing import Iterable

Sentence = list[tuple[str, str]]


def load_conllu_sentences(path: Path) -> list[Sentence]:
    """Load token/tag pairs from a CoNLL-U file.

    The function returns a list of sentences. Each sentence is a list of
    (FORM, UPOS) tuples. Multi-word tokens (IDs with '-') and empty-node
    lines (IDs with '.') are skipped.
    """
    sentences: list[Sentence] = []
    current: Sentence = []

    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                if current:
                    sentences.append(current)
                    current = []
                continue

            if line.startswith("#"):
                continue

            cols = line.split("\t")
            if len(cols) < 4:
                continue

            token_id = cols[0]
            # Skip multi-word tokens and empty nodes
            if "-" in token_id or "." in token_id:
                continue

            form, upos = cols[1], cols[3]
            current.append((form, upos))

    if current:
        sentences.append(current)

    if not sentences:
        raise ValueError(f"No sentences were parsed from {path}")

    return sentences


def split_sentences(sentences: Iterable[Sentence], dev_ratio: float, seed: int) -> tuple[list[Sentence], list[Sentence]]:
    """Randomly split a sequence of sentences into (train, dev).

    This is a convenience helper for quick experiments. For proper evaluation
    you should use your pre-split `train/dev/test` files.
    """
    all_sentences = list(sentences)
    if not 0.0 < dev_ratio < 1.0:
        raise ValueError("dev_ratio must be between 0 and 1")
    if len(all_sentences) < 2:
        raise ValueError("Need at least 2 sentences to split train/dev")

    random.Random(seed).shuffle(all_sentences)
    cutoff = max(1, int(len(all_sentences) * (1.0 - dev_ratio)))
    cutoff = min(cutoff, len(all_sentences) - 1)
    return all_sentences[:cutoff], all_sentences[cutoff:]

