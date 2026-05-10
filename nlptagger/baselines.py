from __future__ import annotations

"""Simple baseline taggers for comparison.

The MostFrequentTagBaseline assigns to each observed surface form the tag it
was most frequently seen with in the training data. For unknown words it
returns the overall most frequent tag observed in the training set. This
baseline often captures high-frequency nouns and is a useful low-cost
reference point when evaluating more sophisticated models.
"""

from collections import Counter, defaultdict
from typing import Iterable

Sentence = list[tuple[str, str]]


class MostFrequentTagBaseline:
    """Baseline that picks the most frequent tag for each word.

    Training collects per-word tag counts and a global default tag. Prediction
    is a simple lookup with fallback to the default tag.
    """

    def __init__(self) -> None:
        self.word_tag_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.default_tag = "NOUN"

    def fit(self, sentences: Iterable[Sentence], silver_sentences: Iterable[Sentence] | None = None, silver_weight: float = 1.0) -> None:
        """Fit baseline. Optionally include silver sentences with fractional weight.

        This collects per-word tag counts and a global default tag. Silver
        sentences contribute fractional counts (silver_weight) to avoid
        overpowering gold data.
        """
        global_tags = Counter()
        for sent in sentences:
            for word, tag in sent:
                self.word_tag_counts[word][tag] += 1
                global_tags[tag] += 1

        if silver_sentences is not None:
            for sent in silver_sentences:
                for word, tag in sent:
                    self.word_tag_counts[word][tag] += float(silver_weight)
                    global_tags[tag] += float(silver_weight)

        if global_tags:
            self.default_tag = global_tags.most_common(1)[0][0]

    def predict(self, tokens: list[str]) -> list[str]:
        result: list[str] = []
        for token in tokens:
            counts = self.word_tag_counts.get(token)
            if counts:
                result.append(counts.most_common(1)[0][0])
            else:
                result.append(self.default_tag)
        return result

