"""Evaluation utilities and scoring formulas.

This module computes the following common metrics for POS tagging:

- Token accuracy:

    accuracy = (# correct tags) / (total tokens)

- Per-tag precision, recall and F1 for each tag t:

    precision(t) = TP(t) / (TP(t) + FP(t))
    recall(t)    = TP(t) / (TP(t) + FN(t))
    F1(t)        = 2 * precision(t) * recall(t) / (precision(t) + recall(t))

  where TP(t) is the number of tokens with gold==pred==t,
  FP(t) counts tokens predicted as t but gold!=t, and
  FN(t) counts tokens gold==t but predicted differently.

Additionally the most frequent (gold, predicted) confusion pairs are collected to
help inspect systematic errors.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Protocol

Sentence = list[tuple[str, str]]


class Tagger(Protocol):
    def predict(self, tokens: list[str]) -> list[str]:
        ...


@dataclass
class EvalResult:
    accuracy: float
    total: int
    correct: int
    per_tag: dict[str, dict[str, float]]
    confusion_top: list[tuple[tuple[str, str], int]]


def evaluate_tagger(tagger: Tagger, sentences: list[Sentence]) -> EvalResult:
    total = 0
    correct = 0

    tp = Counter()
    fp = Counter()
    fn = Counter()
    confusion = Counter()

    for sent in sentences:
        words = [w for w, _ in sent]
        gold_tags = [t for _, t in sent]
        pred_tags = tagger.predict(words)

        for g, p in zip(gold_tags, pred_tags):
            total += 1
            if g == p:
                correct += 1
                tp[g] += 1
            else:
                fp[p] += 1
                fn[g] += 1
                confusion[(g, p)] += 1

    tag_set = sorted(set(tp) | set(fp) | set(fn))
    per_tag: dict[str, dict[str, float]] = {}
    for tag in tag_set:
        precision = tp[tag] / (tp[tag] + fp[tag]) if tp[tag] + fp[tag] else 0.0
        recall = tp[tag] / (tp[tag] + fn[tag]) if tp[tag] + fn[tag] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_tag[tag] = {"precision": precision, "recall": recall, "f1": f1}

    return EvalResult(
        accuracy=correct / total if total else 0.0,
        total=total,
        correct=correct,
        per_tag=per_tag,
        confusion_top=confusion.most_common(10),
    )


def print_report(result: EvalResult) -> None:
    print(f"Tokens: {result.total}")
    print(f"Accuracy: {result.accuracy:.4f} ({result.correct}/{result.total})")
    print("Top tag metrics:")
    for tag, scores in sorted(result.per_tag.items(), key=lambda x: x[1]["f1"], reverse=True)[:10]:
        print(
            f"  {tag:>6} | P={scores['precision']:.3f} "
            f"R={scores['recall']:.3f} F1={scores['f1']:.3f}"
        )
    if result.confusion_top:
        print("Most frequent confusions (gold -> pred):")
        for (gold, pred), cnt in result.confusion_top:
            print(f"  {gold:>6} -> {pred:<6} : {cnt}")

