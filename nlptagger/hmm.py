from __future__ import annotations

"""Trigram HMM POS tagger implementation.

This module implements a Hidden Markov Model (HMM) for POS tagging with
trigram transitions and smoothed emissions. The key components are:

- Transition probabilities P(t_k | t_{k-2}, t_{k-1}) modeled with
  interpolation of trigram, bigram and unigram MLE estimates::

      P_trans(w,u,v) = \\lambda_1 * P_MLE(v | w,u)
                      + \\lambda_2 * P_MLE(v | u)
                      + \\lambda_3 * P_MLE(v)

  where the MLE estimates are:
      P_MLE(v | w,u) = C(w,u,v) / C(w,u)
      P_MLE(v | u)   = C(u,v)   / C(u)
      P_MLE(v)       = C(v)     / N

  \\lambda_i are non-negative interpolation weights that sum to 1.

- Emission probabilities P(word | tag) are smoothed with add-k (Laplace-like)
  smoothing::

      P_emit(word | tag) = (C(tag->word) + k) / (C(tag) + k * V)

  where V is the emission vocabulary size (including signature tokens).

- Decoding uses the Viterbi algorithm in log-space to avoid underflow. The
  DP recurrence for positions k, with tags u (k-1) and v (k), is::

      pi(k,u,v) = max_w [ pi(k-1,w,u) + log P_trans(w,u,v) + log P_emit(word_k|v) ]

  Backpointers recover the best tag sequence. At the sentence boundaries we
  use special START and STOP symbols.

Unknown-word handling: rare words (frequency <= unk_threshold) are mapped to
signature tokens (e.g. <UNK_NUM>, <UNK_CAP>, <UNK_SUFFIX>) to share emission
probability mass across unseen surface forms.
"""

import math
from collections import Counter, defaultdict
from typing import Iterable

Sentence = list[tuple[str, str]]
START = "<s>"
STOP = "</s>"


class TrigramHMMTagger:
    def __init__(
        self,
        unk_threshold: int = 1,
        emission_k: float = 0.1,
        transition_lambdas: tuple[float, float, float] = (0.7, 0.2, 0.1),
    ) -> None:
        self.unk_threshold = unk_threshold
        self.emission_k = emission_k
        self.l1, self.l2, self.l3 = transition_lambdas

        total = self.l1 + self.l2 + self.l3
        if total <= 0:
            raise ValueError("Interpolation lambdas must sum to > 0")
        self.l1, self.l2, self.l3 = self.l1 / total, self.l2 / total, self.l3 / total

        self.tags: set[str] = set()
        self.word_counts: Counter[str] = Counter()
        self.emission_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.tag_counts: Counter[str] = Counter()

        self.unigram_counts: Counter[str] = Counter()
        self.bigram_counts: Counter[tuple[str, str]] = Counter()
        self.trigram_counts: Counter[tuple[str, str, str]] = Counter()
        self.bigram_context_counts: Counter[tuple[str, str]] = Counter()

        self.total_tag_tokens: int = 0
        self.vocab_size: int = 0
        self.trained: bool = False

    def fit(self, sentences: Iterable[Sentence], silver_sentences: Iterable[Sentence] | None = None, silver_weight: float = 1.0) -> None:
        """Estimate counts from gold and optional silver-tagged sentences.

        Parameters
        - sentences: gold sentences (iterable of list[(word, tag)])
        - silver_sentences: optional silver sentences (same format), counts will be scaled
        - silver_weight: float weight to multiply counts from silver data

        The function accumulates fractional counts when `silver_weight` is not 1.0
        so the model receives soft weighting between gold and silver data.
        """

        gold = list(sentences)
        silver = list(silver_sentences) if silver_sentences is not None else []

        if not gold and not silver:
            raise ValueError("Training data is empty")

        # Reset counts for fresh fit
        self.tags = set()
        self.word_counts = Counter()
        self.emission_counts = defaultdict(Counter)
        self.tag_counts = Counter()
        self.unigram_counts = Counter()
        self.bigram_counts = Counter()
        self.trigram_counts = Counter()
        self.bigram_context_counts = Counter()
        self.total_tag_tokens = 0

        # Count raw word frequencies (gold + weighted silver)
        for sent in gold:
            for word, _ in sent:
                self.word_counts[word] += 1

        for sent in silver:
            for word, _ in sent:
                # Add fractional occurrences from silver
                self.word_counts[word] += float(silver_weight)

        # Helper to accumulate counts with a multiplier
        def _accumulate(sent_list: Iterable[Sentence], weight: float) -> None:
            for sent in sent_list:
                tags = [tag for _, tag in sent]
                self.tags.update(tags)

                padded = [START, START, *tags, STOP]
                for i in range(2, len(padded)):
                    w, u, v = padded[i - 2], padded[i - 1], padded[i]
                    self.trigram_counts[(w, u, v)] += weight
                    self.bigram_context_counts[(w, u)] += weight
                    self.bigram_counts[(u, v)] += weight
                    self.unigram_counts[v] += weight

                for word, tag in sent:
                    obs = self._normalize_observation(word)
                    self.emission_counts[tag][obs] += weight
                    self.tag_counts[tag] += weight
                    self.total_tag_tokens += weight

        # Accumulate gold with weight 1.0
        _accumulate(gold, 1.0)
        # Accumulate silver with provided silver_weight
        if silver:
            _accumulate(silver, float(silver_weight))

        # Emission vocabulary size (distinct observation symbols across tags)
        self.vocab_size = len({obs for c in self.emission_counts.values() for obs in c})
        self.trained = True

    def predict(self, tokens: list[str]) -> list[str]:
        if not self.trained:
            raise RuntimeError("Tagger must be fit before prediction")
        return self._viterbi_decode(tokens)

    def _normalize_observation(self, word: str) -> str:
        if self.word_counts[word] <= self.unk_threshold:
            return self._word_signature(word)
        return word

    def _word_signature(self, word: str) -> str:
        lower = word.lower()
        if any(ch.isdigit() for ch in word):
            return "<UNK_NUM>"
        if "-" in word:
            return "<UNK_HYPHEN>"
        if word[:1].isupper():
            return "<UNK_CAP>"
        if lower.endswith(("ul", "ului", "elor", "ilor", "ea", "iei", "ate", "ment")):
            return "<UNK_SUFFIX>"
        return "<UNK>"

    def _emission_prob(self, tag: str, word: str) -> float:
        obs = word if word in self.word_counts else self._word_signature(word)
        count = self.emission_counts[tag][obs]
        denom = self.tag_counts[tag] + self.emission_k * (self.vocab_size + 8)
        return (count + self.emission_k) / max(denom, 1e-12)

    def _transition_prob(self, w: str, u: str, v: str) -> float:
        tri_num = self.trigram_counts[(w, u, v)]
        tri_den = self.bigram_context_counts[(w, u)]
        tri = tri_num / tri_den if tri_den else 0.0

        bi_num = self.bigram_counts[(u, v)]
        bi_den = self.unigram_counts[u]
        bi = bi_num / bi_den if bi_den else 0.0

        uni = self.unigram_counts[v] / self.total_tag_tokens if self.total_tag_tokens else 0.0

        return self.l1 * tri + self.l2 * bi + self.l3 * uni

    def _viterbi_decode(self, words: list[str]) -> list[str]:
        tags = sorted(self.tags)
        if not words:
            return []

        neg_inf = float("-inf")
        pi: dict[tuple[int, str, str], float] = {(0, START, START): 0.0}
        bp: dict[tuple[int, str, str], str] = {}

        for k in range(1, len(words) + 1):
            curr_word = words[k - 1]
            s_k = tags
            s_km1 = tags if k > 1 else [START]
            s_km2 = tags if k > 2 else [START]

            for u in s_km1:
                for v in s_k:
                    best_score = neg_inf
                    best_tag = START
                    emit = self._emission_prob(v, curr_word)
                    if emit <= 0.0:
                        continue
                    log_emit = math.log(emit)

                    for w in s_km2:
                        prev = pi.get((k - 1, w, u), neg_inf)
                        if prev == neg_inf:
                            continue
                        trans = self._transition_prob(w, u, v)
                        if trans <= 0.0:
                            continue
                        score = prev + math.log(trans) + log_emit
                        if score > best_score:
                            best_score = score
                            best_tag = w

                    if best_score > neg_inf:
                        pi[(k, u, v)] = best_score
                        bp[(k, u, v)] = best_tag

        best_final = neg_inf
        u_best = START
        v_best = START

        s_nm1 = tags if len(words) > 1 else [START]
        s_n = tags

        for u in s_nm1:
            for v in s_n:
                score = pi.get((len(words), u, v), neg_inf)
                if score == neg_inf:
                    continue
                trans = self._transition_prob(u, v, STOP)
                if trans <= 0.0:
                    continue
                score += math.log(trans)
                if score > best_final:
                    best_final = score
                    u_best, v_best = u, v

        if best_final == neg_inf:
            # Fallback for very sparse models: default to most frequent tag.
            default_tag = self.tag_counts.most_common(1)[0][0]
            return [default_tag] * len(words)

        result = [""] * len(words)
        if len(words) == 1:
            result[0] = v_best
            return result

        result[-1] = v_best
        result[-2] = u_best

        for k in range(len(words) - 2, 0, -1):
            result[k - 1] = bp[(k + 2, result[k], result[k + 1])]

        return result

