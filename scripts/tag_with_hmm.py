"""Load a pickled TrigramHMMTagger and tag sentences from a text file.

Input: a text file with one sentence per line (tokens separated by whitespace).
Output: writes predicted tags in CoNLL-U (minimal) or TSV format.

Usage examples:
  python scripts/tag_with_hmm.py --model models/hmm_rowiki.pkl --input data/wiki_sentences.txt --output data/wiki_pred.conllu

  python scripts/tag_with_hmm.py --model models/hmm_rowiki.pkl --input data/wiki_sentences.txt --format tsv --output -
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Iterable

# Make project importable
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from nlptagger.hmm import TrigramHMMTagger


def iter_lines(path: Path) -> Iterable[str]:
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            yield line.rstrip("\n")


def main() -> None:
    p = argparse.ArgumentParser(description="Tag sentences with a saved HMM model")
    p.add_argument("--model", required=True, help="Path to pickled HMM (pickle file)")
    p.add_argument("--input", required=True, help="Text file with one sentence per line")
    p.add_argument("--output", required=True, help="Output file (use '-' for stdout)")
    p.add_argument("--format", choices=["conllu", "tsv"], default="conllu", help="Output format")
    p.add_argument("--use-spacy-tokenizer", action="store_true", help="Run spaCy tokenizer on each input line before tagging")
    p.add_argument("--spacy-model", default="ro_core_news_sm", help="spaCy model to use for tokenization when --use-spacy-tokenizer is set")
    args = p.parse_args()

    model_path = Path(args.model)
    with model_path.open("rb") as fh:
        hmm: TrigramHMMTagger = pickle.load(fh)

    if not hmm.trained:
        raise SystemExit("Loaded HMM is not trained")

    lines = iter_lines(Path(args.input))
    out_fh = sys.stdout if args.output == "-" else open(args.output, "w", encoding="utf-8")

    sent_idx = 1
    nlp = None
    if args.use_spacy_tokenizer:
        try:
            import spacy
        except ImportError as exc:
            raise RuntimeError("spaCy is required for --use-spacy-tokenizer. Install it: pip install spacy") from exc
        try:
            # load with heavy components disabled for speed
            nlp = spacy.load(args.spacy_model, disable=["parser", "tagger", "ner", "lemmatizer"])
        except OSError:
            # fallback: try to load without disabling (some models may not have components)
            nlp = spacy.load(args.spacy_model)
    try:
        for line in lines:
            text = line.strip()
            if not text:
                continue
            if args.use_spacy_tokenizer and nlp is not None:
                # Use spaCy tokenizer for consistent tokenization
                doc = nlp.make_doc(text)
                tokens = [t.text for t in doc]
            else:
                tokens = text.split()
            tags = hmm.predict(tokens)

            if args.format == "conllu":
                out_fh.write(f"# sent_id = pred-{sent_idx}\n")
                out_fh.write(f"# text = {text}\n")
                for i, (tok, tag) in enumerate(zip(tokens, tags), start=1):
                    out_fh.write(f"{i}\t{tok}\t_\t{tag}\t_\t_\t0\tdep\t_\t_\n")
                out_fh.write("\n")
            else:
                # TSV: token\tpred_tag per line, blank line between sentences
                for tok, tag in zip(tokens, tags):
                    out_fh.write(f"{tok}\t{tag}\n")
                out_fh.write("\n")

            sent_idx += 1
    finally:
        if out_fh is not sys.stdout:
            out_fh.close()


if __name__ == "__main__":
    main()

