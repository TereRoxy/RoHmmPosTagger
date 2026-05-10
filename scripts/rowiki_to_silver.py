"""End-to-end: stream sentences from a Wikipedia dump (gensim) into spaCy to build a silver CoNLL-U file.

This script loads spaCy once and processes sentences in a memory-friendly stream.

Examples:
  # Use gensim extractor internally and stream directly to silver output
  python scripts/rowiki_to_silver.py --dump data/rowiki-...xml.bz2 --silver-out data/silver_rowiki.conllu --max-articles 1000

  # Use an existing sentences file
  python scripts/rowiki_to_silver.py --sentences data/wiki_sentences.txt --silver-out data/silver_wiki.conllu

  # Stream from dump, write silver, and also save extracted sentences to a file
  python scripts/rowiki_to_silver.py --dump data/rowiki-...xml.bz2 --silver-out data/silver_rowiki.conllu --write-sentences data/wiki_sentences_streamed.txt --max-articles 1000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import re
from typing import Iterable

# Module-level tokenizer for gensim workers (must be picklable)
def _gensim_tokenizer(text: str, token_min_len: int, token_max_len: int, lower: bool):
    # gensim expects tokenizer_func(text, token_min_len, token_max_len, lower)
    toks = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
    if lower:
        toks = [t.lower() for t in toks]
    # Optionally enforce token length bounds (gensim would normally do this)
    if token_min_len or token_max_len:
        out = []
        for t in toks:
            if token_min_len and len(t) < token_min_len:
                continue
            if token_max_len and token_max_len > 0 and len(t) > token_max_len:
                continue
            out.append(t)
        toks = out
    return toks

# Ensure the repository root is on sys.path so `nlptagger` can be imported
# when running scripts from the `scripts/` directory. This makes it possible
# to run `python scripts/rowiki_to_silver.py` without installing the package.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def iter_sentences_from_file(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield line


def iter_sentences_from_wikidump(dump_path: Path, max_articles: int = 0, lowercase: bool = False):
    # Reuse the logic from scripts/wiki_to_plain_gensim but avoid importing the module
    try:
        from gensim.corpora import WikiCorpus
    except Exception as e:
        raise RuntimeError("gensim is required to stream from the Wikipedia dump") from e

    def sentence_split_regex(text: str):
        parts = re.split(r'(?<=[.!?…])\s+', text)
        out = []
        for p in parts:
            for q in p.splitlines():
                q = q.strip()
                if q:
                    out.append(q)
        return out

    wc = WikiCorpus(str(dump_path), tokenizer_func=_gensim_tokenizer, lower=lowercase)
    for i, tokens in enumerate(wc.get_texts()):
        if max_articles and i >= max_articles:
            break
        text = " ".join(tokens)
        if lowercase:
            text = text.lower()
        # Attach punctuation to previous token and remove stray spaces after opening brackets
        text = re.sub(r"\s+([.,!?;:…])", r"\1", text)
        text = re.sub(r"([\(\[\{])\s+", r"\1", text)
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            continue
        for sent in sentence_split_regex(text):
            yield sent


def main():
    p = argparse.ArgumentParser(description="Stream Wikipedia dump into spaCy to build silver CoNLL-U")
    p.add_argument("--dump", help="Path to Wikipedia XML.bz2 dump (optional if --sentences provided)")
    p.add_argument("--sentences", help="Path to existing sentence file (one per line)")
    p.add_argument("--silver-out", required=True, help="Output CoNLL-U silver file")
    p.add_argument("--spacy-model", default="ro_core_news_sm", help="spaCy model name to use")
    p.add_argument("--batch-size", type=int, default=1000, help="spaCy pipe batch size")
    p.add_argument("--max-articles", type=int, default=0, help="If using --dump, limit number of articles (0=all)")
    p.add_argument("--min-tokens", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=200)
    p.add_argument("--lowercase", action="store_true")
    p.add_argument("--write-sentences", help="If provided, append streamed sentences (one per line) to this path while tagging")
    args = p.parse_args()

    # Load spaCy
    try:
        import spacy
    except ImportError as exc:
        raise RuntimeError("spaCy is required to build silver data. Install it: pip install spacy") from exc

    try:
        nlp = spacy.load(args.spacy_model, disable=["lemmatizer", "ner"])
    except OSError as e:
        raise RuntimeError(f"spaCy model '{args.spacy_model}' not found. Download it: python -m spacy download {args.spacy_model}") from e

    sentences: Iterable[str]
    if args.sentences:
        sentences = iter_sentences_from_file(Path(args.sentences))
    elif args.dump:
        sentences = iter_sentences_from_wikidump(Path(args.dump), max_articles=args.max_articles, lowercase=args.lowercase)
    else:
        raise RuntimeError("Either --sentences or --dump must be provided")

    # Apply simple length filters
    def filtered():
        for s in sentences:
            toks = s.split()
            if len(toks) < args.min_tokens:
                continue
            if len(toks) > args.max_tokens:
                continue
            yield s

    out_path = Path(args.silver_out)
    from nlptagger.silver import stream_build_silver

    # Optionally write streamed sentences to a file while tagging (useful for
    # keeping an intermediate sentences file without a separate extraction pass)
    write_fh = None
    try:
        if getattr(args, "write_sentences", None):
            write_path = Path(args.write_sentences)
            write_path.parent.mkdir(parents=True, exist_ok=True)
            write_fh = write_path.open("a", encoding="utf-8")

            def side_iter():
                for s in filtered():
                    write_fh.write(s + "\n")
                    yield s

            stream_build_silver(nlp, side_iter(), out_path, start_index=1, batch_size=args.batch_size)
        else:
            stream_build_silver(nlp, filtered(), out_path, start_index=1, batch_size=args.batch_size)
    finally:
        if write_fh is not None:
            write_fh.close()


if __name__ == "__main__":
    main()

