"""Convert a directory of .srt subtitle files into plain sentence files and a silver CoNLL-U.

This script implements an integrated pipeline:
- walks a directory of .srt files (optionally recursive)
- extracts subtitle text, cleans and splits into sentences
- writes one-sentence-per-line output (optionally chunked)
- runs spaCy on the sentences and writes a minimal CoNLL-U silver file

Usage examples:
  # Produce sentences file and silver conllu from SRT directory
  python examples/srt_to_silver.py --srt-dir data/srt_samples --out-sentences data/srt_sentences.txt --out-conllu data/silver_srt.conllu --spacy-model ro_core_news_lg

  # Recursive search and lowercase sentences
  python examples/srt_to_silver.py --srt-dir data/subtitles --recursive --lowercase --out-sentences data/srt_sentences.txt --out-conllu data/silver_srt.conllu

The script re-uses `nlptagger.silver.stream_build_silver` to create the CoNLL-U
so the produced silver has the same minimal format as other silver builders.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
import sys
from typing import Iterator


def sentence_split_regex(text: str) -> list[str]:
    parts = re.split(r'(?<=[.!?…])\s+', text)
    out: list[str] = []
    for p in parts:
        for q in p.splitlines():
            q = q.strip()
            if q:
                out.append(q)
    return out


def iter_srt_texts(srt_path: Path) -> Iterator[str]:
    """Yield paragraph texts extracted from a single SRT file.

    We ignore index lines and timestamp lines; collect text lines until a blank
    line separates subtitle blocks.
    """
    timestamp_re = re.compile(r"^\d{1,2}:\d{2}:\d{2},\d{3}\s+-->\s+\d{1,2}:\d{2}:\d{2},\d{3}")
    buf: list[str] = []
    with srt_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                if buf:
                    yield " ".join(buf).strip()
                    buf = []
                continue
            # skip numeric indices and timestamp lines
            if line.isdigit() or timestamp_re.match(line):
                continue
            buf.append(line)
    if buf:
        yield " ".join(buf).strip()


def iter_sentences_from_srt_dir(srt_dir: Path, recursive: bool = False, lowercase: bool = False) -> Iterator[str]:
    pattern = "**/*.srt" if recursive else "*.srt"
    for p in srt_dir.glob(pattern):
        if not p.is_file():
            continue
        for para in iter_srt_texts(p):
            if lowercase:
                para = para.lower()
            # normalize whitespace
            para = re.sub(r"\s+", " ", para).strip()
            if not para:
                continue
            for sent in sentence_split_regex(para):
                sent = sent.strip()
                if sent:
                    yield sent


def write_sentences(sent_iter: Iterator[str], out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for s in sent_iter:
            fh.write(s + "\n")


def main():
    p = argparse.ArgumentParser(description="Convert SRT files to plain sentences and build silver CoNLL-U")
    p.add_argument("--srt-dir", required=True, help="Directory containing .srt files")
    p.add_argument("--out-sentences", required=True, help="Output file path for sentences (one per line)")
    p.add_argument("--out-conllu", required=True, help="Output CoNLL-U silver file")
    p.add_argument("--recursive", action="store_true", help="Recursively search for .srt files")
    p.add_argument("--lowercase", action="store_true", help="Lowercase extracted sentences")
    p.add_argument("--spacy-model", default="ro_core_news_sm", help="spaCy model to use for silver tagging")
    p.add_argument("--batch-size", type=int, default=1000, help="spaCy pipe batch size")
    args = p.parse_args()

    srt_dir = Path(args.srt_dir)
    out_sents = Path(args.out_sentences)
    out_conllu = Path(args.out_conllu)

    # Ensure repository root is on sys.path so `nlptagger` can be imported
    _REPO_ROOT = Path(__file__).resolve().parents[1]
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

    sent_iter = iter_sentences_from_srt_dir(srt_dir, recursive=args.recursive, lowercase=args.lowercase)

    # Materialize sentences to disk first
    write_sentences(sent_iter, out_sents)

    # Now build silver using nlptagger.silver
    try:
        import spacy
    except ImportError as exc:
        raise RuntimeError("spaCy is required to build silver data. Install it: pip install spacy") from exc

    try:
        nlp = spacy.load(args.spacy_model, disable=["lemmatizer", "ner"])
    except OSError:
        raise RuntimeError(f"spaCy model '{args.spacy_model}' not found. Download it: python -m spacy download {args.spacy_model}")

    # Stream from the sentences file into the existing silver builder
    from nlptagger.silver import stream_build_silver

    def _lines():
        with out_sents.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield line

    stream_build_silver(nlp, _lines(), out_conllu, start_index=1, batch_size=args.batch_size)


if __name__ == "__main__":
    main()

