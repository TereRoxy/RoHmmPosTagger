from __future__ import annotations

"""Silver dataset builder using spaCy POS tagger.

This module creates pseudo-labeled (silver) CoNLL-U files from raw text
(one sentence per line) using spaCy for tokenization and POS tagging.

Output: a minimal CoNLL-U with columns ID, FORM, LEMMA (_), UPOS, XPOS (_),
FEATS (_), HEAD (0), DEPREL (dep), DEPS (_), MISC (_). Each sentence is
preceded by a `# sent_id` and `# text` comment for traceability.

Usage:

    build_silver_conllu(input, output, model_name="ro_core_news_sm")
"""

from pathlib import Path


def build_silver_conllu(
    input_path: Path,
    output_path: Path,
    model_name: str = "ro_core_news_sm",
) -> None:
    """Tag raw sentences and write a minimal CoNLL-U file using spaCy.

    Parameters:
    - input_path: text file with one sentence per line
    - output_path: destination CoNLL-U file
    - model_name: spaCy model name (e.g., 'ro_core_news_sm', 'en_core_web_sm')
    """
    try:
        import spacy
    except ImportError as exc:
        raise RuntimeError(
            "Silver data generation requires spaCy. Install it: pip install spacy"
        ) from exc

    try:
        nlp = spacy.load(model_name, disable=["lemmatizer", "ner"])
    except OSError as e:
        raise RuntimeError(
            f"spaCy model '{model_name}' not found. Download it first: "
            f"python -m spacy download {model_name}"
        ) from e

    # Stream lines to avoid loading the whole file into memory.
    def _lines_iter(p: Path):
        with p.open("r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if line:
                    yield line

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Use the streaming builder to process sentences in a memory-friendly way.
    stream_build_silver(nlp, _lines_iter(input_path), output_path)


def stream_build_silver(nlp, sentences_iterable, output_path: Path, start_index: int = 1, batch_size: int = 1000):
    """Stream sentences through a loaded spaCy pipeline and write CoNLL-U.

    Parameters:
    - nlp: a loaded spaCy pipeline (already configured)
    - sentences_iterable: an iterable/generator yielding one sentence string per item
    - output_path: Path to write the CoNLL-U file
    - start_index: starting sentence index (useful when appending)
    - batch_size: spaCy.pipe batch size
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sent_idx = start_index
    with output_path.open("w", encoding="utf-8") as handle:
        # Use spaCy's pipe for efficient processing
        for doc in nlp.pipe(sentences_iterable, batch_size=batch_size):
            # spaCy may yield None or empty docs for empty input; skip
            text = doc.text if doc is not None else ""
            if not text.strip():
                continue

            handle.write(f"# sent_id = silver-{sent_idx}\n")
            handle.write(f"# text = {text}\n")
            for i, token in enumerate(doc, start=1):
                form = token.text
                upos = token.pos_ or "X"
                handle.write(f"{i}\t{form}\t_\t{upos}\t_\t_\t0\tdep\t_\t_\n")
            handle.write("\n")
            sent_idx += 1
