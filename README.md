# Romanian POS Tagger (Trigram HMM + Viterbi)

This project implements a part-of-speech tagger from scratch in Python:
- trigram HMM transitions with interpolated smoothing
- add-k emission smoothing with unknown-word signatures
- trigram Viterbi decoding in log-space
- baseline comparison (most frequent tag per word)
- optional pseudo-labeled dataset builder (spaCy backend)

## Project layout

- `main.py` - CLI entry point
- `nlptagger/hmm.py` - trigram HMM training + Viterbi decoding
- `nlptagger/data.py` - CoNLL-U loading and train/dev splitting
- `nlptagger/eval.py` - accuracy, per-tag metrics, confusion pairs
- `nlptagger/baselines.py` - simple baseline for comparison
- `nlptagger/silver.py` - optional pseudo-label (silver) dataset builder (spaCy)

Additional scripts (examples and utilities):

- `scripts/rowiki_to_silver.py` — stream a Wikipedia dump (gensim) through spaCy to build a silver CoNLL-U (supports --write-sentences to save extracted sentences)
- `scripts/srt_to_silver.py` — convert a directory of .srt files into sentences and build a silver CoNLL-U
- `scripts/tag_with_hmm.py` — load a saved HMM and tag sentences (supports spaCy tokenization with --use-spacy-tokenizer)


## Quick start

Train and evaluate on pre-split data (train, dev, test):

```powershell
python main.py train-eval --train data/ro_train.conllu --dev data/ro_dev.conllu --test data/ro_test.conllu
```

Save a trained HMM to disk (pickle) via the `train-eval` command:
```powershell
python main.py train-eval --train data/ro_rrt-ud-train.conllu --dev data/ro_rrt-ud-dev.conllu --test data/ro_rrt-ud-test.conllu --silver data/silver_rowiki.conllu --silver-weight 0.5 --retrain-final --save-hmm --save-path models/hmm_rowiki_final.pkl
```

Tag sentences using a saved HMM (optionally run spaCy tokenization first):
```powershell
python scripts/tag_with_hmm.py --model models/hmm_rowiki_final.pkl --input data/wiki_sentences.txt --output data/wiki_pred.conllu

# with spaCy tokenization (accept raw text lines)
python scripts/tag_with_hmm.py --model models/hmm_rowiki_final.pkl --input data/raw_sentences.txt --use-spacy-tokenizer --spacy-model ro_core_news_lg --output data/raw_pred.conllu
```

## Build a silver dataset (optional)

Input format: one raw sentence per line.

Requires spaCy. Install and download the model:

```powershell
pip install spacy
python -m spacy download ro_core_news_sm
```

Then tag raw data:

```powershell
python main.py build-silver --input data/raw_sentences.txt --output data/silver_ro.conllu --model ro_core_news_sm
```

Or use the streaming Wikipedia pipeline (gensim + spaCy):
```powershell
python scripts/rowiki_to_silver.py --dump data/rowiki-20260501-pages-articles-multistream.xml.bz2 --silver-out data/silver_rowiki.conllu --spacy-model ro_core_news_lg --max-articles 10000 --write-sentences data/wiki_sentences.txt
```

Convert SRT subtitles directory to sentences + silver CoNLL-U:
```powershell
python scripts/srt_to_silver.py --srt-dir data/subtitles --recursive --out-sentences data/srt_sentences.txt --out-conllu data/silver_srt.conllu --spacy-model ro_core_news_lg
```

You can use different spaCy models. Available Romanian models:
- `ro_core_news_sm` (small, fastest)
- `ro_core_news_md` (medium)
- `ro_core_news_lg` (large, most accurate)

For English:
- `en_core_web_sm`, `en_core_web_md`, `en_core_web_lg`
- `en_core_web_trf` (transformer-based, most accurate)

## Hyperparameter tuning

Tune on development set:

```powershell
python main.py train-eval --train data/ro_train.conllu --dev data/ro_dev.conllu --test data/ro_test.conllu \
  --l1 0.7 --l2 0.2 --l3 0.1 --emission-k 0.1 --unk-threshold 1
```

- `--l1, --l2, --l3`: interpolation weights for trigram, bigram, unigram transitions (sum to 1)
- `--emission-k`: Laplace smoothing parameter for emission probabilities
- `--unk-threshold`: frequency cutoff for unknown-word signature mapping