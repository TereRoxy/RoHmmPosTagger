from __future__ import annotations

import argparse
import sys
import pickle
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nlptagger.data import load_conllu_sentences
from nlptagger.eval import evaluate_tagger, print_report
from nlptagger.hmm import TrigramHMMTagger
from nlptagger.baselines import MostFrequentTagBaseline
from nlptagger.silver import build_silver_conllu


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Romanian POS tagging with trigram HMM + Viterbi")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_eval = subparsers.add_parser("train-eval", help="Train on CoNLL-U and evaluate")
    train_eval.add_argument("--train", type=Path, required=True, help="Path to train CoNLL-U")
    # Expect already split datasets. Use --dev for development tuning and --test for final metrics.
    train_eval.add_argument("--dev", type=Path, required=True, help="Dev CoNLL-U (used for development)")
    train_eval.add_argument("--test", type=Path, required=True, help="Test CoNLL-U (used for final evaluation)")
    train_eval.add_argument("--seed", type=int, default=314)
    train_eval.add_argument("--unk-threshold", type=int, default=1)
    train_eval.add_argument("--emission-k", type=float, default=0.1)
    train_eval.add_argument("--l1", type=float, default=0.7, help="Trigram interpolation weight")
    train_eval.add_argument("--l2", type=float, default=0.2, help="Bigram interpolation weight")
    train_eval.add_argument("--l3", type=float, default=0.1, help="Unigram interpolation weight")
    train_eval.add_argument(
        "--retrain-final",
        action="store_true",
        help="If set, retrain the models on train+dev before final evaluation on test",
    )
    train_eval.add_argument(
        "--silver",
        type=Path,
        help="Optional silver CoNLL-U file to include during training",
    )
    train_eval.add_argument(
        "--silver-weight",
        type=float,
        default=1.0,
        help="Floating weight assigned to silver data counts (fractional counts)",
    )

    # Optionally save the trained HMM to disk after (optional) retrain-on-train+dev
    train_eval.add_argument(
        "--save-hmm",
        action="store_true",
        help="If set, save the (final) trained HMM to disk (requires --save-path)",
    )
    train_eval.add_argument(
        "--save-path",
        type=Path,
        help="Path to write pickled HMM when --save-hmm is set",
    )

    silver = subparsers.add_parser("build-silver", help="Tag raw text and export pseudo-labeled CoNLL-U (using spaCy)")
    silver.add_argument("--input", type=Path, required=True, help="Text file with one sentence per line")
    silver.add_argument("--output", type=Path, required=True, help="Output CoNLL-U path")
    silver.add_argument(
        "--model",
        default="ro_core_news_sm",
        help="spaCy model name (e.g., 'ro_core_news_sm', 'en_core_web_sm')",
    )


    return parser


def run_train_eval(args: argparse.Namespace) -> None:
    # Load gold splits: train, dev, test. The workflow uses the dev set for
    # development (hyperparameter tuning) and the test set strictly for final
    # metrics/accuracy reporting.
    train_sentences = load_conllu_sentences(args.train)
    dev_sentences = load_conllu_sentences(args.dev)
    test_sentences = load_conllu_sentences(args.test)

    hmm = TrigramHMMTagger(
        unk_threshold=args.unk_threshold,
        emission_k=args.emission_k,
        transition_lambdas=(args.l1, args.l2, args.l3),
    )
    silver_sentences = load_conllu_sentences(args.silver) if getattr(args, "silver", None) else None

    # Fit models on train; include silver if provided (with fractional weighting)
    hmm.fit(train_sentences, silver_sentences=silver_sentences, silver_weight=args.silver_weight)

    baseline = MostFrequentTagBaseline()
    baseline.fit(train_sentences, silver_sentences=silver_sentences, silver_weight=args.silver_weight)

    print("\n=== HMM on dev ===")
    hmm_result = evaluate_tagger(hmm, dev_sentences)
    print_report(hmm_result)

    print("\n=== Baseline on dev ===")
    baseline_result = evaluate_tagger(baseline, dev_sentences)
    print_report(baseline_result)

    if args.test:
        # Optionally retrain on train+dev for final evaluation (common practice)
        if getattr(args, "retrain_final", False):
            print("\nRetraining HMM and baseline on train+dev for final evaluation...")
            combined_gold = list(train_sentences) + list(dev_sentences)
            # If silver was provided initially, include it again during final training
            if silver_sentences:
                hmm.fit(combined_gold, silver_sentences=silver_sentences, silver_weight=args.silver_weight)
                baseline.fit(combined_gold, silver_sentences=silver_sentences, silver_weight=args.silver_weight)
            else:
                hmm.fit(combined_gold)
                baseline.fit(combined_gold)

        # Optionally save the final HMM to disk (after optional retrain-on-train+dev)
        if getattr(args, "save_hmm", False):
            if not getattr(args, "save_path", None):
                raise SystemExit("--save-hmm requires --save-path to be provided")
            out_path = Path(args.save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("wb") as fh:
                pickle.dump(hmm, fh, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"Saved HMM to {out_path}")

        print("\n=== HMM on test ===")
        print_report(evaluate_tagger(hmm, test_sentences))


def run_build_silver(args: argparse.Namespace) -> None:
    build_silver_conllu(args.input, args.output, args.model)
    print(f"Silver dataset written to {args.output}")





def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "train-eval":
        run_train_eval(args)
    elif args.command == "build-silver":
        run_build_silver(args)


if __name__ == "__main__":
    main()
