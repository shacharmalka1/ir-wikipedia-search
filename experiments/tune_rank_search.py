import argparse
import math
import json
import pickle
from pathlib import Path
from collections import defaultdict

from retrieval import rank_search
from experiments.load_experimental_index import (
    load_experimental_index, read_batches
)
from experiments.run_eval import evaluate, summarize, save_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchor-experiment", action="store_true")
    args = parser.parse_args()

    base = Path.home() / "ir-experiment-data"
    root = base / "v1_full"

    data = load_experimental_index(root)

    # Load title and anchor posting lists.
    indexes = {}
    anchor_log = defaultdict(dict)

    for field in ["title", "anchor"]:
        index = defaultdict(list)

        columns = ["term", "doc_id"]

        if args.anchor_experiment and field == "anchor":
            columns.append("tf")

        for batch in read_batches(
            root / "postings" / f"field={field}",
            columns
        ):
            for term, doc_id in zip(
                batch["term"], batch["doc_id"]
            ):
                index[term].append(doc_id)

            # Build logarithmic anchor weights.
            if "tf" in batch:
                for term, doc_id, tf in zip(
                    batch["term"], batch["doc_id"], batch["tf"]
                ):
                    assert tf > 0
                    assert doc_id not in anchor_log[term]
                    anchor_log[term][doc_id] = math.log2(1 + tf)

        indexes[field] = index
        print(f"{field} index loaded", flush=True)

    # Load popularity scores.
    with open(base / "engine_data" / "pagerank.pkl", "rb") as f:
        pagerank = pickle.load(f)

    with open(base / "engine_data" / "pageviews.pkl", "rb") as f:
        pageviews = pickle.load(f)

    queries = json.loads(
        Path("queries_train.json").read_text(encoding="utf-8")
    )

    splits = json.loads(
        Path("experiments/splits.json").read_text(encoding="utf-8")
    )

    development = [
        q for fold in splits["folds"] for q in fold
    ]

    assert len(development) == 24
    assert not set(development).intersection(splits["holdout"])

    weights = {
        "title_weight": 0.0,
        "anchor_weight": 0.0,
        "pagerank_weight": 0.0,
        "pageview_weight": 0.0
    }

    def run(params, anchor_mode=None):
        print("\nTesting:", params, flush=True)

        def search(query):
            return rank_search(
                query,
                data["body_index"],
                data["doc_lengths"],
                data["avgdl"],
                data["titles"],
                indexes["title"],
                anchor_log if anchor_mode == "log2_tf"
                else indexes["anchor"],
                pagerank,
                pageviews,
                **params
            )

        results = evaluate(search, queries, development)
        summary = summarize(results)

        print(summary, flush=True)

        version = "rank_search_tuning"
        metadata = {"k1": 1.6, "b": 0.25, **params}

        if anchor_mode is not None:
            version = "anchor_tf_comparison"
            metadata["anchor_mode"] = anchor_mode

        save_results(
            results, version, metadata,
            split="development"
        )

        return results

    if args.anchor_experiment:
        fixed = {
            "k1": 1.6, "b": 0.25,
            "title_weight": 0.5,
            "anchor_weight": 0.3,
            "pagerank_weight": 0.15,
            "pageview_weight": 0.15
        }

        comparisons = {}

        for mode in ["binary", "log2_tf"]:
            print("\nAnchor mode:", mode, flush=True)
            comparisons[mode] = run(fixed, mode)

        # Select the anchor method on three folds.
        validation_results = []

        for i, fold in enumerate(splits["folds"], 1):
            validation_queries = set(fold)

            def training_quality(mode):
                rows = [
                    row for row in comparisons[mode]
                    if row["query"] not in validation_queries
                ]
                return summarize(rows)["quality"]

            best = max(comparisons, key=training_quality)

            rows = [
                row for row in comparisons[best]
                if row["query"] in validation_queries
            ]

            validation_results.extend(rows)

            print(f"Fold {i}: best={best}, "
                  f"validation quality={summarize(rows)['quality']:.4f}")

        print("\nCross-validation summary:")
        print(summarize(validation_results))

        best = max(
            comparisons,
            key=lambda mode: summarize(comparisons[mode])["quality"]
        )

        print("\nBest anchor mode:", best)
        print(summarize(comparisons[best]))
        return

    # Evaluate BM25 without additional features.
    best_summary = summarize(run(weights))

    # Add one ranking signal at a time.
    for component, values in [
        ("title_weight", [0.5, 1.0]),
        ("anchor_weight", [0.1, 0.3]),
        ("pagerank_weight", [0.05, 0.15]),
        ("pageview_weight", [0.05, 0.15])
    ]:
        selected = weights.copy()

        for value in values:
            candidate = weights.copy()
            candidate[component] = value

            summary = summarize(run(candidate))

            if summary["quality"] > best_summary["quality"]:
                best_summary = summary
                selected = candidate

        weights = selected
        print("Selected weights:", weights, flush=True)

    print("\nFINAL WEIGHTS:", weights)
    print("FINAL RESULTS:", best_summary)


if __name__ == "__main__":
    main()
