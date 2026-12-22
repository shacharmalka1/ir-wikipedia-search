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
    base = Path.home() / "ir-experiment-data"
    root = base / "v1_full"

    data = load_experimental_index(root)

    # Load title and anchor posting lists.
    indexes = {}

    for field in ["title", "anchor"]:
        index = defaultdict(list)

        for batch in read_batches(
            root / "postings" / f"field={field}",
            ["term", "doc_id"]
        ):
            for term, doc_id in zip(
                batch["term"], batch["doc_id"]
            ):
                index[term].append(doc_id)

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

    def run(params):
        print("\nTesting:", params, flush=True)

        def search(query):
            return rank_search(
                query,
                data["body_index"],
                data["doc_lengths"],
                data["avgdl"],
                data["titles"],
                indexes["title"],
                indexes["anchor"],
                pagerank,
                pageviews,
                **params
            )

        results = evaluate(search, queries, development)
        summary = summarize(results)

        print(summary, flush=True)

        save_results(
            results,
            "rank_search_tuning",
            {"k1": 1.6, "b": 0.25, **params},
            split="development"
        )

        return summary

    # Evaluate BM25 without additional features.
    best_summary = run(weights)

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

            summary = run(candidate)

            if summary["quality"] > best_summary["quality"]:
                best_summary = summary
                selected = candidate

        weights = selected
        print("Selected weights:", weights, flush=True)

    print("\nFINAL WEIGHTS:", weights)
    print("FINAL RESULTS:", best_summary)


if __name__ == "__main__":
    main()
