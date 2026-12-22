import argparse
import json
from itertools import product
from pathlib import Path

from retrieval import rank_bm25
from experiments.load_experimental_index import load_experimental_index
from experiments.run_eval import evaluate, summarize, save_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extended", action="store_true")
    extended = parser.parse_args().extended
    root = Path.home() / "ir-experiment-data" / "v1_full"
    data = load_experimental_index(root)

    queries = json.loads(
        Path("queries_train.json").read_text(encoding="utf-8")
    )

    splits = json.loads(
        Path("experiments/splits.json").read_text(encoding="utf-8")
    )

    folds = splits["folds"]
    development = [q for fold in folds for q in fold]

    assert len(development) == 24
    assert not set(development).intersection(splits["holdout"])

    if extended:
        grid = list(product(
            [1.6, 2.0, 2.5],
            [0.0, 0.1, 0.15, 0.25]
        ))
        version = "bm25_extended_tuning"
    else:
        grid = list(product(
            [0.8, 1.2, 1.6],
            [0.25, 0.75, 1.0]
        ))
        version = "bm25_tuning"

    all_results = {}

    # Evaluate each parameter combination.
    for i, (k1, b) in enumerate(grid, 1):
        print(f"\nExperiment {i}/{len(grid)}: k1={k1}, b={b}", flush=True)

        def search(query):
            return rank_bm25(
                query,
                data["body_index"],
                data["doc_lengths"],
                data["avgdl"],
                data["titles"],
                k1=k1,
                b=b,
                k3=1.2
            )

        results = evaluate(search, queries, development)
        all_results[(k1, b)] = results

        print(summarize(results), flush=True)

        save_results(
            results,
            version,
            {"k1": k1, "b": b, "k3": 1.2},
            split="development"
        )

    # Select parameters using the other three folds.
    validation_results = []

    for i, fold in enumerate(folds, 1):
        validation_queries = set(fold)

        def train_quality(params):
            rows = [
                row for row in all_results[params]
                if row["query"] not in validation_queries
            ]
            return summarize(rows)["quality"]

        best = max(grid, key=train_quality)

        validation = [
            row for row in all_results[best]
            if row["query"] in validation_queries
        ]

        validation_results.extend(validation)

        print(
            f"Fold {i}: best={best}, "
            f"validation quality={summarize(validation)['quality']:.4f}"
        )

    print("\nCross-validation summary:")
    print(summarize(validation_results))

    # Choose final parameters using all development queries.
    best = max(
        grid,
        key=lambda p: summarize(all_results[p])["quality"]
    )

    print("\nBest parameters:")
    print("k1:", best[0], "b:", best[1])
    print(summarize(all_results[best]))


if __name__ == "__main__":
    main()
