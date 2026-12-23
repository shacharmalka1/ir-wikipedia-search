import argparse
import csv
import math
import json
import pickle
from itertools import product
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

from retrieval import rank_bm25, rank_search, tokenize
from experiments.metrics import precision_at_k, f1_at_k, results_quality
from experiments.load_experimental_index import (
    load_experimental_index, read_batches
)
from experiments.run_eval import evaluate, summarize, save_results

# Values for the joint experiment: every combination is tested.
JOINT_GRID = {
    "bm25": [(1.6, 0.25), (1.6, 0.1), (2.5, 0.1)],  # (k1, b)
    "anchor_mode": ["binary", "log"],
    "title_weight": [0.25, 0.5, 0.75],
    "anchor_weight": [0.15, 0.3, 0.5, 0.8],
    "pagerank_weight": [0.0, 0.15, 0.3, 0.5],
    "pageview_weight": [0.0, 0.15, 0.3, 0.5]
}

# Closer values around the best models of the joint experiment.
FINE_GRID = {
    "bm25": [(1.2, 0.1), (1.2, 0.15), (1.6, 0.1), (1.6, 0.15), (1.6, 0.2)],
    "anchor_mode": ["binary", "log"],
    "title_weight": [0.05, 0.1, 0.15, 0.25],
    "anchor_weight": [0.05, 0.1, 0.15, 0.3],
    "pagerank_weight": [0.0, 0.05],
    "pageview_weight": [0.2, 0.3, 0.4, 0.6]
}

# The model that is currently used in search.
CURRENT_MODEL = ((1.6, 0.25), "binary", 0.5, 0.3, 0.15, 0.15)

# The best model of the joint experiment.
BEST_JOINT_MODEL = ((1.6, 0.1), "log", 0.25, 0.15, 0.0, 0.3)


def query_components(query, bm25_params, data, indexes, anchor_log,
                     pagerank, pageviews):
    # Calculate every part of the rank_search formula once for a query.
    # Each part is an array with one value for each candidate article.
    tokens = set(tokenize(query))

    bm25 = {
        (k1, b): rank_bm25(
            query, data["body_index"], data["doc_lengths"],
            data["avgdl"], data["titles"],
            k1=k1, b=b, return_scores=True
        )
        for k1, b in bm25_params
    }

    title_counts = Counter()
    anchor_counts = Counter()
    anchor_logs = Counter()

    for word in tokens:
        title_counts.update(indexes["title"].get(word, []))
        anchor_counts.update(indexes["anchor"].get(word, []))
        # Sum of log2(1 + tf) over the query words.
        anchor_logs.update(anchor_log.get(word, {}))

    candidates = sorted(
        set(bm25[bm25_params[0]])
        | set(title_counts) | set(anchor_counts)
    )

    def to_array(source, function=float):
        return np.array([
            function(source.get(doc_id, 0)) for doc_id in candidates
        ])

    def highest(values):
        # Avoid division by zero.
        return values.max() or 1

    body = {}
    for params, scores in bm25.items():
        values = to_array(scores)
        body[params] = values / highest(values)

    log_values = to_array(anchor_logs)

    pagerank_log = to_array(pagerank, math.log1p)
    pageview_log = to_array(pageviews, math.log1p)

    # Each part is a pair: (values, number to divide by).
    return {
        "ids": np.array(candidates),
        "body": body,
        "title": (to_array(title_counts), len(tokens)),
        "anchor": {
            "binary": (to_array(anchor_counts), len(tokens)),
            # Divided by the maximum, so the values are between 0 and 1.
            "log": (log_values, highest(log_values))
        },
        "pagerank": (pagerank_log, highest(pagerank_log)),
        "pageview": (pageview_log, highest(pageview_log))
    }


def top_documents(parts, model, limit=30):
    # The same formula as rank_search, using the prepared arrays.
    bm25_params, anchor_mode, w_title, w_anchor, w_pagerank, w_pageview = model
    scores = parts["body"][bm25_params].copy()

    for (values, divisor), weight in [
        (parts["title"], w_title),
        (parts["anchor"][anchor_mode], w_anchor),
        (parts["pagerank"], w_pagerank),
        (parts["pageview"], w_pageview)
    ]:
        if weight > 0:
            scores += weight * values / divisor

    ids = parts["ids"]

    # Keep only articles that can enter the results, then sort them.
    if len(scores) > limit:
        lowest = np.partition(scores, -limit)[-limit]
        ids, scores = ids[scores >= lowest], scores[scores >= lowest]

    # Articles with equal scores are ordered by id.
    order = np.argsort(-scores, kind="stable")[:limit]
    return [str(doc_id) for doc_id in ids[order]]


def joint_experiment(data, indexes, anchor_log, pagerank, pageviews,
                     queries, folds, grid, output_name):
    models = list(product(*grid.values()))

    # Always include these models, to compare the new ones to them.
    for model in [CURRENT_MODEL, BEST_JOINT_MODEL]:
        if model not in models:
            models.append(model)

    bm25_params = sorted({model[0] for model in models})
    development = [query for fold in folds for query in fold]

    print("\nModels to test:", len(models), flush=True)

    metrics = ["precision_5", "precision_10", "f1_30", "quality"]
    # results[model number, query number, metric number]
    results = np.zeros((len(models), len(development), len(metrics)))

    for q, query in enumerate(development):
        parts = query_components(
            query, bm25_params, data, indexes, anchor_log,
            pagerank, pageviews
        )
        true_ids = queries[query]

        # Check that the arrays give the same results as rank_search.
        expected = rank_search(
            query, data["body_index"], data["doc_lengths"], data["avgdl"],
            data["titles"], indexes["title"], indexes["anchor"],
            pagerank, pageviews
        )
        assert top_documents(parts, CURRENT_MODEL) == [
            doc_id for doc_id, title in expected[:30]
        ], "Different results from rank_search: " + query

        for m, model in enumerate(models):
            predicted = top_documents(parts, model)
            results[m, q] = [
                precision_at_k(true_ids, predicted, 5),
                precision_at_k(true_ids, predicted, 10),
                f1_at_k(true_ids, predicted, 30),
                results_quality(true_ids, predicted)
            ]

        print(f"Query {q + 1}/{len(development)} done: {query}", flush=True)

    means = results.mean(axis=1)
    quality = results[:, :, metrics.index("quality")]
    current = models.index(CURRENT_MODEL)

    # The fold number of each development query.
    fold_of = np.array([
        i for i, fold in enumerate(folds) for query in fold
    ])
    fold_quality = np.array([
        quality[:, fold_of == i].mean(axis=1) for i in range(len(folds))
    ])

    # Select a model on three folds and evaluate it on the remaining fold.
    print("\nCross-validation:")
    validation = []

    for i in range(len(folds)):
        best = quality[:, fold_of != i].mean(axis=1).argmax()
        validation.extend(quality[best, fold_of == i])
        print(f"Fold {i + 1}: best={models[best]}  "
              f"validation={fold_quality[i, best]:.4f}  "
              f"current model={fold_quality[i, current]:.4f}")

    print(f"Cross-validation quality: {np.mean(validation):.4f}")
    print(f"Current model quality:    {means[current, 3]:.4f}")
    print(f"Best joint model quality: "
          f"{means[models.index(BEST_JOINT_MODEL), 3]:.4f}")

    # Show the best models on all the development queries.
    order = np.argsort(-means[:, 3], kind="stable")

    print("\nBest models: ((k1, b), anchor mode, title, anchor, "
          "pagerank, pageview)")

    for m in order[:10]:
        better = (quality[m] > quality[current]).sum()
        worse = (quality[m] < quality[current]).sum()
        print(f"quality={means[m, 3]:.4f}  P@5={means[m, 0]:.4f}  "
              f"P@10={means[m, 1]:.4f}  F1@30={means[m, 2]:.4f}  "
              f"better/worse={better}/{worse}  {models[m]}")

    print(f"Best binary anchor: "
          f"{max(means[m, 3] for m in order if models[m][1] == 'binary'):.4f}")
    print(f"Best log anchor:    "
          f"{max(means[m, 3] for m in order if models[m][1] == 'log'):.4f}")

    # Save one line for each model.
    output_path = Path(__file__).with_name(output_name)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["k1", "b", *list(grid)[1:], *metrics]
            + [f"quality_fold_{i + 1}" for i in range(len(folds))]
        )
        for m in order:
            (k1, b), *others = models[m]
            writer.writerow(
                [k1, b, *others]
                + [round(value, 4) for value in means[m]]
                + [round(value, 4) for value in fold_quality[:, m]]
            )

    print("\nSaved:", output_path.name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchor-experiment", action="store_true")
    parser.add_argument("--joint", action="store_true")
    parser.add_argument("--joint-fine", action="store_true")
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

        if field == "anchor" and (
            args.anchor_experiment or args.joint or args.joint_fine
        ):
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

    if args.joint or args.joint_fine:
        grid, output_name = JOINT_GRID, "results_joint_tuning.csv"

        if args.joint_fine:
            grid, output_name = FINE_GRID, "results_joint_fine.csv"

        joint_experiment(
            data, indexes, anchor_log, pagerank, pageviews,
            queries, splits["folds"], grid, output_name
        )
        return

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
