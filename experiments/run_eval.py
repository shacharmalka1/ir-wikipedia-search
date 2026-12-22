import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from experiments.metrics import (
    precision_at_k,
    f1_at_k,
    results_quality
)


def evaluate(search_fn, queries, query_names):
    results = []

    for query in query_names:
        true_ids = queries[query]

        start = perf_counter()
        retrieved = search_fn(query)
        duration = perf_counter() - start

        predicted_ids = [
            doc_id for doc_id, title in retrieved
        ]

        if not all(isinstance(doc_id, str)
                   for doc_id in predicted_ids):
            raise ValueError("Document IDs must be strings")

        results.append({
            "query": query,
            "precision_5": precision_at_k(
                true_ids, predicted_ids, 5
            ),
            "precision_10": precision_at_k(
                true_ids, predicted_ids, 10
            ),
            "f1_30": f1_at_k(
                true_ids, predicted_ids, 30
            ),
            "quality": results_quality(
                true_ids, predicted_ids
            ),
            "duration": duration
        })

    return results

def summarize(results):
    if not results:
        raise ValueError("No evaluation results")

    metrics = [
        "precision_5",
        "precision_10",
        "f1_30",
        "quality",
        "duration"
    ]

    summary = {}

    for metric in metrics:
        summary[metric] = sum(
            row[metric] for row in results
        ) / len(results)

    summary["max_duration"] = max(
        row["duration"] for row in results
    )

    return summary

def save_results(results, version, params,
                 split="development", output_path=None):

    if output_path is None:
        output_path = Path(__file__).with_name("results.csv")

    output_path = Path(output_path)

    fields = [
        "timestamp",
        "version",
        "params",
        "split",
        "query",
        "precision_5",
        "precision_10",
        "f1_30",
        "quality",
        "duration"
    ]

    timestamp = datetime.now(timezone.utc).isoformat()

    write_header = (
        not output_path.exists()
        or output_path.stat().st_size == 0
    )

    with output_path.open(
        "a", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(f, fieldnames=fields)

        if write_header:
            writer.writeheader()

        for row in results:
            writer.writerow({
                "timestamp": timestamp,
                "version": version,
                "params": json.dumps(params, sort_keys=True),
                "split": split,
                **row
            })