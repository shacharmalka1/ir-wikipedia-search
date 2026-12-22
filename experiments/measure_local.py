import json
from pathlib import Path
from collections import defaultdict

from retrieval import rank_bm25, rank_title, rank_anchor
from experiments.load_experimental_index import (
    load_experimental_index, read_batches
)
from experiments.run_eval import evaluate, summarize, save_results

ROOT = Path.home() / "ir-experiment-data" / "v1_full"


def measure(version, search, queries, development, params):
    results = evaluate(search, queries, development)
    print(version, summarize(results))
    save_results(results, version, params, split="development")


def main():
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

    # BM25 baseline.
    data = load_experimental_index(ROOT)

    def search_bm25(query):
        return rank_bm25(
            query,
            data["body_index"],
            data["doc_lengths"],
            data["avgdl"],
            data["titles"],
            k1=1.2,
            b=0.75,
            k3=1.2
        )

    measure(
        "bm25_baseline",
        search_bm25,
        queries,
        development,
        {
            "k1": 1.2,
            "b": 0.75,
            "k3": 1.2,
            "index": "train_vocab/v1_full",
            "environment": "local"
        }
    )

    titles = data["titles"]
    del data

    # Title and anchor baselines.
    for field, rank_fn in [
        ("title", rank_title),
        ("anchor", rank_anchor)
    ]:
        index = defaultdict(list)

        for batch in read_batches(
            ROOT / "postings" / f"field={field}",
            ["term", "doc_id"]
        ):
            for term, doc_id in zip(
                batch["term"], batch["doc_id"]
            ):
                index[term].append(doc_id)

        def search(query):
            return rank_fn(query, index, titles)

        measure(
            f"{field}_baseline",
            search,
            queries,
            development,
            {
                "index": "train_vocab/v1_full",
                "environment": "local"
            }
        )


if __name__ == "__main__":
    main()
