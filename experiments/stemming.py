# Tests whether stemming improves search, on the 24 development queries.
# It uses the full indexes, because the experimental index has only the exact query words.
#
# Run from the main folder: PYTHONPATH=. python experiments/stemming.py <data folder>

import json
import os
import pickle
import sys

import numpy as np

from experiments.run_eval import evaluate, save_results, summarize
from index_reader import AnchorIndex, BodyIndex
from retrieval import rank_search_fast

data_dir = sys.argv[1]


def load(name):
    path = os.path.join(data_dir, name)
    if name.endswith(".npy"):
        return np.load(path)
    with open(path, "rb") as f:
        return pickle.load(f)


titles = load("titles.pkl")
doc_lengths = load("doc_len.npy")
stem_words = load("stem_words.pkl")
data = [BodyIndex(data_dir), doc_lengths, doc_lengths.sum() / len(titles), titles,
        load("title_index.pkl"), AnchorIndex(data_dir),
        load("log_pagerank.npy"), load("log_pageviews.npy")]

with open("queries_train.json", encoding="utf-8") as f:
    queries = json.load(f)
with open("experiments/splits.json", encoding="utf-8") as f:
    splits = json.load(f)
development = [query for fold in splits["folds"] for query in fold]

VERSIONS = {
    "no stemming": {},
    "stem body": {"stem_words": stem_words, "stem_fields": ("body",)},
    "stem body+title": {"stem_words": stem_words, "stem_fields": ("body", "title")},
    "stem all": {"stem_words": stem_words, "stem_fields": ("body", "title", "anchor")},
}

quality = {}
for name, options in VERSIONS.items():
    def search(query):
        return rank_search_fast(query, *data, **options)

    if name == "no stemming":
        evaluate(search, queries, development)  # brings the lists from the disk to the memory

    results = evaluate(search, queries, development)
    save_results(results, name, {"stem_fields": list(options.get("stem_fields", []))},
                 output_path="experiments/results_stemming.csv")
    quality[name] = {row["query"]: row["quality"] for row in results}

    s = summarize(results)
    better = sum(quality[name][q] > quality["no stemming"][q] for q in development)
    worse = sum(quality[name][q] < quality["no stemming"][q] for q in development)
    print(f"{name:16} quality: {s['quality']:.4f}  P@5: {s['precision_5']:.3f}  "
          f"P@10: {s['precision_10']:.3f}  F1@30: {s['f1_30']:.3f}  average: {s['duration']:.2f}s  "
          f"slowest: {s['max_duration']:.2f}s  better/worse: {better}/{worse}", flush=True)

print("\nquality for each query:")
for query in development:
    print("  ".join(f"{quality[name][query]:.3f}" for name in VERSIONS), query)
