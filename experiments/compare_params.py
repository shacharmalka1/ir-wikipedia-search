# Compares parameters of the combined model on the full indexes,
# with the 24 development queries. The first version is the one we compare to.
#
# Run from the main folder: PYTHONPATH=. python experiments/compare_params.py <data folder>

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

OLD = {"k1": 1.6, "b": 0.25}
NEW = {"k1": 2.5, "b": 0.1}
VERSIONS = [
    ("old", OLD, []),
    ("new", NEW, []),
    ("old + stem body+title", OLD, ["body", "title"]),
    ("new + stem body+title", NEW, ["body", "title"]),
    ("new + stem all", NEW, ["body", "title", "anchor"]),
]

quality = {}
for number, (name, bm25_params, stem_fields) in enumerate(VERSIONS):
    options = dict(bm25_params)
    if stem_fields:
        options.update(stem_words=stem_words, stem_fields=stem_fields)

    def search(query):
        return rank_search_fast(query, *data, **options)

    if number == 0:
        evaluate(search, queries, development)  # brings the lists from the disk to the memory

    results = evaluate(search, queries, development)
    save_results(results, name, {**bm25_params, "stem_fields": stem_fields},
                 output_path="experiments/results_full_index.csv")
    quality[name] = [row["quality"] for row in results]

    s = summarize(results)
    changes = np.array(quality[name]) - np.array(quality["old"])
    folds = " ".join(f"{fold.mean():+.3f}" for fold in changes.reshape(4, 6))
    print(f"{name:22} quality: {s['quality']:.4f}  P@5: {s['precision_5']:.3f}  "
          f"P@10: {s['precision_10']:.3f}  F1@30: {s['f1_30']:.3f}  "
          f"time: {s['duration']:.2f}s, slowest {s['max_duration']:.2f}s\n"
          f"{'':22} better/worse: {(changes > 0).sum()}/{(changes < 0).sum()}  "
          f"change in each fold: {folds}", flush=True)

print("\nquality for each query:")
for i, query in enumerate(development):
    print("  ".join(f"{quality[name][i]:.3f}" for name, _, _ in VERSIONS), query)
