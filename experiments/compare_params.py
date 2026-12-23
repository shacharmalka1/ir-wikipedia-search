# Tests stemming with the new combined model on the full indexes,
# with the 24 development queries. The first version is the one we compare to.
#
# It needs stem_words.pkl in the data folder. If it is missing, build it first:
# python indexing/build_stems.py <data folder>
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

# The model that is currently used in search.
CURRENT = {"k1": 1.6, "b": 0.25, "title_weight": 0.5, "anchor_weight": 0.3,
           "pagerank_weight": 0.15, "pageview_weight": 0.15, "anchor_log": False}

# The best model of experiments/results_joint_fine.csv.
NEW = {"k1": 1.2, "b": 0.15, "title_weight": 0.25, "anchor_weight": 0.15,
       "pagerank_weight": 0, "pageview_weight": 0.4, "anchor_log": True}

VERSIONS = [
    ("joint", NEW, []),
    ("joint + stem body", NEW, ["body"]),
    ("joint + stem body+title", NEW, ["body", "title"]),
    ("current", CURRENT, []),
]

quality = {}
for number, (name, model_params, stem_fields) in enumerate(VERSIONS):
    options = dict(model_params)
    if stem_fields:
        options.update(stem_words=stem_words, stem_fields=stem_fields)

    def search(query):
        return rank_search_fast(query, *data, **options)

    if number == 0:
        evaluate(search, queries, development)  # brings the lists from the disk to the memory

    results = evaluate(search, queries, development)
    save_results(results, name, {**model_params, "stem_fields": stem_fields},
                 output_path="experiments/results_full_index.csv")
    quality[name] = [row["quality"] for row in results]

    s = summarize(results)
    changes = np.array(quality[name]) - np.array(quality["joint"])
    folds = " ".join(f"{fold.mean():+.3f}" for fold in changes.reshape(4, 6))
    print(f"{name:22} quality: {s['quality']:.4f}  P@5: {s['precision_5']:.3f}  "
          f"P@10: {s['precision_10']:.3f}  F1@30: {s['f1_30']:.3f}  "
          f"time: {s['duration']:.2f}s, slowest {s['max_duration']:.2f}s\n"
          f"{'':22} better/worse: {(changes > 0).sum()}/{(changes < 0).sum()}  "
          f"change in each fold: {folds}", flush=True)

# Select a version of the new model on three folds and evaluate it on the remaining fold.
print("\nCross-validation:")
fold_of = np.repeat(np.arange(4), 6)
new_versions = [name for name in quality if name != "current"]
validation = []
for fold in range(4):
    best = max(new_versions,
               key=lambda name: np.mean(np.array(quality[name])[fold_of != fold]))
    scores = np.array(quality[best])[fold_of == fold]
    validation.extend(scores)
    print(f"Fold {fold + 1}: best={best}  validation={scores.mean():.4f}")
print(f"Cross-validation quality: {np.mean(validation):.4f}")

print("\nquality for each query:")
for i, query in enumerate(development):
    print("  ".join(f"{quality[name][i]:.3f}" for name, _, _ in VERSIONS), query)
