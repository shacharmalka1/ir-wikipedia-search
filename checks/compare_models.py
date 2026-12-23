# Measures the quality and the time of rank_search on the full indexes,
# with the development queries only. It also checks that rank_search_fast
# returns the same results as rank_search.
#
# Run from the main folder: PYTHONPATH=. python checks/compare_models.py <data folder>

import json
import os
import pickle
import sys

import numpy as np

from experiments.run_eval import evaluate, summarize
from index_reader import AnchorIndex, BodyIndex
from retrieval import rank_search, rank_search_fast

data_dir = sys.argv[1]


def load(name):
    path = os.path.join(data_dir, name)
    if name.endswith(".npy"):
        return np.load(path)
    with open(path, "rb") as f:
        return pickle.load(f)


body_index, anchor_index = BodyIndex(data_dir), AnchorIndex(data_dir)
titles, title_index = load("titles.pkl"), load("title_index.pkl")
pagerank, pageviews = load("pagerank.pkl"), load("pageviews.pkl")
doc_len = load("doc_len.npy")
log_pagerank, log_pageviews = load("log_pagerank.npy"), load("log_pageviews.npy")

# rank_search needs the lengths as a dictionary with one item for each article
article_ids = np.array(list(titles))
lengths_dict = dict(zip(article_ids.tolist(), doc_len[article_ids].tolist()))
avgdl = doc_len[article_ids].mean()

with open("queries_train.json", encoding="utf-8") as f:
    queries = json.load(f)
with open("experiments/splits.json", encoding="utf-8") as f:
    splits = json.load(f)
development = [query for fold in splits["folds"] for query in fold]

results = {}


def measure(name, function, lengths, pagerank_data, pageview_data, **weights):
    def search(query):
        answer = function(query, body_index, lengths, avgdl, titles, title_index,
                          anchor_index, pagerank_data, pageview_data, **weights)
        results[name, query] = answer
        return answer

    summary = summarize(evaluate(search, queries, development))
    print(f"{name:22} quality: {summary['quality']:.4f}  P@10: {summary['precision_10']:.3f}  "
          f"average: {summary['duration']:.2f}s  slowest: {summary['max_duration']:.2f}s", flush=True)


no_popularity = {"pagerank_weight": 0, "pageview_weight": 0}

# The best model of experiments/results_joint_fine.csv, with the logarithmic anchor score.
# BodyIndex reads the anchor file as word -> [(article id, number of links), ...]
new_model = {"k1": 1.2, "b": 0.15, "title_weight": 0.25, "anchor_weight": 0.15,
             "pagerank_weight": 0, "pageview_weight": 0.4}
anchor_counts = BodyIndex(data_dir, "anchor")

# The first run only brings the posting lists from the disk to the memory
measure("(warm-up)", rank_search_fast, doc_len, log_pagerank, log_pageviews)
measure("full", rank_search, lengths_dict, pagerank, pageviews)
measure("full fast", rank_search_fast, doc_len, log_pagerank, log_pageviews)
measure("no popularity", rank_search, lengths_dict, pagerank, pageviews, **no_popularity)
measure("no popularity fast", rank_search_fast, doc_len, log_pagerank, log_pageviews, **no_popularity)
measure("new model", rank_search, lengths_dict, pagerank, pageviews,
        anchor_counts=anchor_counts, **new_model)
measure("new model fast", rank_search_fast, doc_len, log_pagerank, log_pageviews,
        anchor_log=True, **new_model)

for name in ["full", "no popularity", "new model"]:
    same = sum(results[name, query] == results[name + " fast", query] for query in development)
    print(f"{name}: identical results in {same} of {len(development)} queries")
