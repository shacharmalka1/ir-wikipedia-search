# Loads the full data once, when the server starts.
# The keys are the same as in sample_data, so our functions work in the same way.

import os
import pickle

import numpy as np

from index_reader import AnchorIndex, BodyIndex, TfidfIndex

DATA_DIR = os.path.expanduser("~/data")


def load_pickle(file_name):
    path = os.path.join(DATA_DIR, file_name)
    if not os.path.exists(path):
        print("WARNING: missing file, its results will be empty:", file_name)
        return {}
    with open(path, "rb") as f:
        return pickle.load(f)


def load_data():
    tfidf_index = TfidfIndex(DATA_DIR)
    return {
        "titles": load_pickle("titles.pkl"),
        "title_index": load_pickle("title_index.pkl"),
        "anchor_index": AnchorIndex(DATA_DIR),
        "body_index": BodyIndex(DATA_DIR),
        "tfidf_index": tfidf_index,
        "idf": tfidf_index.idf,
        "doc_norms": np.load(os.path.join(DATA_DIR, "doc_norm.npy")),
        "pagerank_scores": load_pickle("pagerank.pkl"),
        "pageview_scores": load_pickle("pageviews.pkl"),
    }
