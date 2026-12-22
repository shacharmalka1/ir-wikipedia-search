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


def load_array(file_name):
    return np.load(os.path.join(DATA_DIR, file_name))


def read_index_files():
    # Reading the files once makes Linux keep them in the free memory, so the first
    # queries do not wait for the disk. No query results are saved.
    for file_name in ["body.bin", "anchor.bin"]:
        with open(os.path.join(DATA_DIR, file_name), "rb") as f:
            while f.read(1 << 24):
                pass


def load_data():
    tfidf_index = TfidfIndex(DATA_DIR)
    titles = load_pickle("titles.pkl")
    doc_lengths = load_array("doc_len.npy")

    data = {
        "titles": titles,
        "title_index": load_pickle("title_index.pkl"),
        "anchor_index": AnchorIndex(DATA_DIR),
        "body_index": BodyIndex(DATA_DIR),
        "tfidf_index": tfidf_index,
        "idf": tfidf_index.idf,
        "doc_norms": load_array("doc_norm.npy"),
        "doc_lengths": doc_lengths,
        "avgdl": doc_lengths.sum() / len(titles),
        "log_pagerank": load_array("log_pagerank.npy"),
        "log_pageviews": load_array("log_pageviews.npy"),
        "pagerank_scores": load_pickle("pagerank.pkl"),
        "pageview_scores": load_pickle("pageviews.pkl"),
    }
    read_index_files()
    return data
