# Prepares the arrays that rank_search_fast uses: value = array[article id]
#
# Input:  the documents folder of the experimental index (length of every article),
#         and pagerank.pkl and pageviews.pkl from the data folder
# Output: doc_len.npy, log_pagerank.npy and log_pageviews.npy in the data folder
#
# Run: python build_search_arrays.py <documents folder> <data folder>

import os
import pickle
import sys

import numpy as np
import pyarrow.parquet as pq


def log_array(path, size):
    # log(1 + value) for every article, and 0 for articles without a value
    with open(path, "rb") as f:
        values = pickle.load(f)
    array = np.zeros(size, dtype=np.float32)
    for doc_id, value in values.items():
        if doc_id < size:
            array[doc_id] = np.log1p(value)
    return array


def main():
    documents_dir, data_dir = sys.argv[1], sys.argv[2]

    table = pq.read_table(documents_dir, columns=["doc_id", "doc_length"])
    doc_ids = table["doc_id"].to_numpy()
    lengths = table["doc_length"].to_numpy()
    size = int(doc_ids.max()) + 1

    doc_len = np.zeros(size, dtype=np.float64)
    doc_len[doc_ids] = lengths
    np.save(os.path.join(data_dir, "doc_len.npy"), doc_len)

    for name in ["pagerank", "pageviews"]:
        array = log_array(os.path.join(data_dir, name + ".pkl"), size)
        np.save(os.path.join(data_dir, "log_" + name + ".npy"), array)

    print("articles:      ", len(doc_ids))
    print("average length:", round(lengths.mean(), 2))
    print("DONE")


if __name__ == "__main__":
    main()
