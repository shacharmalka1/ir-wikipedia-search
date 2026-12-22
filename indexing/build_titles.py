# Builds the title index of the whole corpus, for search_title.
# build_title_index is the function we wrote in build_indices.ipynb.
#
# Input:  the Wikipedia parquet files in the bucket (only the id and title columns)
# Output: titles.pkl      - dictionary: article id -> title
#         title_index.pkl - dictionary: word -> list of article ids
#
# Run: python build_titles.py <bucket name> <data folder>

import os
import pickle
import sys

import pyarrow.parquet as pq
from pyarrow import fs

from retrieval import tokenize


def read_titles(file_system, bucket):
    # Read the id and title of every article, one parquet file at a time
    files = file_system.get_file_info(fs.FileSelector(bucket))
    paths = [f.path for f in files if f.base_name.startswith("multistream")]
    print("parquet files:", len(paths))

    titles = {}
    for path in sorted(paths):
        table = pq.read_table(path, columns=["id", "title"], filesystem=file_system)
        ids = table["id"].to_pylist()
        names = table["title"].to_pylist()
        titles.update(zip(ids, names))
    return titles


def build_title_index(titles):
    index = {}

    for doc_id, title in titles.items():
        # set: count each word once per title
        tokens = set(tokenize(title))

        for word in tokens:
            if word not in index:
                index[word] = []

            index[word].append(doc_id)

    return index


def main():
    bucket, data_dir = sys.argv[1], sys.argv[2]

    titles = read_titles(fs.GcsFileSystem(), bucket)
    title_index = build_title_index(titles)

    with open(os.path.join(data_dir, "titles.pkl"), "wb") as f:
        pickle.dump(titles, f)
    with open(os.path.join(data_dir, "title_index.pkl"), "wb") as f:
        pickle.dump(title_index, f)

    print("articles:     ", len(titles))
    print("title words:  ", len(title_index))
    print("article 12:   ", titles[12])


if __name__ == "__main__":
    main()
