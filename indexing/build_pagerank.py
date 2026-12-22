# Turns the PageRank results of Assignment 3 into a dictionary for get_pagerank.
#
# Input:  the csv.gz file that Assignment 3 saved, with lines like: 3434750,9917.88
# Output: pagerank.pkl - dictionary: article id -> PageRank
#
# Run: python build_pagerank.py <folder with the csv.gz file> <data folder>

import csv
import glob
import gzip
import os
import pickle
import sys


def read_pagerank(folder):
    scores = {}
    for path in glob.glob(os.path.join(folder, "*.csv.gz")):
        with gzip.open(path, "rt") as f:
            for doc_id, score in csv.reader(f):
                scores[int(doc_id)] = float(score)
    return scores


def main():
    pr_dir, data_dir = sys.argv[1], sys.argv[2]
    scores = read_pagerank(pr_dir)

    with open(os.path.join(data_dir, "pagerank.pkl"), "wb") as f:
        pickle.dump(scores, f)
    with open(os.path.join(data_dir, "titles.pkl"), "rb") as f:
        titles = pickle.load(f)

    print("pages with PageRank:   ", len(scores))
    print("articles without score:", sum(doc_id not in scores for doc_id in titles))
    print("top 5:")
    for doc_id in sorted(scores, key=scores.get, reverse=True)[:5]:
        print("  ", doc_id, titles.get(doc_id, "(not in the corpus)"), round(scores[doc_id], 2))


if __name__ == "__main__":
    main()
