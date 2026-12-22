# Sums the page views of each article in August 2021.
# Based on the staff code in Assignment 1, part 3.
#
# Input:  text file, each line is: <article id> <number of views>
# Output: pageviews.pkl - Counter: article id -> total page views
#
# Run: python build_pageviews.py <text file> <data folder>

import os
import pickle
import sys
from collections import Counter


def count_views(path):
    # An article has several lines (desktop, mobile, app), so we add them up
    wid2pv = Counter()
    with open(path, "rt") as f:
        for line in f:
            parts = line.split(" ")
            wid2pv.update({int(parts[0]): int(parts[1])})
    return wid2pv


def main():
    text_path, data_dir = sys.argv[1], sys.argv[2]
    wid2pv = count_views(text_path)

    with open(os.path.join(data_dir, "pageviews.pkl"), "wb") as f:
        pickle.dump(wid2pv, f)

    print("viewed pages:", len(wid2pv))
    print("top 5:", wid2pv.most_common(5))
    print("DONE")


if __name__ == "__main__":
    main()
