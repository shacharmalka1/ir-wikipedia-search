# Compares the full anchor index with the experimental index (105 training words),
# and runs rank_anchor on one training query.
#
# Run: python check_anchor.py <data folder> <queries_train.json>

import json
import os
import pickle
import sys
import time

from index_reader import AnchorIndex
from retrieval import rank_anchor, tokenize

data_dir, queries_path = sys.argv[1], sys.argv[2]
anchor_index = AnchorIndex(data_dir)
with open(os.path.join(data_dir, "titles.pkl"), "rb") as f:
    titles = pickle.load(f)
with open(queries_path) as f:
    queries = json.load(f)

words = {word for query in queries for word in tokenize(query)}
postings = sum(len(anchor_index.get(word, [])) for word in words)
print("training words:", len(words), " postings:", postings, " (experimental index: 2243485)")

start = time.time()
results = rank_anchor("Mount Everest climbing expeditions", anchor_index, titles)
seconds = time.time() - start
for doc_id, title in results[:10]:
    print(doc_id, title)
print("results:", len(results), " time:", round(seconds, 2), "seconds")
