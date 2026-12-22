# Gives our ranking functions the full indexes, which are too big for the memory.
# The posting list of a word is read from the disk only when get(word) is called,
# so our functions can use these objects like regular dictionaries.

import math
import os
import pickle

import numpy as np

NUM_DOCS = 6348910  # number of articles in the corpus

# One posting: 4 bytes for the article id and 2 for tf (">" means big-endian)
POSTING = np.dtype([("doc_id", ">u4"), ("tf", ">u2")])


class BodyIndex:
    # Like body_index in build_indices.ipynb: word -> [(doc_id, tf), ...]
    def __init__(self, data_dir, name="body"):
        self.bin_path = os.path.join(data_dir, name + ".bin")
        with open(os.path.join(data_dir, name + "_lexicon.pkl"), "rb") as f:
            self.lexicon = pickle.load(f)  # word -> (df, position in the .bin file)

    def read(self, word):
        # Return two arrays: the article ids, and the value (tf or links) in each one
        df, position = self.lexicon[word]
        with open(self.bin_path, "rb") as f:
            f.seek(position)
            postings = np.fromfile(f, dtype=POSTING, count=df)
        return postings["doc_id"].astype(np.int64), postings["tf"].astype(float)

    def get(self, word, default=None):
        if word not in self.lexicon:
            return default
        doc_ids, tf = self.read(word)
        return list(zip(doc_ids.tolist(), tf.tolist()))


class TfidfIndex(BodyIndex):
    # Like tfidf_index in build_indices.ipynb: word -> [(doc_id, weight), ...]
    def __init__(self, data_dir, num_docs=NUM_DOCS):
        super().__init__(data_dir)
        self.idf = {}
        for word, (df, position) in self.lexicon.items():
            self.idf[word] = math.log10(num_docs / df)

    def get(self, word, default=None):
        if word not in self.lexicon:
            return default
        doc_ids, tf = self.read(word)
        weights = (1 + np.log10(tf)) * self.idf[word]
        return list(zip(doc_ids.tolist(), weights.tolist()))


class AnchorIndex(BodyIndex):
    # Like anchor_index in build_indices.ipynb: word -> the linked article ids
    def __init__(self, data_dir):
        super().__init__(data_dir, "anchor")

    def get(self, word, default=None):
        if word not in self.lexicon:
            return default
        doc_ids, link_counts = self.read(word)
        return doc_ids.tolist()
