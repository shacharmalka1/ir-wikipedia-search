# Computes the length (norm) of the tf-idf vector of every article.
# search_body divides by it when it calculates cosine similarity.
#
# Same calculation as calculate_doc_norms in build_indices.ipynb:
# weight = (1 + log10(tf)) * idf, norm = square root of the sum of weight^2
#
# Input:  body.bin and body_lexicon.pkl, made by convert_body.py
# Output: doc_norm.npy - an array where doc_norm[article id] is the norm of the article
#
# Run: python compute_norms.py <data folder>

import os
import pickle
import sys

import numpy as np

NUM_DOCS = 6348910        # number of articles in the corpus
MAX_DOC_ID = 100_000_000  # larger than any article id

# One posting: 4 bytes for the article id and 2 for tf (">" means big-endian)
POSTING = np.dtype([("doc_id", ">u4"), ("tf", ">u2")])


def compute_norms(body_path, lexicon, num_docs):
    sum_of_squares = np.zeros(MAX_DOC_ID)

    with open(body_path, "rb") as f:
        for i, (word, (df, position)) in enumerate(lexicon.items()):
            # Read the posting list of the word
            f.seek(position)
            postings = np.fromfile(f, dtype=POSTING, count=df)
            doc_ids = postings["doc_id"].astype(np.int64)
            tf = postings["tf"].astype(np.float64)

            # Each article must appear once in the list, in increasing order
            if np.any(doc_ids[1:] <= doc_ids[:-1]):
                raise ValueError("bad posting list: " + word)

            # Add the squared weight of this word to all the articles that contain it
            idf = np.log10(num_docs / df)
            weights = (1 + np.log10(tf)) * idf
            sum_of_squares[doc_ids] += weights ** 2

            if i % 50000 == 0:
                print("words done:", i)

    norms = np.sqrt(sum_of_squares)

    # Cut the empty part after the last article
    last_doc_id = np.flatnonzero(norms)[-1]
    return norms[:last_doc_id + 1].astype(np.float32)


def main():
    data_dir = sys.argv[1]
    with open(os.path.join(data_dir, "body_lexicon.pkl"), "rb") as f:
        lexicon = pickle.load(f)

    norms = compute_norms(os.path.join(data_dir, "body.bin"), lexicon, NUM_DOCS)
    np.save(os.path.join(data_dir, "doc_norm.npy"), norms)

    print("articles with a norm:", np.count_nonzero(norms), "of", NUM_DOCS)
    print("largest article id:  ", len(norms) - 1)
    print("norm of article 12:  ", norms[12])


if __name__ == "__main__":
    main()
