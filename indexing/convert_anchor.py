# Joins the anchor index files into one file, in the same way as convert_body.py.
#
# Input:  index.pkl and the .bin files from the anchor_gcp folder in the bucket
# Output: anchor.bin and anchor_lexicon.pkl
#
# Run: python convert_anchor.py <input folder> <data folder>

import os
import pickle
import sys

from convert_body import POSTING_SIZE, join_files
from inverted_index_gcp import InvertedIndex


def main():
    input_dir, data_dir = sys.argv[1], sys.argv[2]

    index = InvertedIndex.read_index(input_dir, "index")
    file_start, total_bytes = join_files(input_dir, os.path.join(data_dir, "anchor.bin"))

    lexicon = {}
    for word, locations in index.posting_locs.items():
        # The file name was saved with its folder, for example anchor_gcp/0_000.bin
        path, offset = locations[0]
        position = file_start[os.path.basename(path)] + offset
        lexicon[word] = (index.df[word], position)

    with open(os.path.join(data_dir, "anchor_lexicon.pkl"), "wb") as f:
        pickle.dump(lexicon, f)

    postings = sum(df for df, position in lexicon.values())
    print("words:      ", len(lexicon))
    print("postings:   ", postings)
    print("sizes match:", postings * POSTING_SIZE == total_bytes)


if __name__ == "__main__":
    main()
