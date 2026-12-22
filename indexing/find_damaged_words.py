# Finds the words whose posting list was cut off in the Assignment 3 body index.
#
# The staff writer uploads the last file of each bucket before closing it, so the
# end of that file may be missing. This script compares where each list should end
# with the real size of its bucket. It does not download the posting files.
#
# Input:  folder with index.pkl and sizes.txt (the output of: gsutil ls -l ".../*.bin")
# Output: damaged_words.txt in the same folder, one word per line
#
# Run: python find_damaged_words.py <folder>

import os
import sys

from inverted_index_gcp import BLOCK_SIZE, InvertedIndex

POSTING_SIZE = 6


def read_bucket_sizes(sizes_path):
    # Add up the real sizes of the files in each bucket
    bucket_size = {}
    with open(sizes_path) as f:
        for line in f:
            parts = line.split()
            if not parts or not parts[-1].endswith(".bin"):
                continue
            size = int(parts[0])
            file_name = parts[-1].split("/")[-1]
            bucket = int(file_name.split("_")[0])
            bucket_size[bucket] = bucket_size.get(bucket, 0) + size
    return bucket_size


def find_damaged_words(index, bucket_size):
    # A word is damaged if its list should end after the end of its bucket
    damaged = {}
    for word, locations in index.posting_locs.items():
        file_name, offset = locations[0]
        bucket, number = file_name.replace(".bin", "").split("_")

        # All the files before this one are full, so each holds BLOCK_SIZE bytes
        start = int(number) * BLOCK_SIZE + offset
        end = start + index.df[word] * POSTING_SIZE
        if end > bucket_size[int(bucket)]:
            damaged[word] = int(bucket)
    return damaged


def main():
    folder = sys.argv[1]
    index = InvertedIndex.read_index(folder, "index")
    bucket_size = read_bucket_sizes(os.path.join(folder, "sizes.txt"))
    damaged = find_damaged_words(index, bucket_size)

    with open(os.path.join(folder, "damaged_words.txt"), "w", encoding="utf-8") as f:
        for word in sorted(damaged):
            f.write(word + "\n")

    expected_bytes = sum(index.df.values()) * POSTING_SIZE
    print("buckets found:     ", len(bucket_size))
    print("missing bytes:     ", expected_bytes - sum(bucket_size.values()))
    print("damaged buckets:   ", len(set(damaged.values())))
    print("damaged words:     ", len(damaged), "of", len(index.df))
    print("examples (df):     ", [(w, index.df[w]) for w in sorted(damaged)[:10]])


if __name__ == "__main__":
    main()
