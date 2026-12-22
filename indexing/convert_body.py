# Converts the Assignment 3 body index into one file the engine can read quickly.
#
# Input:  index.pkl, the posting files (0_000.bin, 0_001.bin, 1_000.bin, ...)
#         and damaged_words.txt, made by find_damaged_words.py
# Output: body.bin          - all the postings in one file
#         body_lexicon.pkl  - dictionary: word -> (df, its position in body.bin)
#
# Run: python convert_body.py <input folder> <output folder>

import os
import pickle
import sys

from inverted_index_gcp import InvertedIndex

# Each posting is 6 bytes: 4 for the article id and 2 for the term count (tf)
POSTING_SIZE = 6


def file_order(file_name):
    # "12_003.bin" -> (12, 3), so files are sorted by number and not by letters
    bucket, number = file_name.replace(".bin", "").split("_")
    return int(bucket), int(number)


def join_files(input_dir, output_path):
    # Append the files one after another, and remember where each one starts
    names = [name for name in os.listdir(input_dir) if name.endswith(".bin")]
    names.sort(key=file_order)

    file_start = {}
    position = 0
    with open(output_path, "wb") as output:
        for name in names:
            with open(os.path.join(input_dir, name), "rb") as f:
                data = f.read()
            output.write(data)
            file_start[name] = position
            position += len(data)

    return file_start, position


def read_damaged_words(input_dir):
    with open(os.path.join(input_dir, "damaged_words.txt"), encoding="utf-8") as f:
        return set(f.read().split())


def build_lexicon(index, file_start, damaged_words):
    # For each word: new position = start of its file + its position inside that file
    lexicon = {}
    for word, locations in index.posting_locs.items():
        # The list of a damaged word is incomplete, so the engine must not use it
        if word in damaged_words:
            continue
        # A long list may continue in the next file, but we only need to know where it starts
        file_name, offset = locations[0]
        lexicon[word] = (index.df[word], file_start[file_name] + offset)
    return lexicon


def read_postings(body_path, lexicon, word, limit):
    # Read the first postings of a word without reading the rest of the file
    df, position = lexicon[word]
    postings = []
    with open(body_path, "rb") as f:
        f.seek(position)
        for _ in range(min(df, limit)):
            posting = f.read(POSTING_SIZE)
            doc_id = int.from_bytes(posting[:4], "big")
            tf = int.from_bytes(posting[4:], "big")
            postings.append((doc_id, tf))
    return postings


def main():
    input_dir, output_dir = sys.argv[1], sys.argv[2]
    os.makedirs(output_dir, exist_ok=True)
    body_path = os.path.join(output_dir, "body.bin")

    index = InvertedIndex.read_index(input_dir, "index")
    file_start, total_bytes = join_files(input_dir, body_path)
    damaged_words = read_damaged_words(input_dir)
    lexicon = build_lexicon(index, file_start, damaged_words)

    with open(os.path.join(output_dir, "body_lexicon.pkl"), "wb") as f:
        pickle.dump(lexicon, f)

    # Check: no list may continue after the end of the file
    last_byte = max(position + df * POSTING_SIZE for df, position in lexicon.values())
    print("words in index:    ", len(index.df))
    print("words skipped:     ", len(damaged_words))
    print("words converted:   ", len(lexicon))
    print("file size:         ", total_bytes)
    print("lists fit in file: ", last_byte <= total_bytes)

    # Example: the most common word and its first three postings
    word = max(lexicon, key=lambda w: lexicon[w][0])
    print("most common word:  ", word, "df =", lexicon[word][0])
    print("first postings:    ", read_postings(body_path, lexicon, word, 3))


if __name__ == "__main__":
    main()
