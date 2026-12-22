# Checks that the new staff module and our engine read the same posting lists.
#
# The new inverted_index_gcp.py reads the original Assignment 3 files, and BodyIndex
# reads body.bin, the file that the engine uses. Every list must be identical.
#
# Run: python check_index.py <original index folder> <data folder>

import random
import sys

from index_reader import BodyIndex
from inverted_index_gcp import InvertedIndex

index_dir, data_dir = sys.argv[1], sys.argv[2]
staff_index = InvertedIndex.read_index(index_dir, "index")
our_index = BodyIndex(data_dir)

# 1000 random words, and also the most common word in the index
words = random.sample(sorted(our_index.lexicon), 1000)
words.append(max(our_index.lexicon, key=lambda word: our_index.lexicon[word][0]))

different = 0
postings_checked = 0
for word in words:
    staff_list = staff_index.read_a_posting_list(index_dir, word)
    our_list = our_index.get(word)
    postings_checked += len(our_list)
    if staff_list != our_list:
        different += 1
        print("DIFFERENT:", word)

print("words checked:   ", len(words))
print("postings checked:", postings_checked)
print("different words: ", different)
