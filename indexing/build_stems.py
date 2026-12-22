# Groups the words of the body index by their stem, for example:
# "climb" -> ["climb", "climbed", "climbing", "climbs"]
# With this table rank_search_fast can use stemming without building a new index.
#
# Input:  body_lexicon.pkl
# Output: stem_words.pkl - dictionary: stem -> list of words
#
# Run: python build_stems.py <data folder>

import os
import pickle
import sys
from collections import defaultdict

from nltk.stem.porter import PorterStemmer


def main():
    data_dir = sys.argv[1]
    with open(os.path.join(data_dir, "body_lexicon.pkl"), "rb") as f:
        lexicon = pickle.load(f)

    stemmer = PorterStemmer()
    stem_words = defaultdict(list)
    for word in lexicon:
        stem_words[stemmer.stem(word)].append(word)

    with open(os.path.join(data_dir, "stem_words.pkl"), "wb") as f:
        pickle.dump(dict(stem_words), f)

    print("words:", len(lexicon), " stems:", len(stem_words))
    for word in ["climbing", "pyramids", "locomotive"]:
        print(word, "->", stem_words[stemmer.stem(word)])


if __name__ == "__main__":
    main()
