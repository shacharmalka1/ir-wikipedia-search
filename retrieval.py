"""Prototype retrieval helpers extracted from build_indices.ipynb.
Uses the Assignment 3 GCP tokenizer and the student's existing ranking code.
The caller supplies the indexes and statistics; no network access or result caching.
"""

from collections import Counter
import math

import re
from nltk.corpus import stopwords
import pickle
from pathlib import Path

import numpy as np
from nltk.stem.porter import PorterStemmer

index_path = Path(__file__).with_name("sample_index.pkl")

with open(index_path, "rb") as f:
    sample_data = pickle.load(f)

english_stopwords = frozenset(stopwords.words('english'))

corpus_stopwords = [
    "category", "references", "also", "external", "links",
    "may", "first", "see", "history", "people", "one", "two",
    "part", "thumb", "including", "second", "following",
    "many", "however", "would", "became"
]

all_stopwords = english_stopwords.union(corpus_stopwords)

RE_WORD = re.compile(r"""[\#\@\w](['\-]?\w){2,24}""", re.UNICODE)

def tokenize(text):
    tokens = []

    for token in RE_WORD.finditer(text.lower()):
        word = token.group()

        if word not in all_stopwords:
            tokens.append(word)

    return tokens

def rank_title(query, index, titles):#חיפוש בינארי לפי כותרות 
    query_tokens = set(tokenize(query))
    scores = {}

    for word in query_tokens:
        posting_list = index.get(word, [])

        for doc_id in posting_list:
            scores[doc_id] = scores.get(doc_id, 0) + 1

    ranked_docs = sorted(
        scores.items(),
        key=lambda item: (-item[1], item[0])
    )

    results = []

    for doc_id, score in ranked_docs:
        results.append((str(doc_id), titles[doc_id]))

    return results

def rank_anchor(query, anchor_index, titles):
    return rank_title(query, anchor_index, titles)

def build_query_vector(query, idf):#חיפוש באמצעות TF, IDF
    tokens = tokenize(query)
    word_counts = Counter(tokens)

    query_vector = {}

    for word, tf in word_counts.items():

        if word in idf:
            weight = (1 + math.log10(tf)) * idf[word]
            query_vector[word] = weight

    return query_vector

def rank_body(query, tfidf_index, idf, doc_norms, titles):

    query_vector = build_query_vector(query, idf)

    query_norm = math.sqrt(
        sum(weight ** 2 for weight in query_vector.values())
    )

    if query_norm == 0:
        return []

    dot_products = {}

    for word, query_weight in query_vector.items():

        for doc_id, doc_weight in tfidf_index.get(word, []):

            dot_products[doc_id] = (
                dot_products.get(doc_id, 0)
                + query_weight * doc_weight
            )

    scores = {}

    for doc_id, dot_product in dot_products.items():

        if doc_norms[doc_id] > 0 and dot_product > 0:

            scores[doc_id] = dot_product / (
                query_norm * doc_norms[doc_id]
            )

    ranked_docs = sorted(
        scores.items(),
        key=lambda item: (-item[1], item[0])
    )

    results = []

    for doc_id, score in ranked_docs[:100]:

        results.append((str(doc_id), titles[doc_id]))

    return results

def retrieve_pagerank(wiki_ids, pagerank_scores):
    results = []

    for doc_id in wiki_ids:
        score = pagerank_scores.get(int(doc_id), 0.0)
        results.append(score)

    return results

def retrieve_pageview(wiki_ids, pageview_scores):
    results = []

    for doc_id in wiki_ids:
        views = pageview_scores.get(int(doc_id), 0)
        results.append(views)

    return results

def rank_search(
    query, body_index, doc_lengths, avgdl, titles,
    title_index, anchor_index, pagerank_scores, pageview_scores,
    k1=1.6, b=0.25,
    title_weight=0.5, anchor_weight=0.3,
    pagerank_weight=0.15, pageview_weight=0.15,
    anchor_counts=None
):
    # anchor_counts turns on the logarithmic anchor score.
    # It is an index: word -> [(doc_id, number of links), ...]
    from heapq import nlargest

    tokens = set(tokenize(query))

    if not tokens:
        return []

    # Normalize BM25 scores.
    scores = rank_bm25(
        query, body_index, doc_lengths, avgdl, titles,
        k1=k1, b=b, return_scores=True
    )

    max_body = max(scores.values(), default=0) or 1

    scores = {
        doc_id: score / max_body
        for doc_id, score in scores.items()
    }

    # Add title and anchor scores.
    for index, weight in [
        (title_index, title_weight),
        (anchor_index, anchor_weight)
    ]:
        if weight == 0:
            continue

        # The logarithmic anchor score is added separately below.
        if index is anchor_index and anchor_counts is not None:
            continue

        matches = Counter()

        for word in tokens:
            matches.update(index.get(word, []))

        for doc_id, count in matches.items():
            scores[doc_id] = (
                scores.get(doc_id, 0)
                + weight * count / len(tokens)
            )

    # Add the logarithmic anchor score: the sum of log2(1 + links)
    # over the query words, divided by the highest sum.
    if anchor_counts is not None and anchor_weight > 0:
        log_scores = {}

        for word in tokens:
            for doc_id, links in anchor_counts.get(word, []):
                log_scores[doc_id] = (
                    log_scores.get(doc_id, 0) + math.log2(1 + links)
                )

        max_anchor = max(log_scores.values(), default=0) or 1

        for doc_id, score in log_scores.items():
            scores[doc_id] = (
                scores.get(doc_id, 0)
                + anchor_weight * score / max_anchor
            )

    # Add normalized log popularity scores.
    for source, weight in [
        (pagerank_scores, pagerank_weight),
        (pageview_scores, pageview_weight)
    ]:
        if weight == 0 or not scores:
            continue

        log_scores = {
            doc_id: math.log1p(source.get(doc_id, 0))
            for doc_id in scores
        }

        max_log = max(log_scores.values()) or 1

        for doc_id, score in log_scores.items():
            scores[doc_id] += weight * score / max_log

    # Return the best 100 documents.
    top_docs = nlargest(
        100,
        scores,
        key=lambda doc_id: (scores[doc_id], -doc_id)
    )

    return [
        (str(doc_id), titles[doc_id])
        for doc_id in top_docs
    ]

def rank_bm25(query, body_index, doc_lengths, avgdl, titles,
              k1=1.2, b=0.75, k3=1.2, return_scores=False):

    query_counts = Counter(tokenize(query))
    scores = {}
    N = len(doc_lengths)

    if avgdl == 0:
        return {} if return_scores else []

    for word, query_tf in query_counts.items():

        posting_list = body_index.get(word, [])

        if not posting_list:
            continue

        df = len(posting_list)
        idf_value = math.log10((N + 1) / df)

        query_factor = (
            (k3 + 1) * query_tf / (k3 + query_tf)
        )

        for doc_id, tf in posting_list:

            B = 1 - b + b * (doc_lengths[doc_id] / avgdl)

            tf_factor = (
                (k1 + 1) * tf / (B * k1 + tf)
            )

            score = tf_factor * idf_value * query_factor

            scores[doc_id] = scores.get(doc_id, 0) + score

    if return_scores:
        return scores

    ranked_docs = sorted(
        scores.items(),
        key=lambda item: (-item[1], item[0])
    )

    results = []

    for doc_id, score in ranked_docs[:100]:
        results.append((str(doc_id), titles[doc_id]))

    return results


def unique_ids(lists):
    # Join sorted lists of article ids into one sorted list without repetitions.
    # Same result as np.unique, but faster because every list is already sorted.
    ids = np.sort(np.concatenate(lists), kind="stable")
    is_new = np.ones(len(ids), dtype=bool)
    is_new[1:] = ids[1:] != ids[:-1]
    return ids[is_new]

def read_words(index, words):
    # Read the posting lists of several words as if they were one word.
    # The tf of an article is the sum of its tf in all the lists.
    lists = [index.read(word) for word in words if word in index.lexicon]
    if len(lists) < 2:
        return lists[0] if lists else (np.array([], dtype=np.int64), np.array([]))
    doc_ids = unique_ids([ids for ids, tf in lists])
    total_tf = np.zeros(len(doc_ids))
    for ids, tf in lists:
        total_tf[np.searchsorted(doc_ids, ids)] += tf
    return doc_ids, total_tf

def articles_with(index, words):
    # The ids of all the articles that match at least one of the words
    lists = [np.array(index.get(word, []), dtype=np.int64) for word in words]
    return lists[0] if len(lists) == 1 else unique_ids(lists)

def rank_search_fast(
    query, body_index, doc_lengths, avgdl, titles,
    title_index, anchor_index, log_pagerank, log_pageviews,
    k1=1.6, b=0.25, k3=1.2,
    title_weight=0.5, anchor_weight=0.3,
    pagerank_weight=0.15, pageview_weight=0.15,
    stem_words=None, stem_fields=("body", "title", "anchor"),
    anchor_log=False
):
    # The same formula as rank_search, calculated on whole arrays instead of loops.
    # doc_lengths, log_pagerank and log_pageviews are arrays: value = array[article id]
    #
    # stem_words turns on stemming: a query word matches all the words with the same stem,
    # in the fields that appear in stem_fields.
    #
    # anchor_log=True uses the logarithmic anchor score instead of the binary one.
    num_docs = len(titles)
    tokens = tokenize(query)
    if stem_words is None:
        query_counts = Counter(tokens)
        exact_words = {word: [word] for word in query_counts}
        same_stem = exact_words
    else:
        stemmer = PorterStemmer()
        stem_of = {word: stemmer.stem(word) for word in tokens}
        query_counts = Counter(stem_of[word] for word in tokens)
        exact_words = {stem: [w for w in stem_of if stem_of[w] == stem] for stem in query_counts}
        same_stem = {stem: sorted(set(stem_words.get(stem, []) + exact_words[stem]))
                     for stem in query_counts}

    def words_for(field, word):
        return (same_stem if field in stem_fields else exact_words)[word]

    # Each list below holds one array for each query word
    body_ids, body_scores = [], []
    for word, query_tf in query_counts.items():
        doc_ids, tf = read_words(body_index, words_for("body", word))
        if len(doc_ids) == 0:
            continue

        # BM25 score of the word in all the articles that contain it
        idf = math.log10((num_docs + 1) / len(doc_ids))
        length_norm = 1 - b + b * doc_lengths[doc_ids] / avgdl
        doc_part = (k1 + 1) * tf / (k1 * length_norm + tf)
        query_part = (k3 + 1) * query_tf / (k3 + query_tf)

        body_ids.append(doc_ids)
        body_scores.append(idf * doc_part * query_part)

    title_ids = [articles_with(title_index, words_for("title", word)) for word in query_counts]
    if anchor_log:
        # For each query word: the linked articles, and the number of links to each one
        anchor_lists = [read_words(anchor_index, words_for("anchor", word)) for word in query_counts]
        anchor_ids = [doc_ids for doc_ids, links in anchor_lists]
    else:
        anchor_ids = [articles_with(anchor_index, words_for("anchor", word)) for word in query_counts]

    # All the articles that match the query, each one once
    all_ids = body_ids + title_ids + anchor_ids
    if not all_ids or sum(len(ids) for ids in all_ids) == 0:
        return []
    candidates = unique_ids(all_ids)
    scores = np.zeros(len(candidates))

    # Add the BM25 scores and divide by the highest one
    for doc_ids, word_scores in zip(body_ids, body_scores):
        scores[np.searchsorted(candidates, doc_ids)] += word_scores
    if scores.max() > 0:
        scores /= scores.max()

    # Add the part of the query words that appear in the title and in the anchor text
    binary_parts = [(title_ids, title_weight)]
    if not anchor_log:
        binary_parts.append((anchor_ids, anchor_weight))
    for ids_per_word, weight in binary_parts:
        for doc_ids in ids_per_word:
            scores[np.searchsorted(candidates, doc_ids)] += weight / len(query_counts)

    # Or add the logarithmic anchor score: the sum of log2(1 + links), divided by the highest sum
    if anchor_log:
        anchor_scores = np.zeros(len(candidates))
        for doc_ids, links in anchor_lists:
            anchor_scores[np.searchsorted(candidates, doc_ids)] += np.log2(1 + links)
        if anchor_scores.max() > 0:
            scores += anchor_weight * anchor_scores / anchor_scores.max()

    # Add the popularity scores
    for log_values, weight in [(log_pagerank, pagerank_weight), (log_pageviews, pageview_weight)]:
        values = log_values[candidates]
        if values.max() > 0:
            scores += weight * values / values.max()

    # Find the score of article number 100, and sort only the articles that reach it.
    # Articles with equal scores are ordered by id
    if len(scores) > 100:
        lowest_score = np.partition(scores, -100)[-100]
        candidates, scores = candidates[scores >= lowest_score], scores[scores >= lowest_score]
    best = np.argsort(-scores, kind="stable")[:100]
    return [(str(doc_id), titles[doc_id]) for doc_id in candidates[best].tolist()]
