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
    pagerank_weight=0.15, pageview_weight=0.15
):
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

        matches = Counter()

        for word in tokens:
            matches.update(index.get(word, []))

        for doc_id, count in matches.items():
            scores[doc_id] = (
                scores.get(doc_id, 0)
                + weight * count / len(tokens)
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


def rank_search_fast(
    query, body_index, doc_lengths, avgdl, titles,
    title_index, anchor_index, log_pagerank, log_pageviews,
    k1=1.6, b=0.25, k3=1.2,
    title_weight=0.5, anchor_weight=0.3,
    pagerank_weight=0.15, pageview_weight=0.15
):
    # The same formula as rank_search, calculated on whole arrays instead of loops.
    # doc_lengths, log_pagerank and log_pageviews are arrays: value = array[article id]
    query_counts = Counter(tokenize(query))
    num_docs = len(titles)

    # Each list below holds one array for each query word
    body_ids, body_scores = [], []
    for word, query_tf in query_counts.items():
        if word not in body_index.lexicon:
            continue

        # BM25 score of the word in all the articles that contain it
        doc_ids, tf = body_index.read(word)
        idf = math.log10((num_docs + 1) / len(doc_ids))
        length_norm = 1 - b + b * doc_lengths[doc_ids] / avgdl
        doc_part = (k1 + 1) * tf / (k1 * length_norm + tf)
        query_part = (k3 + 1) * query_tf / (k3 + query_tf)

        body_ids.append(doc_ids)
        body_scores.append(idf * doc_part * query_part)

    title_ids = [np.array(title_index.get(word, []), dtype=np.int64) for word in query_counts]
    anchor_ids = [np.array(anchor_index.get(word, []), dtype=np.int64) for word in query_counts]

    # All the articles that match the query, each one once
    all_ids = body_ids + title_ids + anchor_ids
    if not all_ids or sum(len(ids) for ids in all_ids) == 0:
        return []
    candidates = np.unique(np.concatenate(all_ids))
    scores = np.zeros(len(candidates))

    # Add the BM25 scores and divide by the highest one
    for doc_ids, word_scores in zip(body_ids, body_scores):
        scores[np.searchsorted(candidates, doc_ids)] += word_scores
    if scores.max() > 0:
        scores /= scores.max()

    # Add the part of the query words that appear in the title and in the anchor text
    for ids_per_word, weight in [(title_ids, title_weight), (anchor_ids, anchor_weight)]:
        for doc_ids in ids_per_word:
            scores[np.searchsorted(candidates, doc_ids)] += weight / len(query_counts)

    # Add the popularity scores
    for log_values, weight in [(log_pagerank, pagerank_weight), (log_pageviews, pageview_weight)]:
        values = log_values[candidates]
        if values.max() > 0:
            scores += weight * values / values.max()

    # Take the best 100. Articles with equal scores are ordered by id
    best = np.argsort(-scores, kind="stable")[:100]
    return [(str(doc_id), titles[doc_id]) for doc_id in candidates[best].tolist()]
