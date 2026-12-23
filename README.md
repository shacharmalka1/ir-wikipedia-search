# Wikipedia Search Engine

Final project in Information Retrieval, Ben-Gurion University, 2026-2027.
By Ofek Bieber and Shachar Malka.

A search engine for the full English Wikipedia (6,348,910 articles), served with Flask.

## Structure

| File | Role |
|---|---|
| `search_frontend.py` | The six API routes of the engine |
| `retrieval.py` | The tokenizer and our ranking functions: title, anchor, body (tf-idf cosine), BM25, PageRank, page views and the combined model |
| `index_reader.py` | Reads posting lists of the full indexes from the disk |
| `load_data.py` | Loads all the data once, when the server starts |
| `run_server.py` | Starts the server without debug mode |
| `sample_index.pkl` | Small index of 4 documents, for testing |
| `queries_train.json` | Training queries with their relevant articles |
| `indexing/` | Code that builds the indexes and the other data |
| `experiments/` | Evaluation: metrics, query splits and experiment runs |
| `checks/` | Checks that the full indexes are correct, and that `rank_search` and `rank_search_fast` return the same results |
| `deploy/` | Starts the engine automatically on the server, and measures the running time of each route |
| `measure_body.py` | Measures the quality of `search_body` through the server |
| `staff/` | Original files from the course staff, without changes |

## API

| Route | Method | Returns |
|---|---|---|
| `/search?query=` | GET | Up to 100 articles, from the main ranking model |
| `/search_body?query=` | GET | Up to 100 articles, tf-idf cosine similarity on the body |
| `/search_title?query=` | GET | All articles with a query word in the title |
| `/search_anchor?query=` | GET | All articles that are linked with a query word |
| `/get_pagerank` | POST, JSON list of article ids | PageRank values |
| `/get_pageview` | POST, JSON list of article ids | Page views in August 2021 |

## The main ranking model

`/search` gives every article a score that is a weighted sum of five parts:

1. BM25 on the body, divided by the highest BM25 score of the query.
2. The part of the query words that appear in the title.
3. An anchor text score, with two options:
   - binary: the part of the query words that appear in links to the article.
   - logarithmic: the sum of log2(1 + number of links) over the query words, divided by the highest sum of the query.
4. log(1 + PageRank), divided by the highest value among the matching articles.
5. log(1 + page views), divided by the highest value among the matching articles.

There are two implementations of the same formula in `retrieval.py`:

- `rank_search`: simple code that is easy to read.
- `rank_search_fast`: the same calculation on NumPy arrays. This is the one that the server uses.
  It can also use Porter stemming (`stem_words`), in `/search` only.

`checks/compare_models.py` compares the results of the two functions.
No query results are saved, and no external service is used at query time.

## Data

The indexes are too big for GitHub and are stored in a Google Storage bucket.
The server reads them from `~/data`:

| File | Content | Built by |
|---|---|---|
| `body.bin`, `body_lexicon.pkl` | Body index, words in more than 50 articles | Assignment 3, `indexing/convert_body.py` |
| `doc_norm.npy` | Norm of the tf-idf vector of each article | `indexing/compute_norms.py` |
| `titles.pkl`, `title_index.pkl` | Titles and the title index | `indexing/build_titles.py` |
| `anchor.bin`, `anchor_lexicon.pkl` | Anchor text index | `indexing/anchor_index.ipynb`, `indexing/convert_anchor.py` |
| `pagerank.pkl` | PageRank from Assignment 3 | `indexing/build_pagerank.py` |
| `pageviews.pkl` | Page views in August 2021 | `indexing/get_pageviews.sh`, `indexing/build_pageviews.py` |
| `doc_len.npy` | Number of words in the body of each article | `indexing/build_search_arrays.py` |
| `log_pagerank.npy`, `log_pageviews.npy` | log(1 + value) of each article, for `rank_search_fast` | `indexing/build_search_arrays.py` |
| `stem_words.pkl` | The words of each stem, only for the stemming experiments | `indexing/build_stems.py` |

## Running

```bash
pip install Flask==2.0.2 Werkzeug==2.3.8 nltk==3.6.3 numpy
python -m nltk.downloader stopwords
python run_server.py
```

The scripts in `indexing/` and `checks/` use modules from the main folder and from `staff/`,
so run them from the main folder like this:

```bash
PYTHONPATH=.:staff python indexing/convert_body.py <input folder> ~/data
```

## Experiments

`experiments/splits.json` divides the 30 training queries into 24 development queries,
in 4 folds of 6 queries, and 6 holdout queries. Parameters are selected only with the
development queries. The holdout queries are kept for one final test of the selected model.

`experiments/metrics.py` has the staff's metrics. The main one is quality: the harmonic mean
of Precision@5 and F1@30.

These experiments use a small index of the full corpus, with only the words of the training
queries. They read it from `~/ir-experiment-data` and also need `pyarrow`:

| Command | What it tests | Results |
|---|---|---|
| `python -m experiments.measure_local` | BM25, title and anchor alone | `results.csv` |
| `python -m experiments.tune_bm25` (or `--extended`) | k1 and b of BM25 | `results.csv` |
| `python -m experiments.tune_rank_search` | Adding one part of the model at a time | `results.csv` |
| `python -m experiments.tune_rank_search --anchor-experiment` | Binary anchor score or log2(1 + tf) without normalization | `results.csv` |
| `python -m experiments.tune_rank_search --joint` | All the parameters of the model together | `results_joint_tuning.csv` |
| `python -m experiments.tune_rank_search --joint-fine` | Closer values around the best models | `results_joint_fine.csv` |

These experiments use the full indexes, so they run on the server:

| Command | What it tests | Results |
|---|---|---|
| `PYTHONPATH=. python experiments/stemming.py ~/data` | Stemming in different fields | `results_stemming.csv` |
| `PYTHONPATH=. python experiments/compare_params.py ~/data` | Stemming with the model of the joint experiment | `results_full_index.csv` |

`results_full_index.csv` also has an earlier comparison of two pairs of BM25 parameters.
