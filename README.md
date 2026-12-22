# Wikipedia Search Engine

Final project in Information Retrieval, Ben-Gurion University, 2026-2027.
By Ofek Bieber and Shachar Malka.

A search engine for the full English Wikipedia (6,348,910 articles), served with Flask.

## Structure

| File | Role |
|---|---|
| `search_frontend.py` | The six API routes of the engine |
| `retrieval.py` | Our ranking functions: title, anchor, body (tf-idf cosine), BM25, PageRank and page views |
| `index_reader.py` | Reads posting lists of the full indexes from the disk |
| `load_data.py` | Loads all the data once, when the server starts |
| `run_server.py` | Starts the server without debug mode |
| `sample_index.pkl` | Small index of 4 documents, for testing |
| `queries_train.json` | Training queries with their relevant articles |
| `indexing/` | Code that builds the indexes and the other data |
| `experiments/` | Evaluation: metrics, query splits and experiment runs |
| `checks/` | Checks that the full indexes are correct |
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
| `pageviews.pkl` | Page views in August 2021 | `indexing/get_pageviews.sh` |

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
