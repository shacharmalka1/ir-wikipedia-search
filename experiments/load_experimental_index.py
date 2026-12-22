import json
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq


def read_batches(folder, columns):
    # Read parquet files in batches to reduce memory usage.
    files = sorted(folder.rglob("*.parquet"))

    if not files:
        raise ValueError(f"No parquet files in {folder}")

    for file in files:
        parquet = pq.ParquetFile(file)

        for batch in parquet.iter_batches(columns=columns):
            yield batch.to_pydict()


def load_experimental_index(root):
    root = Path(root)

    # Load corpus statistics.
    for file in (root / "corpus_stats").glob("*.json"):
        content = file.read_text(encoding="utf-8").strip()

        if content:
            stats = json.loads(content)
            break
    else:
        raise ValueError("Corpus statistics not found")

    avgdl = stats["avgdl"]

    # Load document lengths and titles.
    doc_lengths = {}
    titles = {}

    for batch in read_batches(
        root / "documents",
        ["doc_id", "title", "doc_length"]
    ):
        for doc_id, title, length in zip(
            batch["doc_id"],
            batch["title"],
            batch["doc_length"]
        ):
            doc_lengths[doc_id] = length
            titles[doc_id] = title

    print("Documents loaded:", len(doc_lengths))

    # Build the body posting lists.
    body_index = defaultdict(list)

    for batch in read_batches(
        root / "postings" / "field=body",
        ["term", "doc_id", "tf"]
    ):
        for term, doc_id, tf in zip(
            batch["term"],
            batch["doc_id"],
            batch["tf"]
        ):
            body_index[term].append((doc_id, tf))

    posting_count = sum(
        len(postings) for postings in body_index.values()
    )

    print("Body postings:", posting_count)
    print("Vocabulary size:", len(body_index))
    print("Average document length:", avgdl)

    assert len(doc_lengths) == stats["N"]

    return {
        "body_index": body_index,
        "doc_lengths": doc_lengths,
        "avgdl": avgdl,
        "titles": titles
    }