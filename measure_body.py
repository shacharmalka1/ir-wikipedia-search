import json
import requests
from experiments.run_eval import evaluate, save_results, summarize

SERVER = "http://35.238.19.80:8080"

def search_body(query):
    response = requests.get(
        SERVER + "/search_body",
        params={"query": query},
        timeout=35
    )
    response.raise_for_status()
    return response.json()

with open("queries_train.json", encoding="utf-8") as f:
    queries = json.load(f)

with open("experiments/splits.json", encoding="utf-8") as f:
    splits = json.load(f)

# Development queries only.
development = [
    query for fold in splits["folds"] for query in fold
]

assert len(development) == 24
assert not set(development).intersection(splits["holdout"])

results = evaluate(search_body, queries, development)

print("Cosine baseline results:")

for metric, value in summarize(results).items():
    print(f"{metric}: {value:.4f}")

save_results(
    results,
    "v0_body_cosine",
    {"source": "server"},
    split="development"
)

for row in results:
    if row["query"] == "Mount Everest climbing expeditions":
        print("Everest Precision@10:", row["precision_10"])

print("Results saved successfully")
