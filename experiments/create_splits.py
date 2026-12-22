import json
import random
from pathlib import Path

SEED = 42

project_dir = Path(__file__).resolve().parent.parent

queries_path = project_dir / "queries_train.json"
splits_path = project_dir / "experiments" / "splits.json"

with open(queries_path, "r", encoding="utf-8") as f:
    queries = json.load(f)

query_list = sorted(queries.keys())

random.Random(SEED).shuffle(query_list)

holdout = query_list[:6]
development = query_list[6:]

folds = [
    development[i:i + 6]
    for i in range(0, len(development), 6)
]

assert len(holdout) == 6
assert len(development) == 24
assert len(folds) == 4
assert all(len(fold) == 6 for fold in folds)
assert not set(holdout).intersection(development)
assert set(holdout + development) == set(queries)

splits = {
    "seed": SEED,
    "holdout": holdout,
    "folds": folds
}

with open(splits_path, "w", encoding="utf-8") as f:
    json.dump(splits, f, indent=4)

print("Total queries:", len(query_list))
print("Holdout queries:", len(holdout))
print("Development queries:", len(development))
print("Fold sizes:", [len(fold) for fold in folds])
print("Splits saved successfully")