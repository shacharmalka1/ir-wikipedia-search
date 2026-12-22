# Measures how long each search route takes on the 30 training queries.
# Run it from outside the server, to measure what the staff will see.
#
# Run: python measure_time.py <server address> <queries_train.json> <version name>
# The results are added to time_results.csv, for the running time graph in the report.

import csv
import gzip
import json
import sys
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROUTES = ["search", "search_title", "search_anchor", "search_body"]


def measure(server, route, query):
    url = f"{server}/{route}?{urlencode({'query': query})}"
    # Ask for a compressed answer, like browsers and the requests library do
    request = Request(url, headers={"Accept-Encoding": "gzip"})
    start = time.time()
    with urlopen(request, timeout=60) as response:
        data = response.read()
        if response.headers.get("Content-Encoding") == "gzip":
            data = gzip.decompress(data)
    results = json.loads(data)
    return time.time() - start, len(results)


def main():
    server, queries_path, version = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(queries_path) as f:
        queries = list(json.load(f))

    rows = []
    for route in ROUTES:
        times = []
        for query in queries:
            seconds, num_results = measure(server, route, query)
            times.append(seconds)
            rows.append([version, route, query, round(seconds, 3), num_results])

        average = sum(times) / len(times)
        slowest = queries[times.index(max(times))]
        print(f"{route:14} average: {average:.2f}s  slowest: {max(times):.2f}s  ({slowest})")

    with open("time_results.csv", "a", newline="") as f:
        csv.writer(f).writerows(rows)


if __name__ == "__main__":
    main()
