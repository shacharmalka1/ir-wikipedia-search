# Starts the search engine on the server, without debug mode.
# With debug mode Flask loads all the data twice and opens a debug console to the web.

import gzip

from flask import request

import search_frontend


def compress(response):
    # search_title and search_anchor return all the results, which can be many MB.
    # Sending them compressed takes much less time. Browsers and the requests library
    # ask for gzip and open it by themselves, so the results do not change.
    accepts_gzip = "gzip" in request.headers.get("Accept-Encoding", "")
    if accepts_gzip and response.status_code == 200:
        response.set_data(gzip.compress(response.get_data(), compresslevel=1))
        response.headers["Content-Encoding"] = "gzip"
    return response


search_frontend.app.after_request(compress)
search_frontend.run(host="0.0.0.0", port=8080, debug=False)
