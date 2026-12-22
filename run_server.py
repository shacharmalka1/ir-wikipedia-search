# Starts the search engine on the server, without debug mode.
# With debug mode Flask loads all the data twice and opens a debug console to the web.

import search_frontend

search_frontend.run(host="0.0.0.0", port=8080, debug=False)
