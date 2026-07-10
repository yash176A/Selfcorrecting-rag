# Retrieval Internals

Documents are split into passages on paragraph boundaries with a soft cap on passage
length. Each passage is embedded and stored with its source document identifier and a
passage index, so every retrieved passage can be cited back to its origin.

Search normalizes the query embedding and runs an inner-product lookup against the
index. The default number of neighbors is four. During refinement the number of
neighbors is widened to eight to increase recall when the first attempt was weak.

Because the index stores normalized vectors, inner-product scores lie between minus
one and one, and higher scores indicate closer matches.
