# Helios Platform Overview

Helios is a distributed document-intelligence platform. It ingests documents,
chunks them, embeds the chunks, and serves retrieval-augmented answers. The
platform is organized into three planes: the ingestion plane, the retrieval
plane, and the serving plane.

The ingestion plane is responsible for parsing uploaded files, splitting them
into passages, and writing embeddings to the vector index. Ingestion runs as an
asynchronous batch job and is idempotent: re-ingesting the same document version
does not create duplicate passages.

The retrieval plane holds the vector index and exposes a nearest-neighbor search
API. It uses inner-product search over normalized embeddings, which is
mathematically equivalent to cosine similarity. Retrieval latency is dominated by
index size and the number of neighbors requested.

The serving plane composes retrieved passages into a grounded prompt and calls the
language model. Every served answer is scored by a grounding evaluator before it is
returned to the caller.
