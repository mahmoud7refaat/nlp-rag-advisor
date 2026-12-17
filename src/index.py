"""Public entry points for the vector index (facade over indexer.py).

`build()` writes index/embeddings.npy, index/chunks.json and index/meta.json.
`load()` returns (chunks, matrix, meta). Keeping the heavy lifting in
indexer.py and the public API here makes the package layout explicit:
config -> preprocess -> index -> retrieve -> generate -> ui.
"""

from .indexer import build_index, load_index  # noqa: F401


def build(force: bool = False):
    """Chunk data/, embed every chunk, write the index files."""
    return build_index(force=force)


def load():
    """Load the built index: (chunks, embedding matrix, metadata)."""
    return load_index()
