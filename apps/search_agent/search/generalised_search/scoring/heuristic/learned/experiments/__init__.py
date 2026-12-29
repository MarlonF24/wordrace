"""Train candidate models and compare the routes they find under the same game rules."""

from pathlib import Path

# Every stage reads the same input directory, including when a worker starts
# separately. Row n of the vector file must describe word n of this graph.
GRAPH_DIRECTORY = Path("resources/graph")
WORD_VECTORS = Path("resources/vertex_embeddings.npy")
BACKGROUND_DIRECTORY = Path("data")
"""Where the suite saves graph measurements it can reuse across game rules."""
