# Compact graph assets

Place a completed snapshot here for local builds, or supply the configured dataset
repository and revision during the Docker build. Required files are nodes.parquet,
graph.json, and tagged/layout.json with the six incoming/outgoing NumPy arrays.
Every file must describe the same graph identity. Generated assets are ignored.
