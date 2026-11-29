"""Private building blocks of ``robosearch.index.local_backend`` (ADR-0002).

Thin typed wrappers around the untyped or loosely typed third-party stores (DuckDB, tantivy,
sudachipy, pyarrow) plus the pure NumPy pieces (growable arrays, filter masks, vector scan, event
matrix and its phrase DP). Nothing here is public API; import ``robosearch.index.local_backend``.
"""
