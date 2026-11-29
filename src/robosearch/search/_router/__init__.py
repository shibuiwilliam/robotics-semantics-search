"""Private implementation of the rule-based query router (see ``search/query_router.py``).

Modules: ``config`` (normalization, router.yaml + glossary loaders), ``lexicon`` (glossary
scanning), ``numeric`` (bounds / ranges / units), ``events`` (event phrases), ``lexical``
(residue terms, sudachipy). L4: imports ``schemas`` and the standard library / yaml / pydantic /
sudachipy only.
"""
