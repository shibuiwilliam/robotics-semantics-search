# Backend contract suite (`tests/integration`)

Every `IndexBackend` implementation must pass `test_backend_contract.py` (CLAUDE.md 4.5, Phase 2
gate, ADR-0010). The suite encodes the contract (the `robosearch.index.base` docstrings, the L1
schemas and ADR-0010), not any implementation.

## Run

```bash
uv run --no-sync pytest tests/integration -q                 # reference + local (if present)
uv run --no-sync pytest tests/integration -q -k reference    # only the validating backend
uv run --no-sync pytest tests/integration -q -m vespa        # Vespa (Phase 5, needs Docker)
```

`pyproject.toml` deselects `-m vespa` by default. The `local` parameter is reported as skipped
until `robosearch.index.local_backend` exists.

## Plug a backend in

Expose a factory satisfying `robosearch.index.base.IndexBackendFactory`
(`factory(location: StorageURI, manifest: IndexManifest, *, create: bool = False) -> IndexBackend`):

| Backend | Module | Accepted names (first found wins) |
| :--- | :--- | :--- |
| local (P2-10) | `robosearch.index.local_backend` | `LocalIndexBackendFactory` (function, callable instance, or class with a zero-argument constructor and `__call__`), `make_local_backend` |
| vespa (Phase 5) | `robosearch.index.vespa_backend` | `VespaIndexBackendFactory`, `make_vespa_backend` |

`location` is a `file://` URI of a fresh temporary directory. A module that exists but fails to
import, or exposes neither name, fails the suite (it never silently drops out); only a missing
module is a skip. Approximate backends set `exact_ann=False` in `BackendSpec` (`conftest.py`):
ANN checks then use a tolerant recall floor (default `0.95`) and skip prefix/feed-order identity
for ANN legs.

## Files

- `reference_backend.py`: brute-force `IndexBackend` (the suite is validated against it).
- `contract_support.py`: corpus builder (320 seeded documents), request builders, independent
  oracles (filters, phrase/slop, SAX, cosine, tolerant ANN recall, temporal IoU).
- `test_contract_support.py`: self-tests of the oracles/corpus (guards against vacuous tests).
- `conftest.py`: backend discovery and fixtures (`open_backend`, `shared_backend`, ...).

## Contract readings the suite fixes (see `AMBIGUITY A<n>` in the test module docstring)

The contract is silent or ambiguous on these; the suite asserts the most conservative reading
and any implementer disagreeing should change the contract (ADR) rather than the tests silently:
per-pair slop (A1), unordered phrases (A2), lexical channels return only positive matches (A3),
`param_only` without boosts (A4), bm25f field mapping and raw-vs-boosted components (A5),
`FLAT_0` as an ordinary term (A6), SAX score vs components (A7), fetch normalisation (A8),
failed upsert leaves the old document (A9), filters vs BM25 statistics (A10), duplicate ids in one
batch (A11), `create=True` on an existing index (A12), unresolved ANN vector error type (A13),
Japanese lexical tokenisation not covered (A14).
