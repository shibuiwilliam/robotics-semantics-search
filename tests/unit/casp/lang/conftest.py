"""Optional aliasing of ``robosearch.casp.lang`` to a mutated copy (mutation testing only).

``mutation_runner.py`` sets ``CASP_LANG_MUTANT_DIR`` to a directory holding a mutated copy of the
package and runs a subset of these tests in a subprocess; this hook loads that copy under the real
package name (the modules use relative imports) before any test module imports it. Without the
variable nothing happens.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from pathlib import Path


def _install_mutant(directory: Path) -> None:
    importlib.import_module("robosearch.casp")  # the parent package must exist first

    name = "robosearch.casp.lang"
    for loaded in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
        del sys.modules[loaded]
    spec = importlib.util.spec_from_file_location(
        name, directory / "__init__.py", submodule_search_locations=[str(directory)]
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


_MUTANT = os.environ.get("CASP_LANG_MUTANT_DIR")
if _MUTANT:
    _install_mutant(Path(_MUTANT))
