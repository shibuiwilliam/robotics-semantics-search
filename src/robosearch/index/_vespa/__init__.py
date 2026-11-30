"""Private building blocks of ``robosearch.index.vespa_backend`` (ADR-0014).

``layout`` / ``app`` / ``deploy`` describe, render and deploy the application package; the other
modules serve the backend. Nothing here is public API. Importing any of them contacts no server
and needs no optional dependency (pyvespa is imported only when a backend is opened).
"""
