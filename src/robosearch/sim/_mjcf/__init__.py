"""Private helpers of :mod:`robosearch.sim.mjcf_builder` (task P1-05).

XML plumbing (``xmlutil``), scene flattening (``flatten``), parameter models (``params``),
parameter application (``apply``), sensors / cameras (``sensors``), lighting (``lighting``),
asset and commit identity (``identity``). Nothing here imports ``mujoco`` at module import time;
the one place that compiles a model (``introspect``) goes through ``robosearch.sim.import_mujoco``.
"""
