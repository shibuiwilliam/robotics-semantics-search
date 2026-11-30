"""Internals of the MJX Pass 1 backend (ADR-0018). Use :mod:`robosearch.sim.pass1_mjx`.

``runtime`` is the only module that imports ``jax`` / ``mujoco.mjx`` (lazily, on first use);
``support`` decides what is refused, ``view`` writes the host view, ``episode`` steps one
episode.
"""
