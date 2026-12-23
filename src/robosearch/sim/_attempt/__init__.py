"""Private parts of :mod:`robosearch.sim.attempt`, the ER agent attempt runner (ADR-0023 A-21).

* :mod:`~robosearch.sim._attempt.spec`: scene specification, attempt key, payload (no ``mujoco``).
* :mod:`~robosearch.sim._attempt.frames_io`: the frames of an attempt in the lake (no ``mujoco``).
* :mod:`~robosearch.sim._attempt.entry`: the spawn target; a trampoline that imports the worker only
  inside the child, so the parent (the agent loop) never imports ``mujoco``.
* :mod:`~robosearch.sim._attempt.rollout`: scene build, the whole scripted controller, the outcome.
* :mod:`~robosearch.sim._attempt.render`: the four frames (``mj_forward`` before every render).
* :mod:`~robosearch.sim._attempt.worker`: what the spawned process does.

Only ``rollout``, ``render`` and ``worker`` import ``mujoco`` (through ``sim.import_mujoco``).
"""
