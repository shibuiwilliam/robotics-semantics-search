"""Private helpers of :mod:`robosearch.sim.pass2_render` (task P1-10).

* :mod:`~robosearch.sim._pass2.frames`: pure frame-time mapping (nearest stored physics step).
* :mod:`~robosearch.sim._pass2.shards`: the ADR-0007 process-per-shard runner (spawn, deadline,
  kill and join). Generic and mujoco-free, so it is unit-tested with fake workers.

Nothing here imports ``mujoco``.
"""
