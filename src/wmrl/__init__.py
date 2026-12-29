"""Teacher-guided world-model reinforcement learning on top of the CGC shield.

The policy outputs per-ICV plan modulations (an ICV-ICV priority score ``p``
and a yield delay ``delta``); the conflict-gap planner turns them into speed
profiles and certifies them exactly as before.  A zero residual reproduces
the frozen teacher (r6) byte for byte.  Separate from the historical
``src/rl`` package (M8A interface), which is left untouched.
"""
