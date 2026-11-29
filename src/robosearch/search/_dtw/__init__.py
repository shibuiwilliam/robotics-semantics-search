"""Private building blocks of ``robosearch.search.dtw_reranker`` (import the facade instead).

Amplitude / normalization policy
    Windows are NOT z-normalized: ``feature = canonical_50hz / scale_c`` with a fixed per-channel
    ``scale_c`` from ``configs/search/dtw.yaml`` (rounded typical amplitudes measured on
    bench-small). A 40 N force spike (2 scale units at 20 N) is therefore far from a 2 N one
    (0.1), and channels in different units are comparable because every difference is expressed
    in scales. The per-sample, per-channel difference is truncated at ``cost_clip`` scales so one
    wild sample cannot dominate. A channel the caller left at ~0 everywhere is not matched.

Band (see ``kernel.py``)
    ``r = floor(band_ratio * M)``; a path that starts at series column ``s`` stays within
    ``|(j - s) - i| <= r`` of its own start diagonal.

Normalization of the distance
    best path cost / ``M`` (mean cost per query sample, scale units, lower is better).
"""
