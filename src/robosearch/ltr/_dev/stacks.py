"""One shared index plus embedders, one orchestrator per Japanese-baseline candidate (D-5).

Opening an index takes its exclusive writer lock and loads the embedders, so the real provider
opens the evaluation stack ONCE (``ltr/_eval/stack.open_eval_stack``, read-only use) and builds
one orchestrator per candidate over the shared backend and embedders:

* the router of the orchestrator AND the router that plans the query (``plan_call``) are the same
  scratch :class:`QueryRouter` built from the candidate's ``RouterConfig`` (J1 / J2),
* the orchestrator's profiles are the candidate's ``ProfilesConfig`` (J3),
* the reranker is a fresh :class:`PoolCapture` (the RRF order; nothing is logged).

The query embedders are the raw ones (no replay cache): a different embedded text must produce a
different vector. The parts are injected through :class:`SharedParts`, so the unit tests build the
same orchestrators over a scripted backend.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from robosearch.index.base import IndexBackend
from robosearch.ltr._collect.calls import WaveformMaker
from robosearch.ltr._dev.variants import Variant, profiles_config_for, router_config_for
from robosearch.ltr._eval.runner import PoolCapture, StackLike
from robosearch.providers.base import ImageTextEmbedder, TextEmbedder, TSEmbedder
from robosearch.search._orchestrator.config import ProfilesConfig, SimilarConfig
from robosearch.search._router.config import Glossary, RouterConfig
from robosearch.search.orchestrator import DtwAttach, SearchOrchestrator
from robosearch.search.query_router import QueryRouter

__all__ = ["SharedParts", "StackProvider", "VariantStack", "VariantStacks", "open_real_provider"]

_log = logging.getLogger(__name__)


class StackProvider(Protocol):
    """What the commands need: a stack per candidate and the identity of the index."""

    @property
    def index_manifest_sha256(self) -> str: ...

    def stack_for(self, variant: Variant) -> StackLike: ...

    def close(self) -> None: ...


@dataclass(eq=False)
class VariantStack:
    """The stack of one candidate (implements the runner's ``StackLike``)."""

    orchestrator: SearchOrchestrator
    capture: PoolCapture
    router: QueryRouter
    similar: SimilarConfig
    waveform_maker: WaveformMaker | None


@dataclass(eq=False)
class SharedParts:
    """The parts every candidate shares (opened once)."""

    backend: IndexBackend
    text: TextEmbedder | None
    image: ImageTextEmbedder | None
    ts: TSEmbedder | None
    dtw: DtwAttach | None
    waveform_maker: WaveformMaker | None
    glossary: Glossary | None
    index_manifest_sha256: str
    closers: list[Callable[[], None]] = field(default_factory=lambda: [])


class VariantStacks:
    """:class:`StackProvider` over :class:`SharedParts` and the committed base configurations."""

    def __init__(self, shared: SharedParts, router: RouterConfig, profiles: ProfilesConfig) -> None:
        self._shared = shared
        self._router = router
        self._profiles = profiles
        self._stacks: dict[str, VariantStack] = {}
        self._closed = False

    @property
    def index_manifest_sha256(self) -> str:
        return self._shared.index_manifest_sha256

    def stack_for(self, variant: Variant) -> VariantStack:
        existing = self._stacks.get(variant.id)
        if existing is not None:
            return existing
        s = self._shared
        router_cfg = router_config_for(self._router, variant)
        profiles = profiles_config_for(self._profiles, variant)
        router = QueryRouter(router_cfg, s.glossary)
        capture = PoolCapture()
        orchestrator = SearchOrchestrator(
            s.backend,
            router=router,
            text_embedder=s.text,
            image_embedder=s.image,
            ts_embedder=s.ts,
            reranker=capture,
            dtw=s.dtw,
            profiles=profiles,
        )
        stack = VariantStack(orchestrator, capture, router, profiles.similar, s.waveform_maker)
        self._stacks[variant.id] = stack
        return stack

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        steps: list[Callable[[], None]] = [st.orchestrator.close for st in self._stacks.values()]
        steps += list(reversed(self._shared.closers))
        for step in steps:
            try:
                step()
            except Exception:
                _log.warning("error while closing the dev stacks", exc_info=True)


def open_real_provider(
    settings: Any, collect_cfg: Any, router: RouterConfig, profiles: ProfilesConfig
) -> VariantStacks:
    """Open ``data/index/<collect_cfg.index_name>`` once on the CPU (the heavy part).

    The caller must have passed ``guards.check_index_name`` and run under the heavy lock. DTW
    prewarming is off (an RRF-only measurement and a lazy cold read for the few waveform queries).
    """
    from robosearch.ltr._eval.stack import open_eval_stack
    from robosearch.ltr._eval.vectors import VectorCache
    from robosearch.settings import DeviceChoice

    stack = open_eval_stack(
        settings,
        collect_cfg.model_copy(update={"dtw_prewarm": False}),
        device=DeviceChoice.CPU,
        cache=VectorCache(),
        replay=False,
        profiles=profiles,
    )
    shared = SharedParts(
        backend=stack.backend,
        text=stack.text,
        image=stack.image,
        ts=stack.ts,
        dtw=stack.dtw,
        waveform_maker=stack.waveform_maker_,
        glossary=None,
        index_manifest_sha256=stack.index_manifest_sha256,
        closers=[stack.close],
    )
    return VariantStacks(shared, router, profiles)
