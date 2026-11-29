"""Throw-away latency / memory benchmark of ``LocalIndexBackend`` on a synthetic corpus.

Not a test (the name does not match ``test_*``); run it under the heavy-job lock::

    ROBOSEARCH_WORKERS=2 uv run --no-sync python scripts/heavy_lock.py -- \
        uv run --no-sync python tests/unit/index/bench_local_backend.py \
        --docs 200000 --out /path/dir

Corpus: ``--docs`` segments, 20 per episode, text and motion vectors of ``--dims`` dimensions
(streamed in batches so the corpus never sits in memory), templated captions, random events, SAX
grams and numeric parameters (seeded). Prints p50/p95 in ms per channel (with and without hard
filters), the 300-id fetch, feed floors, build time, open time, disk and resident memory.
"""

from __future__ import annotations

import argparse
import json
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from robosearch.index.local_backend import LocalIndexBackend, make_local_backend
from robosearch.schemas import (
    EventQuery,
    ParsedSearchPlan,
    PhysicsEventType,
    QueryVectorKey,
    RangeFilter,
    RecallChannel,
    RecallRequest,
    SaxField,
    SegmentDocument,
    SoftBoost,
    uri_from_local_path,
)
from tests.integration.contract_support import (
    base_manifest,
    drop_vector_field,
    make_doc,
    replace_vector_field,
)

WORDS = [
    *("grasp", "lift", "place", "push", "pull", "slide", "rotate", "insert", "press", "release"),
    *("approach", "retract", "hold", "drop", "cylinder", "cuboid", "sphere", "bracket", "pallet"),
    *("bottle", "gripper", "wrist", "camera", "table", "shelf", "bin", "handle", "slip", "force"),
    *("spike", "torque", "contact", "stable", "unstable", "fast", "slow", "smooth", "jerky"),
]
JA = ("円柱を掴んで持ち上げた", "箱を静かに運んだ", "力覚スパイクの直後に滑った", "ボトルを押した")
TASKS = ("pickplace", "insertion", "polishing", "pushing", "stacking")
ROBOTS = ("franka_emika_panda", "ur5e", "kuka_iiwa")
EVENTS = [e.value for e in PhysicsEventType]
RNG_SEED = 20261128


def manifest(dims: int) -> Any:
    m = base_manifest()
    for f in ("video_emb_wrist", "video_emb_third_person", "motion_sensor_emb_robot"):
        m = drop_vector_field(m, f)
    for f in ("text_emb", "motion_sensor_emb_canonical"):
        m = replace_vector_field(m, f, dims=dims)
    return m


def synthetic_batch(
    start: int, count: int, dims: int, rng: np.random.Generator
) -> list[SegmentDocument]:
    template = make_doc(0).model_dump(mode="python")
    text = rng.normal(size=(count, dims)).astype(np.float32)
    motion = rng.normal(size=(count, dims)).astype(np.float32)
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    motion /= np.linalg.norm(motion, axis=1, keepdims=True)
    docs: list[SegmentDocument] = []
    for i in range(count):
        n = start + i
        ep = n // 20
        d = {
            **template,
            "params": dict(template["params"]),
            "sensor_stats": dict(template["sensor_stats"]),
        }
        d["uris"] = dict(template["uris"])
        d["segment_id"] = f"01JDK3M9Q2R7T5V8X1ZB4C{ep % 10000:04d}:sliding_2s:{n:08d}"
        d["episode_id"] = f"01JDK3M9Q2R7T5V8X1ZB4C{ep % 10000:04d}"
        start_sec = (n % 20) * 0.5
        d["start_sec"], d["end_sec"] = start_sec, start_sec + 2.0
        ok = bool(rng.random() < 0.5)
        d["params"].update(
            robot_model=ROBOTS[n % 3], task_type=TASKS[int(rng.integers(0, 5))],
            object_mass_kg=round(float(rng.uniform(0.1, 5.0)), 3),
            surface_friction=round(float(rng.uniform(0.05, 1.2)), 3),
            ctrl_mode=("position", "velocity", "torque", "impedance")[int(rng.integers(0, 4))],
            task_success=ok,
            failure_mode="none" if ok else ("slip", "drop")[int(rng.integers(0, 2))],
            physics_stability_score=round(float(rng.uniform(0, 1)), 3),
        )  # fmt: skip
        d["sensor_stats"]["peak_contact_force_n"] = round(float(rng.uniform(0, 100)), 3)
        d["auto_caption_en"] = " ".join(rng.choice(WORDS, size=8))
        d["auto_caption_ja"] = JA[int(rng.integers(0, 4))]
        d["mjcf_entities"] = [str(rng.choice(WORDS[14:24])), "franka"]
        d["event_sequence_tokens"] = " ".join(
            str(rng.choice(EVENTS[:6])) for _ in range(int(rng.integers(0, 9)))
        )
        for f in ("force", "slip", "torque", "ee_vel"):
            d[f"sax_tokens_{f}"] = " ".join(
                "".join(rng.choice(list("abcdefgh"), size=3))
                for _ in range(int(rng.integers(8, 16)))
            )
        d["vectors"] = {
            "text_emb": text[i].astype(np.float16).astype(np.float64).tolist(),
            "video_emb_wrist": None, "video_emb_third_person": None,
            "motion_sensor_emb_canonical": motion[i].astype(np.float16).astype(np.float64).tolist(),
            "motion_sensor_emb_robot": None,
        }  # fmt: skip
        docs.append(SegmentDocument.model_validate(d))
    return docs


def rss_mb() -> float:
    import os

    out = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True
    )
    return int(out.stdout.strip()) / 1024


def pct(xs: list[float]) -> dict[str, float]:
    a = np.asarray(xs) * 1000.0
    return {
        "p50": round(float(np.percentile(a, 50)), 2),
        "p95": round(float(np.percentile(a, 95)), 2),
    }


def timed(fn: Any, args: list[Any]) -> dict[str, float]:
    ts: list[float] = []
    for a in args:
        t = time.perf_counter()
        fn(a)
        ts.append(time.perf_counter() - t)
    return pct(ts)


def requests(dims: int, n_q: int, rng: np.random.Generator) -> dict[str, list[RecallRequest]]:
    out: dict[str, list[RecallRequest]] = {k: [] for k in (
        "bm25f", "bm25f+filter", "event", "event+filter", "sax", "sax+filter", "ann_text",
        "ann_text+filter", "ann_motion", "param_only+boosts",
    )}  # fmt: skip
    success = RangeFilter(field="params.task_success", eq=True)
    stable = RangeFilter(field="params.physics_stability_score", gte=0.5)
    for _ in range(n_q):
        mass_lo = float(rng.uniform(0.1, 3.0))
        filters = (
            RangeFilter(field="params.ctrl_mode", eq="torque"),
            RangeFilter(field="params.object_mass_kg", gte=mass_lo, lte=mass_lo + 2.0),
        )
        words = " ".join(rng.choice(WORDS, size=int(rng.integers(1, 4))))
        ev = [PhysicsEventType(str(rng.choice(EVENTS[:6]))) for _ in range(int(rng.integers(2, 4)))]
        grams = " ".join("".join(rng.choice(list("abcdefgh"), size=3)) for _ in range(6))
        vec = tuple(float(x) for x in rng.normal(size=dims))
        for suffix, hard in (("", ()), ("+filter", filters)):
            p_lex = ParsedSearchPlan(lexical_query=words, hard_filters=hard)
            p_ev = ParsedSearchPlan(
                event_query=EventQuery(tokens=tuple(ev), max_gap=2, ordered=True),
                hard_filters=hard,
            )
            p_none = ParsedSearchPlan(hard_filters=hard)
            out["bm25f" + suffix].append(
                RecallRequest(channel=RecallChannel.bm25f, k=200, plan=p_lex)
            )
            out["event" + suffix].append(
                RecallRequest(channel=RecallChannel.event_phrase, k=200, plan=p_ev)
            )
            out["sax" + suffix].append(
                RecallRequest(channel=RecallChannel.sax_ngram, k=200, plan=p_none,
                              sax_tokens={SaxField.force: grams, SaxField.slip: grams})
            )  # fmt: skip
            out["ann_text" + suffix].append(
                RecallRequest(channel=RecallChannel.ann_text, k=200, plan=p_none,
                              vector_key=QueryVectorKey.text_to_text_emb, vector=vec)
            )  # fmt: skip
        out["ann_motion"].append(
            RecallRequest(channel=RecallChannel.ann_motion_canonical, k=200,
                          plan=ParsedSearchPlan(hard_filters=filters),
                          vector_key=QueryVectorKey.motion_to_canonical, vector=vec)
        )  # fmt: skip
        out["param_only+boosts"].append(
            RecallRequest(
                channel=RecallChannel.param_only, k=200,
                plan=ParsedSearchPlan(
                    hard_filters=filters,
                    soft_boosts=(
                        SoftBoost(filter=success, weight=2.0),
                        SoftBoost(filter=stable),
                    ),
                ),
            )
        )  # fmt: skip
    return out


def probe(path: Path, dims: int) -> None:
    """Clean-process resident memory: after opening the index and after 300 mixed queries."""
    backend = make_local_backend(uri_from_local_path(path), manifest(dims), create=False)
    out: dict[str, float] = {"rss_open_mb": round(rss_mb(), 1)}
    qs = requests(dims, 50, np.random.default_rng(11))
    for reqs in qs.values():
        for r in reqs[:30]:
            backend.recall(r)
    out["rss_after_300_queries_mb"] = round(rss_mb(), 1)
    backend.close()
    print(json.dumps(out))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", type=Path, default=None)
    ap.add_argument("--docs", type=int, default=20_000)
    ap.add_argument("--dims", type=int, default=256)
    ap.add_argument("--queries", type=int, default=150)
    ap.add_argument("--batch", type=int, default=5_000)
    ap.add_argument("--out", type=Path, default=Path("."))
    args = ap.parse_args()
    if args.probe is not None:
        probe(args.probe, args.dims)
        return
    path = args.out / f"idx_{args.docs}_{args.dims}"
    shutil.rmtree(path, ignore_errors=True)
    args.out.mkdir(parents=True, exist_ok=True)
    mf = manifest(args.dims)
    uri = uri_from_local_path(path)
    rng = np.random.default_rng(RNG_SEED)
    result: dict[str, Any] = {"docs": args.docs, "dims": args.dims}

    backend = make_local_backend(uri, mf, create=True)
    t0 = time.perf_counter()
    gen_s = 0.0
    for a in range(0, args.docs, args.batch):
        g = time.perf_counter()
        batch = synthetic_batch(a, min(args.batch, args.docs - a), args.dims, rng)
        gen_s += time.perf_counter() - g
        rep = backend.feed(batch)
        assert rep.n_failed == 0, rep
    build = time.perf_counter() - t0 - gen_s
    result["build_s"] = round(build, 2)
    result["build_docs_per_s"] = round(args.docs / build)
    result["rss_after_build_mb"] = round(rss_mb(), 1)
    backend.close()
    result["disk_mb"] = round(
        sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 2**20, 1
    )

    t = time.perf_counter()
    backend = make_local_backend(uri, mf, create=False)
    result["open_s"] = round(time.perf_counter() - t, 2)
    result["count"] = backend.count()
    assert isinstance(backend, LocalIndexBackend)

    qs = requests(args.dims, args.queries, np.random.default_rng(7))
    for _ in range(3):  # warm up
        for reqs in qs.values():
            backend.recall(reqs[0])
    result["recall_ms"] = {name: timed(backend.recall, reqs) for name, reqs in qs.items()}
    ids = [h.segment_id for h in backend.recall(qs["param_only+boosts"][0])][:200]
    pool = [h.segment_id for r in qs["ann_text"][:5] for h in backend.recall(r)]
    sets = [list(np.random.default_rng(i).choice(pool, size=300, replace=False)) for i in range(40)]
    result["fetch300_ms"] = timed(backend.fetch, sets)
    result["rss_after_queries_mb"] = round(rss_mb(), 1)
    result["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)

    floors: dict[str, float] = {}
    for size in (1, 10, 100, 1000):
        batch = synthetic_batch(10_000_000 + size * 1000, size, args.dims, rng)
        s = time.perf_counter()
        backend.feed(batch)
        floors[str(size)] = round(time.perf_counter() - s, 3)
    result["feed_floor_s"] = floors
    s = time.perf_counter()
    backend.delete(ids[:100])
    result["delete100_s"] = round(time.perf_counter() - s, 3)
    backend.close()
    probed = subprocess.run(
        [sys.executable, "-m", "tests.unit.index.bench_local_backend", "--probe", str(path),
         "--dims", str(args.dims)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    result["clean_process_rss"] = json.loads(probed.stdout.strip().splitlines()[-1])
    print(json.dumps(result, indent=2))
    (args.out / f"bench_{args.docs}_{args.dims}.json").write_text(json.dumps(result, indent=2))
    _ = ids


if __name__ == "__main__":
    main()
