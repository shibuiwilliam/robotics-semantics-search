# ADR-0003: Embedders (`text_embed` and `video_embed`: model id and revision)

- **Status:** accepted
- **Date:** 2026-11-28
- **Owner task:** P2-S2

## Context

CLAUDE.md sections 4.4 (item 4) and 4.5 need a pinned `model@revision` and `dims` for the two embedding tasks that feed the index: `text_embed` (for `text_emb`) and `video_embed` (for `video_emb_wrist` and `video_emb_third_person`). The provider rule of section 9.2 requires a bake-off or ADR and a re-index plan for such a choice, and invariant 12 puts `model@revision`, `dims` and dtype of every vector field in the index manifest. Local-first (section 2) applies: only models already in the local Hugging Face cache were tested (`HF_HUB_OFFLINE=1`, no download, no API tier), and index embeddings never come from an API (invariant 11). The `ts_embed` task is out of scope (ADR-0006).

The bake-off (task P2-S2, evaluator; raw data and scripts under `data/reports/p2-s2/`, gitignored and regenerable with the commands in its `README.md`) used real annotated segments: 480 episodes sampled from the 900 catalogued ones (robots `franka_panda` and `ur5e_2f85`, 2 tasks, 2 object shapes), giving 10,681 segments with template captions in English and Japanese. Text relevance comes only from ground-truth metadata (robot, task, failure mode, shape, parameter bands, phase, detected events); 64 hand-written paired EN/JA queries. The image part used 600 segments x 2 cameras from 200 rendered episodes (1,200 items) and 18 text queries. Seed 20261128. Reference machine: Apple M-series Mac, macOS 27.0.1, arm64, Python 3.12.9, torch 2.15.0, transformers 5.24.1, sentence-transformers 6.3.0, MPS.

Every number below comes from `data/reports/p2-s2/results/*.json` (see the evidence table); a statement marked "(derived)" is arithmetic on those numbers, and "(judgement)" is not a measurement.

## Options considered

Text (JA + EN):

1. `intfloat/multilingual-e5-small` (384 d, 512-token window).
2. `intfloat/multilingual-e5-base` (768 d, 512-token window).
3. `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 d, 128-token window).
4. `sentence-transformers/all-MiniLM-L6-v2` (384 d, English-only sanity baseline).

Image-text:

5. `google/siglip-base-patch16-224` (768 d, English 32k-vocab tokenizer).
6. `google/siglip2-base-patch16-224` (768 d, 256k-vocab tokenizer).

The cached LAION CLIP is `open_clip`-only and cannot be loaded by the provider, so it was excluded. All six candidates loaded and ran. Nothing outside the local cache was measured (no larger or newer models).

## Decision

1. **`text_embed` = `intfloat/multilingual-e5-base@d128750597153bb5987e10b1c3493a34e5a4502a`**, `provider: hf_local`, `dims: 768`, `extra: {query_prefix: "query: ", document_prefix: "passage: ", batch_size: 32}`, device `auto`. **This is a tie-break, not a measured win.** On retrieval quality it is statistically indistinguishable from `paraphrase-multilingual-MiniLM-L12-v2@e8f8c211226b894fcb81acc59f3b34ba3efd5f42`: the paired nDCG@10 difference on English documents is -0.006 [-0.085, 0.072] and over all four directions pooled -0.016 [-0.085, 0.047], both not significant. The tie is broken by two properties that are not about the measured score: (a) a 512-token window against 128 tokens (the MiniLM truncates 7.6 % of the template Japanese captions and 0 % of the English ones; a longer VLM caption or `caption + task metadata` document would be truncated more), and (b) E5 is trained for query-to-passage retrieval and its `query: ` / `passage: ` prefixes match the provider's `role` contract (ADR-0010).
2. **Documented low-memory fallback: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2@e8f8c211226b894fcb81acc59f3b34ba3efd5f42`**, 384 d, no prefixes. Same quality within noise, about 3x the throughput and half the accelerator memory (table below). Its consequences: `dims` becomes 384, which is a different manifest, so switching is a full re-embed and re-index (provider rule 9.2); it keeps the 128-token truncation of Japanese captions.
3. **Excluded:** `multilingual-e5-small` (significantly worse than both others on the English-document view: -0.100 against e5-base and -0.106 against the MiniLM, both with confidence intervals that exclude 0) and `all-MiniLM-L6-v2` (English-only: Japanese-to-Japanese nDCG@10 0.193 and Japanese-to-English 0.160, against 0.509 to 0.549 and 0.527 to 0.539 for the two retained multilingual models).
4. **`video_embed` = `google/siglip2-base-patch16-224@75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`**, `provider: hf_local`, `dims: 768`, `extra: {batch_size: 16}` (the provider pads SigLIP text to 64 tokens), no text prefix, device `auto`. SigLIP v1 (`google/siglip-base-patch16-224@7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed`) is the equal-quality alternative with about 40 % of SigLIP2's accelerator memory (1,061 MB against 2,549 MB driver allocation). This is also a near-tie (no significant difference on text-to-image; video-to-video differs by at most 0.008 nDCG@10, near the ceiling): SigLIP2 is preferred because it loses nothing measurable and its 256k-vocabulary tokenizer gives Japanese queries a direct path (decision 6).
5. **Per-segment video vector pooling: the single centre frame is the default.** The L2-normalised mean of 4 keyframes (at 12.5, 37.5, 62.5 and 87.5 % of the segment window, nearest persisted `frame_timestamps_sec`, never `k*fps`) is OPTIONAL: its gain is tiny (video-to-video relB nDCG@10 +0.005 [0.003, 0.008] for SigLIP v1 and +0.010 [0.007, 0.014] for SigLIP2; text-to-image on English queries +0.013 and +0.026 with intervals that include 0) and it costs 4x the image embeddings. Enable it by configuration only if the rendering budget allows.
6. **Japanese to video vectors: the router glossary (JA to EN, CLAUDE.md section 4.4) stays the primary path for `ann_video_*` legs.** A direct Japanese query vector from SigLIP2 was measured (nDCG@10 0.605 [0.425, 0.772], n = 18), but the evidence is too noisy to drop the glossary route: the n = 18 set contains single queries that score 0.0 in English and 1.0 in Japanese for both models (e.g. the "gripper camera close-up" query).
7. **Manifest consequences (invariant 12).** The index manifest records, for `text_emb`: `intfloat/multilingual-e5-base@d128750597153bb5987e10b1c3493a34e5a4502a`, 768, `float16`; for `video_emb_wrist` and `video_emb_third_person`: `google/siglip2-base-patch16-224@75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`, 768, `float16`. `motion_sensor_emb_canonical` / `_robot` (256) belong to ADR-0006. `QueryVectorKey` keys `text_to_text_emb` and `example_text_to_text_emb` both live in the `text_emb` space; `text_to_video_*` and `example_video_to_video_*` live in the `video_emb_*` space (ADR-0010).
8. **`configs/providers.yaml` rows** (single-writer file; the orchestrator applies them in a serialized step, this ADR does not edit it):

```yaml
text_embed:
  tier: local
  provider: hf_local
  model: intfloat/multilingual-e5-base
  revision: d128750597153bb5987e10b1c3493a34e5a4502a
  dims: 768
  extra: {query_prefix: "query: ", document_prefix: "passage: ", batch_size: 32}

video_embed:
  tier: local
  provider: hf_local
  model: google/siglip2-base-patch16-224
  revision: 75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2
  dims: 768
  extra: {batch_size: 16}
```

## Consequences

- **Re-index plan (provider rule 9.2).** `text_embed` goes from the 1024-d mock to 768 d, `video_embed` from the 512-d mock to 768 d. Any index built with the mock providers fails the manifest check (model, revision or dims mismatch) and is rebuilt from the lake with `pipeline/indexer.py`; there is no data to migrate. No `SegmentDocument` field is added or removed, so there is no schema-version bump; the dims and `model@revision` are manifest content.
- **Vector bytes (derived, float16):** 1,536 B per 768-d vector. A segment with `text_emb`, both video vectors and the 256-d canonical motion vector is 5,120 B (about 5.1 KB); an unrendered segment (text and motion only) is 2,048 B. Both are inside the "<= ~7 KB per segment" estimate of CLAUDE.md section 2.4. At 1 M segments the `text_emb` matrix alone is 1.5 GB (0.77 GB with the MiniLM fallback), which exact matmul still handles per ADR-0002 (its sizing was measured at 256 d and 1024 d; 768 d lies between).
- **Cost of re-embedding `bench-small`** (derived): about 22.25 segments per episode (10,681 / 480), so about 4,450 segments for 200 episodes; at the measured full-corpus MPS rate of 464 (Japanese) to 543 (English) captions/s that is about 8 to 10 s of text embedding per language (about 3 s with the MiniLM). Video vectors exist only for the 20 rendered episodes: about 900 segment-camera vectors (20 x about 22.5 segments x 2 cameras), so about 900 frames (about 6 s at the measured 153 images/s) with the centre-frame default, or about 3,600 frames (about 23 s) with 4-frame pooling. Model load is 1 to 2 s (measured 2.1 s for e5-base, 1.3 s for SigLIP2).
- **Memory (MPS driver allocation, one model resident):** e5-base 2,153 MB, MiniLM 1,065 MB, SigLIP2 2,549 MB, SigLIP v1 1,061 MB; peak RSS 0.9 to 1.5 GB for the text models and 2.0 to 2.3 GB for the image models (MPS runs). Text and video models loaded together are about 4.7 GB of MPS: fine on 128 GB, tight on 16 GB. The "one model in memory at a time" rule of section 10.6 still holds for the pipeline stages; a 16 to 32 GB machine scales down with the MiniLM fallback and SigLIP v1 (the latter keeps `dims` 768, so only the text model's dims change).
- **Query-time latency** (batch 1, warm; the scene_discovery budget is p95 < 300 ms): one query embeds in 4.5 to 18.1 ms (p50) across all tested models and devices, p95 at most 20.0 ms, under 7 % of the budget; for the chosen e5-base it is 7.5 / 11.6 ms (MPS) and 11.8 / 13.0 ms (CPU) as p50 / p95. At batch 1 the CPU is as fast as MPS or faster for the small text models, so serving can run on CPU and leave MPS to batch jobs. MPS and CPU embeddings agree to cosine >= 0.9999998 for every text model and 0.99999994 for the images, so device numerics cannot cause training-serving skew (section 4.6).
- **The embedding alone will not reach the section 1.3 `scene_discovery` target** (NDCG@10 >= 0.80): absolute text nDCG@10 is 0.49 to 0.63 for every dense model on this corpus. BM25F, hard filters and LTR carry the rest. BM25 is competitive in the same-language directions (0.517 English, 0.501 Japanese for the BM25 baseline) but collapses cross-lingually (0.132 and 0.127); the dense models' value is the cross-lingual gain (e5-base minus BM25: +0.394 [0.280, 0.509] Japanese-to-English, +0.365 [0.275, 0.453] English-to-Japanese).
- **What video vectors can and cannot do.** Video-to-video recovers robot and object shape almost perfectly (relB 0.96 to 0.97) but task and failure mode are not visible in a single frame (relA 0.43, mostly robot identity). Video vectors support "similar scene, same robot and object" and text-to-scene queries about object, robot and camera; they cannot find a failure mode by themselves (that is the job of `event_phrase`, `sax_ngram` and the time-series layers).
- The provider already supports everything above (`extra.query_prefix`, `extra.document_prefix`, SigLIP text padding); no code change is needed.

## Caveats (limits of the evidence)

1. **Shared-source optimism.** The text evaluation used template captions that are generated from the same metadata from which relevance is derived. This is not string matching (the 64 queries are free paraphrases and many facts are truncated or implicit in the caption), but the source is shared, so absolute scores are optimistic for VLM captions and real video. The ranking among candidates is what is informative, and most gaps between models are inside the noise of 64 text queries (95 % bootstrap intervals roughly +-0.09) and 18 image queries (roughly +-0.13 to +-0.17).
2. **`text_emb` input was not evaluated as specified.** CLAUDE.md section 4.1 defines `text_emb` as the embedding of caption plus task metadata; the bake-off embedded the caption only. An EN+JA concatenated document was also not tried.
3. **The simulator is stylised** (red cylinder, blue box, orange table; the wrist camera is often a featureless close-up) and the lake has only 2 robots, 2 tasks, 2 shapes and `ctrl_mode=position`, so real-footage quality may differ. Many segments of one episode share nearly the same caption (near-duplicates).
4. **Text-to-image is under-powered.** n = 18 queries; both models clear their shuffled-query control (p95) only modestly (SigLIP v1 English 0.642 against 0.512; SigLIP2 0.580 against 0.456), and single queries are unstable. The 6 katakana / maker-name robot queries are too few to rank anything.
5. **SigLIP2's multilingual claim is from upstream documentation**, not verified offline (the cached snapshots contain no model card); the configs show a 256,000-token text vocabulary against 32,000 for SigLIP v1. What was measured is Japanese-query retrieval (n = 18).
6. Paired intervals are not corrected for the number of comparisons. Timings were taken with the heavy lock held but with other light processes possibly active.

## Measurements / evidence

All raw numbers: `data/reports/p2-s2/results/` (`text_metrics.json`, `text_table.md`, `text_cost_*.json`, `image_metrics.json`, `image_controls.json`, `image_pool_paired.json`, `image_cost_*.json`, `query_latency.json`, `image_table.md`). Commands are those of `data/reports/p2-s2/README.md`, run 2026-11-28 (`corpus.py`, `text_embed.py --model <m>`, `text_metrics.py`, `keyframes.py`, `image_embed.py --model <m>`, `image_metrics.py`, `image_extra.py`, `image_pool_paired.py`, `latency.py`; model loads under `scripts/heavy_lock.py`). nDCG@10 is a mean over 64 queries with a 95 % percentile-bootstrap interval over queries (2,000 resamples).

### Text retrieval, nDCG@10 [95 % CI] (`text_metrics.json`, `text_table.md`)

| Model (revision prefix) | EN to EN | JA to JA | JA to EN | EN to JA |
| :--- | :--- | :--- | :--- | :--- |
| multilingual-e5-small (614241f) | 0.528 [0.430, 0.619] | 0.565 [0.469, 0.662] | 0.426 [0.336, 0.521] | 0.465 [0.377, 0.553] |
| **multilingual-e5-base (d128750)** | 0.628 [0.541, 0.716] | 0.509 [0.415, 0.605] | 0.527 [0.432, 0.620] | 0.491 [0.404, 0.578] |
| paraphrase-multilingual-MiniLM-L12 (e8f8c21) | 0.627 [0.538, 0.714] | 0.549 [0.462, 0.639] | 0.539 [0.444, 0.634] | 0.504 [0.412, 0.595] |
| all-MiniLM-L6 (c9745ed), English-only baseline | 0.594 [0.499, 0.683] | 0.193 [0.120, 0.280] | 0.160 [0.100, 0.229] | 0.152 [0.102, 0.202] |
| BM25 (no translation) | 0.517 [0.419, 0.616] | 0.501 [0.395, 0.607] | 0.132 [0.071, 0.198] | 0.127 [0.071, 0.191] |
| random | 0.109 [0.076, 0.146] (any direction) | | | |

MRR, capped Recall@10, P@10 and exact_recall@100 per cell are in `text_table.md`. Capped Recall@10 equals P@10 whenever there are at least 10 relevant segments (nearly always here); raw Recall@10 is about 0.01 and uninformative.

### Text paired differences (nDCG@10, 95 % paired bootstrap CI)

"English documents" is the mean of EN to EN and JA to EN per query: the directions served by a `text_emb` built from the canonical English caption.

| Comparison | View | Diff | CI | Significant |
| :--- | :--- | :--- | :--- | :--- |
| e5-base minus e5-small | English documents | +0.100 | [0.020, 0.181] | yes |
| e5-base minus paraphrase-ml-MiniLM | English documents | -0.006 | [-0.085, 0.072] | no |
| e5-small minus paraphrase-ml-MiniLM | English documents | -0.106 | [-0.194, -0.015] | yes |
| e5-base minus e5-small | all 4 directions pooled | +0.043 | [-0.016, 0.101] | no |
| e5-base minus paraphrase-ml-MiniLM | all 4 directions pooled | -0.016 | [-0.085, 0.047] | no |
| e5-small minus paraphrase-ml-MiniLM | all 4 directions pooled | -0.059 | [-0.129, 0.010] | no |
| e5-base minus BM25 | JA to EN / EN to JA | +0.394 / +0.365 | [0.280, 0.509] / [0.275, 0.453] | yes |

### Text cost (batch 32, warm, one model resident; `text_cost_*.json`)

| Model | dims | MPS captions/s EN / JA (batch 32) | CPU captions/s EN / JA | peak RSS (MPS run) | MPS driver alloc | token limit; truncated EN / JA |
| :--- | ---: | :--- | :--- | ---: | ---: | :--- |
| e5-small | 384 | 1675 / 1512 | 249 / 221 | 1,441 MB | 1,065 MB | 512; 0 % / 0 % |
| e5-base | 768 | 513 / 464 | 72 / 63 | 1,520 MB | 2,153 MB | 512; 0 % / 0 % |
| paraphrase-ml-MiniLM | 384 | 1575 / 1649 | 232 / 210 | 1,300 MB | 1,065 MB | 128; 0 % / 7.6 % |
| all-MiniLM-L6 | 384 | 1634 / 1381 | 397 / 273 | 914 MB | 1,049 MB | 256; 0 % / 0 % |

Full-corpus run (8,310 distinct English and 8,441 distinct Japanese captions), e5-base on MPS: 15.3 s and 18.2 s. Median caption length is 83 (EN) and 86 (JA) tokens for the E5 tokenizer, p99 121 and 146.

### Image-text, 1,200 items from 600 segments x 2 cameras of 200 rendered episodes (`image_metrics.json`, `image_controls.json`, `image_pool_paired.json`, `image_cost_*.json`)

| Metric | SigLIP v1 | SigLIP2 | Reference |
| :--- | :--- | :--- | :--- |
| text-to-image nDCG@10, English queries, pool4 (n = 18) | 0.642 [0.465, 0.817] | 0.580 [0.451, 0.706] | random 0.242; shuffled-query control 0.387 / 0.347 (p95 0.512 / 0.456) |
| text-to-image nDCG@10, English, centre frame | 0.629 [0.469, 0.782] | 0.554 [0.426, 0.687] | |
| text-to-image nDCG@10, Japanese queries, pool4 (n = 18) | 0.567 [0.402, 0.731] | 0.605 [0.425, 0.772] | shuffled-query control 0.328 / 0.325 (p95 0.449 / 0.447) |
| video-to-video nDCG@10, relA (robot + task + failure), pool4 docs, cluster CI | 0.430 [0.405, 0.455] | 0.431 [0.405, 0.457] | random 0.136 |
| video-to-video nDCG@10, relB (robot + shape), pool4 docs, cluster CI | 0.969 [0.963, 0.975] | 0.961 [0.954, 0.968] | random 0.420 |
| images/s MPS (batch 16) / CPU | 157 / 30.6 | 153 / 29.3 | |
| peak RSS MPS run / CPU run | 2,038 / 2,944 MB | 2,324 / 3,485 MB | |
| MPS driver allocation | 1,061 MB | 2,549 MB | |

Paired SigLIP v1 minus SigLIP2 (nDCG@10): text-to-image English pool4 +0.063 [-0.038, 0.169] (not significant); English centre +0.075 [-0.002, 0.155]; Japanese pool4 -0.038 [-0.147, 0.050]; video-to-video relA -0.001 [-0.009, 0.006]; relB +0.008 [0.002, 0.013] (significant, negligible, both near the ceiling). Pool4 minus centre frame (paired, nDCG@10): relB +0.005 [0.003, 0.008] (v1) and +0.010 [0.007, 0.014] (v2); text-to-image English +0.013 [-0.039, 0.076] (v1) and +0.026 [-0.014, 0.076] (v2). MPS against CPU image embeddings of 20 centre frames: min cosine 0.99999994.

### Query-time latency (batch 1, warm; n = 384 calls per text cell, 108 per image-text cell; `query_latency.json`)

| Model | MPS p50 / p95 ms | CPU p50 / p95 ms |
| :--- | :--- | :--- |
| e5-small | 7.3 / 9.2 | 4.8 / 5.2 |
| e5-base | 7.5 / 11.6 | 11.8 / 13.0 |
| paraphrase-ml-MiniLM | 6.5 / 8.8 | 4.6 / 5.0 |
| all-MiniLM-L6 | 4.5 / 5.7 | 2.5 / 2.8 |
| siglip-base-224 (text tower) | 7.5 / 10.6 | 18.1 / 20.0 |
| siglip2-base-224 (text tower) | 7.3 / 10.9 | 18.1 / 19.6 |

## Follow-ups

- [ ] Orchestrator: apply the two `configs/providers.yaml` rows of decision 8 in a serialized step (single-writer hotspot); `pipeline/indexer.py` then writes the manifest with these `model@revision` and dims.
- [ ] Re-run the text part on the real `text_emb` input (caption plus task metadata, optionally EN+JA concatenated) and on VLM captions if ADR-0004's optional VLM path is enabled (caveats 1 and 2).
- [ ] Measure Japanese queries against SigLIP2 on a larger labelled set before dropping the glossary route for `ann_video_*` (decision 6).
- [ ] Decide whether to enable 4-frame pooling (decision 5) once the Phase 2 rendering budget is known.
- [ ] Re-embed `bench-small` with the pinned models as part of the first real index build; record wall time in `docs/benchmarks.md` to replace the derived estimate above.

## Related

- Tasks: P2-S2 (this bake-off), P2-S3 / ADR-0004 (captioner), P2-S1 / ADR-0002 (index sizing)
- Spec sections: CLAUDE.md 2.2, 4.4 (item 4), 4.5, 4.6 (parity), 9.2 (provider rule), invariants 11 to 13
- Other ADRs: ADR-0002 (local index stack), ADR-0004 (captioner), ADR-0006 (time-series encoder, planned), ADR-0010 (provider contract: `role`, L2-normalised float32 rows; `QueryVectorKey`)
