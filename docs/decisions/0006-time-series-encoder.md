# ADR-0006: Time-series encoder for `ts_embed` (`motion_sensor_emb_canonical`): weight-free summary statistics

- **Status:** accepted
- **Date:** 2026-11-28
- **Owner task:** P2-S5

## Context

CLAUDE.md section 4.4 item 4 offers two options for the time-series space: a contrastive 1D-CNN/Transformer trained locally on synthetic canonical windows `(100, 16)` at 50 Hz, or a pretrained time-series foundation encoder (Chronos/MOMENT class). Section 4.6 layer B uses the space for ANN recall over `motion_sensor_emb_canonical`. The `TSEmbedder.embed_windows` Protocol (`providers/base.py`) takes `(N, 100, 16)` windows and returns L2-normalised `(N, D)` float32 rows, with a zero row for a zero-variance window. The provider rule of section 9.2 requires a bake-off or ADR for a model choice. Local-first (section 2) applies: everything below ran on-device (MPS/CPU), `HF_HUB_OFFLINE=1`, no API.

The bake-off (task P2-S5, evaluator; raw data, scripts and per-query results under `data/reports/p2-s5/`, gitignored and regenerable with the commands in its `README.md`) was designed to be non-circular. Episodes are split: train 490 and val 210 (random 70/30 of the 700 `video-500` episodes, seed 20261128); test = `bench-small`, 200 episodes never used for fitting or selection (episode ids, `random_seed`s and `mjcf_sha256` are disjoint: `results/sanity.json`). Windows are the `sliding_2s` windows of `canonical_50hz` (8,616 train / 3,631 val / 3,499 test). Encoders are trained or fitted without labels. Relevance is used only for scoring:

- **R1** (same scenario): same ordered detected event signature (at least one event) AND same robot AND same task, other episode.
- **R2**: same episode `failure_mode` AND same event phase at the window centre, other episode.
- **XR** (cross-robot): same signature AND same task, other robot.

Metric: Recall@10 = hits in the top 10 divided by min(10, n_relevant); 95 % CIs are cluster bootstrap over query episodes. The orchestrator decision text is D-022 in `docs/plans/decisions.md`; this ADR records it with its evidence.

## Options considered

1. **Contrastive `cnn_gap` / `cnn_flat` (0.42 M parameters) and a patch Transformer (1.07 M), InfoNCE, trained locally on MPS.** 37-42 s per run; 20 validation configurations were swept, then 3 seeds of the best recipe per architecture on test.
2. **`amazon/chronos-t5-tiny@29d808298f1a62493e7b9a5e08529d0d930fa189` zero-shot**, own re-implementation of the `MeanScaleUniformBins` tokenizer, T5 encoder per channel (univariate, context 100, no forecasting head), mean-pooled; channels averaged (`chronos_mean`, 256 d) or concatenated and reduced by train-fit PCA to 256 (`chronos_pca`). Larger Chronos and MOMENT were not in the local cache and were not tested.
3. **Non-learned:** per-channel summary statistics (`summary`, 80 d), flatten (1,600 d) and flatten + PCA, SAX 3-gram TF-IDF, the repository's `MockTSEmbedder` (FFT features), a random projection (control).

## Decision

1. **`ts_embed` = per-channel summary statistics (option 3, `summary`): mean, std, min, max and slope of each of the 16 channels of the log-standardised `(100, 16)` window = 80 dimensions, with NO model weights.** All constants (normaliser and feature standardisation) are fitted on train episodes; there is no random state. The recipe is in the appendix.
2. **Dimensions: native 80.** Dimensions come from the provider config (CLAUDE.md section 4.1), so `dims: 80` needs no code change in the embedder. Zero-padding 80 to 256 is cosine-identical and is available if a 256-d column is ever needed (it costs only storage). The 256-d extension `summary_ext` is NOT used: it was worse on validation (R1 Recall@10 0.249 against 0.284).
3. **Provider convention:** `tier: local`, `provider: hf_local`, `model: robosearch-ts-summary`, `revision` = the first 40 lowercase hex characters of the sha256 of the canonical constants JSON artifact (the recipe's step 4; the 40-hex string satisfies the 7-40 lowercase hex validator of `ProviderTaskConfig`), `dims: 80`, and the artifact location in `extra.artifact` of the task config. `hf_local` is already allowed to serve `ts_embed` (`settings.PROVIDER_TASKS`), so no change to `settings.py` is needed. `robosearch train-ts` fits the constants and writes the artifact; the manifest `model@revision` of `motion_sensor_emb_canonical` is `robosearch-ts-summary@<that hash>`.
4. **`motion_sensor_emb_robot` stays null in Phase 2.** No same-embodiment encoder was evaluated and the annotate stage leaves the field `None` (the schema allows null).
5. **The learned encoder is a documented fallback only** (appendix). It is not implemented; adopt it only if the Phase 3 Tier-2 (judge) check shows that it helps.

## Consequences

- **No training and no model weights in Phase 2** for `ts_embed`. P2-08 reduces to: fit the constants from the train episodes of the lake, write the artifact with its hash, embed windows (56,614 windows/s on CPU with 2 threads, so about 4 s for 200,000 segments; derived from the measured rate). The learned recipe stays out of the critical path.
- **Provider rule (section 9.2):** `configs/providers.yaml` currently holds the mock row `ts_embed: {tier: mock, provider: mock, dims: 256}`; the target row is `{tier: local, provider: hf_local, model: robosearch-ts-summary, revision: <40 hex of the artifact hash>, dims: 80, extra: {artifact: <artifact location>}}`. The file is a single-writer hotspot and the orchestrator applies the row when the fitted artifact exists (this ADR does not edit it). **Re-index plan: rebuild from the lake.** No production index exists yet; invariant 12 forces a full re-embed and re-index (never a mix of spaces) whenever the constants change. The index manifest records `model@revision` and `dims` 80 for the field.
- **Coupling:** `segment.py` carries no fixed dimension for the vector (it comes from the provider config and the manifest), so no schema-version bump is required by this ADR. CLAUDE.md sections 4.1 (`motion_sensor_emb_canonical` dimension) and 4.4 (time-series bullet) are updated with it. Any test or fixture that assumes 256 for `motion_sensor_emb_canonical` must read the dimension from the config; mock-tier runs keep their own `dims`.
- **Implementation tasks:** P2-05f2 (dev-ml): weight-free `ts_embed` provider behind `hf_local` model id `robosearch-ts-summary`, loading the constants artifact from `extra.artifact`, plus factory wiring; contract tests (deterministic, L2-normalised, zero row for an all-constant window, never NaN). P2-08 (dev-pipeline): `pipeline/ts_encoder.py` and `robosearch train-ts` (fit, write artifact, print the 40-hex revision). L2 providers never import `pipeline/`, so the shared normaliser and feature code lives on the provider side or is duplicated under test (a parity test pins them); that placement is for the two tasks to settle, not a contract change.
- **This channel is a recall leg**, feeding RRF and the exact DTW reranker; it is not a final ranker. Absolute levels are modest (R1 Recall@10 0.299 against chance 0.011).

## Caveats (read before relying on the numbers)

1. **Possible flattery of the winner.** Relevance (R1, XR, R2) is defined by the event detector, which reads the same canonical channels. Max, min, slope and level statistics sit close to the detector's decision variables (peak force, slip velocity, hysteresis levels), so R1 may favour `summary`. R1, R2 and XR are Tier 1 style labels (section 4.6). No Tier 2 (judge) relevance exists yet; **re-check on the Phase 3 Tier-2 judge set before any ranking-quality claim**.
2. **Recall@50 and Recall@200 were not measured**, although the channel is used as a K=200 recall leg before RRF and DTW.
3. **One generator, 2 robots, 2 tasks, scripted controllers, one 70/30 split.** In-distribution; the bootstrap resamples query episodes, not splits or training seeds. Cross-robot transfer was tested only Franka to UR5e and back, and it works for every representation that is not SAX or Chronos-mean, so it is not a differentiator.
4. **The learned recipe's augmentations are not signature-invariant.** The recipe that was best on validation shifts the crop by up to 0.2 s, scales channels by up to 40 %, adds noise of 0.5 standard deviations and drops channels; these can move a window-edge event across the detector's thresholds. Weaker, safer augmentations scored clearly worse on validation (R1 0.19 at shift 5, gain 0.1, noise 0.05, channel dropout 0.1; 0.154 with channel dropout and gain removed). A supervised contrastive objective on detected events was deliberately not tried (it would train on the relevance definition: label leakage). About 20 configurations were tried and the sweep plateaued; a different objective could do better.
5. **Foundation encoders are represented by the smallest Chronos only.** Larger Chronos, Chronos-Bolt and MOMENT were not available locally. The CPU path of the learned CNN is slow (1,076-1,803 windows/s) and was not investigated; CPU/MPS agreement of the learned embeddings was not checked (MPS used for every reported number).
6. `summary_ext` was added after the first test run (chosen on validation to be worse) and is reported for transparency only. Sweep checkpoints other than the final seven were deleted; their JSON (arguments, hash, curve) remain.

## Measurements / evidence

Test = `bench-small` (200 episodes, 3,499 windows); queries R1 584 (164 episodes) / R2 572 (168) / XR 509 (163). Recall@10 mean [95 % cluster-bootstrap CI]. Commands from `data/reports/p2-s5/` (heavy steps under `scripts/heavy_lock.py`; full list in its `README.md`). Reference machine: Apple M5 Max, 18 cores, 128 GB, macOS 27, torch 2.15.0 (MPS). All values are from `results/*.json` and `results/tables_test.md`, run 2026-11-28.

| Option | Metric (test) | Value | Command | Date |
| :--- | :--- | :--- | :--- | :--- |
| summary (80 d) | R1 / R2 / XR Recall@10 | 0.299 [0.266,0.334] / 0.261 [0.212,0.317] / 0.257 [0.216,0.300] | `evaluate.py --split test --embedders summary,... --perturb` (via `run_final.sh`) | 2026-11-28 |
| summary (80 d) | R1 nDCG@10 / MRR | 0.294 [0.263,0.331] / 0.456 [0.413,0.504] | same | 2026-11-28 |
| CNN `cnn_gap`, 3 seeds | R1 / R2 / XR Recall@10 | 0.259, 0.257, 0.252 (mean 0.256, sd 0.003) / 0.275, 0.267, 0.263 / 0.252, 0.243, 0.238 | `run_final.sh` | 2026-11-28 |
| Transformer, 3 seeds | R1 / R2 / XR Recall@10 | 0.267, 0.253, 0.267 (mean 0.262, sd 0.008) / 0.268, 0.264, 0.270 / 0.245, 0.241, 0.241 | `run_final.sh` | 2026-11-28 |
| learned (seed average) minus summary | paired R1 Recall@10 | CNN -0.043 [-0.060,-0.027]; Transformer -0.037 [-0.054,-0.020] (each of the 6 runs alone: p <= 0.001) | `analyze.py --split test ... --best_baseline summary` | 2026-11-28 |
| learned minus summary | paired R2 / XR Recall@10 | CNN +0.008 [-0.007,+0.021] / -0.012 [-0.029,+0.004]; Transformer +0.006 [-0.010,+0.022] / -0.015 [-0.029,+0.000] (ties) | same | 2026-11-28 |
| learned minus summary | paired XR nDCG@10 | CNN -0.020 [-0.036,-0.005]; Transformer -0.019 [-0.034,-0.005] (significantly worse) | same | 2026-11-28 |
| learned minus flatten variants | paired R1 Recall@10 | CNN +0.044 (flat_cos), +0.025 (flat_pca32), +0.037 (flat_pca256); Transformer +0.050, +0.031, +0.043 (all CIs exclude 0) | same | 2026-11-28 |
| learned minus SAX TF-IDF / mock / chronos_pca | paired R1 Recall@10 | SAX CNN +0.113, Transformer +0.119 (significant); mock +0.022 [-0.007,+0.050] / +0.028 [0.000,+0.055] (not significant); chronos_pca +0.000 / +0.006 (tie) | same | 2026-11-28 |
| Chronos-T5-tiny + PCA256 | R1 / R2 / XR Recall@10 | 0.256 [0.226,0.290] / 0.271 [0.222,0.329] / 0.222 [0.191,0.258] | `evaluate.py --embedders chronos_pca` | 2026-11-28 |
| Chronos mean-pool (no fit) | R1 Recall@10 | 0.192 [0.167,0.220] | same | 2026-11-28 |
| flat_pca256 / flat_pca32 / flat_cos | R1 Recall@10 | 0.219 / 0.231 / 0.212 | same | 2026-11-28 |
| mock_fft (`MockTSEmbedder`) | R1 Recall@10 | 0.235 [0.205,0.265] | same | 2026-11-28 |
| SAX 3-gram TF-IDF | R1 Recall@10 | 0.143 [0.123,0.167] | same | 2026-11-28 |
| summary_ext (256 d, post-hoc) | R1 Recall@10 test / val | 0.265 [0.233,0.298] / 0.249 (summary val 0.284) | `evaluate.py --split test|val --embedders summary_ext` | 2026-11-28 |
| chance (random ranking) | R1 / R2 / XR Recall@10 | 0.011 / 0.041 / 0.032 | `common.per_query_metrics` | 2026-11-28 |
| cross-robot XR, Franka to UR5e / UR5e to Franka | Recall@10 | summary 0.239 / 0.283; CNN seed 0 0.233 / 0.280; flat_cos 0.204 / 0.278 | `analyze.py` | 2026-11-28 |
| robustness, R1 clean to noise 0.3 / shift +10 samples | Recall@10 | summary 0.299 to 0.286 / 0.268; CNN seed 0 0.259 to 0.256 / 0.240; mock_fft 0.235 to 0.113 (noise 0.3); Chronos-pca 0.256 to 0.096 (noise 0.1) and 0.047 (noise 0.3) | `evaluate.py --perturb` | 2026-11-28 |
| embedding throughput (3,499 windows, best of 3) | windows/s | summary 56,614 (CPU, 2 threads); CNN MPS 74,573, CPU 1,076-1,803; Transformer MPS 54,700, CPU 22,395-25,916; Chronos-pca MPS 364, CPU 56-81 (derived: Chronos is about 205x slower than the CNN on MPS and about 156x slower than summary on CPU) | `bench_speed.py --spec ... --device ...` | 2026-11-28 |
| training (MPS, 1,500 steps x 256) | seconds per run | CNN 36.5-36.8; Transformer 41.4-41.9 | `train.py --arch cnn_gap ...` | 2026-11-28 |
| parameters / checkpoint | count / bytes | CNN encoder 424,896 / 2.1 MB; Transformer 1,066,240 / 4.7 MB; Chronos encoder 4,196,736 (frozen) | `train.py` meta JSON | 2026-11-28 |
| determinism | seed-0 repeat | identical tensor hash `93859c63...` (same platform) | `run_final.sh` | 2026-11-28 |
| validation sweep (20 learned configs) | val R1 Recall@10 | weak augmentation 0.19 to strong augmentation 0.24-0.25 (plateau); summary 0.284 | `run_sweep_val*.sh` | 2026-11-28 |

## Follow-ups

- [ ] P2-05f2 (dev-ml): weight-free `ts_embed` provider (`hf_local`, model id `robosearch-ts-summary`) and factory wiring.
- [ ] P2-08 (dev-pipeline): `pipeline/ts_encoder.py` and `robosearch train-ts` (fit, artifact, revision hash) per the recipe below.
- [ ] Orchestrator: apply the `ts_embed` row of `configs/providers.yaml` once the artifact exists; rebuild the index from the lake.
- [ ] Phase 3: re-evaluate the channel on the Tier-2 (judge) set and measure Recall@50/200 as an RRF leg; if the learned space then helps, use the fallback recipe.
- [ ] Optional: a larger Chronos or MOMENT if cached later; a per-robot fit for `motion_sensor_emb_robot`.

## Related

- Tasks: P2-S5 (this bake-off), P2-05f2, P2-08
- Spec sections: CLAUDE.md 4.1, 4.3, 4.4 item 4, 4.5, 4.6 (label-leakage guard), 9.2
- Other ADRs: ADR-0003 (embedders; same provider and manifest conventions), ADR-0010 (recall contract); decision D-022 in `docs/plans/decisions.md`

## Appendix A: reproduction recipe for the chosen embedder (P2-08)

Reference implementation: `data/reports/p2-s5/models.py` (`SummaryStats`) and `common.py` (`Normalizer`); its 80-d output equals the test numbers above.

Windows: `sliding_2s` windows of `canonical_50hz`, `(100, 16)` float32 (the end-anchored tail window has 99 labelled rows and is right-aligned to 100 rows). Fit partition: train episodes only.

1. Normaliser constants per channel c (16 values each). `scale_c` = median of `|x|` over the rows with `|x| > 1e-9` across all train `canonical_50hz` rows (1.0 if there are none). `y = sign(x) * log1p(|x| / scale_c)`. `mean_c` and `std_c` are the mean and population standard deviation of `y` over the same rows (std floor 1e-6). `z = (y - mean_c) / std_c`.
2. Features of `z (100, 16)`, concatenated in this order, each of length 16 in channel order: `mean` over time, `std` (ddof 0), `min`, `max`, `slope = sum_t (t - 49.5) z_t / sum_t (t - 49.5)^2`.
3. Standardise the 80 features by their train mean and std (the std plus 1e-6), then L2-normalise. A window whose raw channels are ALL constant gives a zero row (never NaN).
4. Revision: sha256 of the canonical JSON (sorted keys; floats as the `repr` of float32 values converted to float64) of `{scale, mean, std, feat_mean, feat_std}`; `revision` = its first 40 lowercase hex characters. All constants come from the data; there is no random state.

## Appendix B: learned fallback recipe (NOT IMPLEMENTED; adopt only if the Phase 3 Tier-2 check shows it helps)

Test R1 Recall@10: CNN 0.256 (sd 0.003), Transformer 0.262 (sd 0.008) over 3 seeds. Verified against `ckpt/final_*.json`.

- **Input:** the same windows and normaliser (constants stored as checkpoint buffers).
- **Encoder `cnn_gap`** (424,896 parameters): 4 x [Conv1d(k=5, pad=2), GroupNorm(8), GELU], channels 16 to 64 (stride 1), 128 (stride 2), 128 (stride 2), 256 (stride 2), time 100, 100, 50, 25, 13; pooling = concat(mean, max over time) (512) then Linear(512, 256); the embedding is the L2-normalised output. Projection head (loss only): Linear(256, 256), GELU, Linear(256, 128), L2.
- **Encoder alternative, patch Transformer** (1,066,240 parameters): patch 5, Linear(80, 128) with learned position, 3 pre-LN layers, 4 heads, feed-forward 256, GELU, dropout 0.1, LayerNorm, flatten (20 x 128), Linear(2560, 256).
- **Loss:** symmetric NT-Xent (InfoNCE, SimCLR) over 2 views, temperature 0.2, batch 256 distinct train episodes per step (one random crop start per episode, so no same-episode negatives), 1,500 steps.
- **Optimiser:** AdamW, lr 1e-3, weight decay 1e-4, OneCycleLR (10 % warm-up, cosine), gradient clip 5.
- **Augmentations** (per view, independent; labels never used): crop-start shift of U{-10..10} samples (0.2 s, clamped to the episode); per-channel gain U(0.6, 1.4) on the RAW signal before normalisation; additive N(0, 0.5^2) in standardised units; channel dropout p 0.3 per channel, at most 5 channels (a dropped channel is set to its train mean, 0 after standardisation). These are not signature-invariant (caveat 4).
- **Seeds:** `torch.manual_seed(seed)`; sampling with `numpy.random.default_rng(1000 + seed)` (episode choice without replacement, start offsets, shifts, gains, noise and dropout masks drawn on the CPU in a fixed order); seeds 0, 1, 2.
- **Checkpoint hash:** sha256 over the `state_dict` tensors sorted by name, feeding `name`, `str(dtype)`, `str(tuple(shape))` and the contiguous little-endian bytes (`models.ckpt_hash`); the normaliser buffers are inside the state dict. CNN seed 0: `93859c63f9170816aaab88bd2f3b62ad6dfe8f1582f6cdfbc8f5ae5bdc7d5908` (a seed-0 re-run reproduced it exactly on the same platform); seed 1 `5ca58ad9ba90...`, seed 2 `d756e5293c1b...`; Transformer seeds 0, 1, 2: `b8748134ba7e...`, `ef488d20ce7b...`, `16d51b920e64...`. For a learned encoder the `revision` would be the first 40 hex of this hash (same validator rule).
- **Cost:** about 37 s (CNN) / 41-42 s (Transformer) on MPS per run; about 0.7 GB RSS and 1.1 GB MPS driver memory when embedding.
