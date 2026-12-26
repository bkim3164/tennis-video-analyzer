# Worklog

Daily development log for the tennis-video-analyzer project. Newest entries first. See PLAN.md for the full roadmap.

## Day 15 — 2026-12-25 — ExpertScorer + first real training results

The second network: same encoder, one logit, trained on THETIS's beginner/expert labels. Also the first day with numbers from a real preprocessed cache rather than synthetic tests.

- `models/stroke_classifier.py` — GRU encoder split out as `PoseBackbone`; `StrokeClassifier` behaves as before and its parameter names are unchanged, so older checkpoints still load
- `models/expert_scorer.py` — `ExpertScorer`, a single-logit head on that backbone. `from_classifier()` copies a trained StrokeClassifier's encoder; `score()` returns the raw, uncalibrated 0–100 score
- `training/loop.py` — an `Objective` (label, loss, decision rule) lets both networks share one training loop. Checkpoints now record the model type and seed, and loading the wrong kind raises a clear error
- `training/expert_metrics.py` — ROC AUC, balanced accuracy, per-player aggregation and a player-level bootstrap interval. Clips from one player share a label, so clip-level numbers alone overstate the evidence. NumPy only
- `training/expert_experiment.py` — `python -m tennis_analyzer.training.expert_experiment`. Compares pretrained backbone, from-scratch and logistic baseline over five player-level splits, retraining the StrokeClassifier per split so its backbone never sees test players. The kept arm is chosen on validation loss; its val/test logits are exported for Day 16's calibration
- `docs/expert_scorer.md` — results, what the score appears to be reading, and caveats
- 26 new tests, plus one fix: an existing check required a strictly positive baseline loss, which a perfect fit on toy data can break

Results (test clip AUC, mean ± sd over five splits): from scratch **0.828 ± 0.095**, pretrained backbone 0.821 ± 0.069, logistic baseline 0.821 ± 0.030. The scorer separates unseen experts from beginners but **does not beat the linear baseline**, and reusing the stroke backbone does not help. Mean pose without any motion already reaches 0.792, so much of the signal is posture.

Decisions: from-scratch arm kept (lowest mean validation loss). The checkpoint is not committed: the cache was built with the `full` pose model, while the pipeline defaults to `lite`, so it should be retrained on a matching cache first. Handedness detection also needs a look before trusting scores: it calls 67% of clips left-handed and disagrees between clips for 50 of 55 players. The `docs/evaluation.md` results are still pending; the Day 11–13 experiments have not been run on this cache.

The code and results were drafted in an earlier session and found uncommitted; today reviewed them and reran the full experiment and the reduced-input probe, which matched the documented figures to three decimals. The cache and run outputs are in `.scratch_preview/day15_data.tar` (gitignored). 320 passed / 3 skipped (pose-model download) with torch on Python 3.11; ruff clean.

Commits: `ae2650f` feat (model + loop), `536c626` feat (metrics + experiment), `26f3be2` test, plus docs commit.

## Day 14 — 2026-12-25 — Evaluation report + Week-2 milestone check

The "write it up honestly" day: one generated document that collects every Week-2 experiment, picks the final model without peeking at test, and states the >85% milestone with its uncertainty.

- `training/report.py` — `python -m tennis_analyzer.training.report`. Reads whatever of the Day 11–13 outputs exist under `runs/` (baseline vs. BiGRU, augmentation arms, error analysis, sweep) and renders `docs/evaluation.md`: a **results table** for every model trained so far with **95% Wilson intervals** on test accuracy (binomial over test clips — a few hundred clips give an interval several points wide, so a bare "86%" overstates certainty), the **final-model choice by validation accuracy only** (ties → simpler, earlier model; the logistic baseline is a control and never selected), and a **milestone verdict** reported for both the point estimate and the CI lower bound (exactly 85% counts as not met — the target is strict). Figures: learning curves from persisted per-epoch histories, a test-accuracy comparison with CI error bars, and a row-normalized confusion matrix from Day 13's `analysis.json`, written to `docs/figures/` and linked relative to the report. Missing experiments render as "pending" sections with the exact command that produces them, so the report always builds and shows what still needs running. Torch-free; matplotlib imported lazily
- `training/experiment.py` / `augmentation_experiment.py` — per-epoch train/val histories are now persisted in `metrics.json`, so the curves come from the experiment outputs directly instead of parsing TensorBoard event files
- `training/__init__.py` — every export now resolves lazily (PEP 562 name → submodule map). The old eager re-exports made `python -m tennis_analyzer.training.report` (and `.sweep`, `.error_analysis`) trip runpy's "found in sys.modules" RuntimeWarning; with nothing imported at package import time each entry point runs as a clean `__main__`. Side benefit: the `training` package itself now imports without torch
- `docs/evaluation.md` — committed in its current state: setup, split/selection/uncertainty methodology, limitations (lab-to-court domain gap, small test set, single seed, four classes) and the reproduce commands. Results sections read **PENDING** until the real runs exist
- 40 new tests (34 report, 6 package): Wilson interval against a hand-computed value and at 0%/100%, narrowing with n, invalid inputs rejected; corrupt JSON fails loudly; val-not-test selection, tie-breaking, baseline exclusion; verdict edge cases; every section rendered with full inputs, pending sections with none; figures written and linked only for present inputs; CLI verdict output; lazy exports resolve without torch, nothing imported eagerly, and the report entry point runs under `-W error::RuntimeWarning`

Decisions: the milestone is **not** claimed — no trained model exists yet because the preprocessed THETIS cache and torch aren't available in this sandbox, and the report says so rather than showing placeholder numbers. To close it on your machine: download → preprocess → `experiment` → `augmentation_experiment` → `error_analysis` → `sweep` → `report`, then commit the regenerated `docs/evaluation.md` + `docs/figures/`. The report module and the history persistence were drafted and committed by an interrupted earlier session (`d650e9b`, `1969297`); today reviewed them, committed the untracked tests, fixed the entry-point warning, and finished the day. A synthetic-data preview folder from that session (`.scratch_preview/`) is now gitignored so its fake numbers can never be committed. Sync-layer issue again: a stale `.git/HEAD.lock` was moved into `.git/stale-locks/`. 257 passed / 14 skipped (torch + pose-model download) locally; ruff clean.

Commits: `d650e9b` feat (histories), `1969297` feat (report), `9caf559` test, `d6958ec` fix, plus docs commit.

## Day 13 — 2026-12-17 — Error analysis + val-selected tuning sweep

The "where is it wrong, and why" day — tooling that turns a checkpoint into the artifacts that drive the next iteration, plus a small, honest tuning loop.

- `training/error_analysis.py` — `python -m tennis_analyzer.training.error_analysis`. Collects per-clip softmax predictions on val/test (same seed → same player-level folds the checkpoint was trained against), then: **confusion matrix** (rows = truth), **per-class precision/recall/F1 + macro F1** (zero-denominator → 0.0, never NaN), **top confusions**, and **accuracy by actor and by skill group** (the leakage check — a bimodal per-actor profile means the model keyed on people, not technique). Errors are ranked by **margin** (p(predicted) − p(true)), so confidently-wrong clips surface ahead of coin flips; `misclassified_<fold>.csv` lists them worst-first with the source `.avi` path — "watch the misclassified clips" is now opening the top rows. Writes `runs/day13_error_analysis/{analysis.json,report.md}`; Day 14's report reads these. All metric math is NumPy, importable without torch
- `data/thetis.py` — `clip_path()`, the inverse of `parse_clip_name`: clip id → `.avi` inside the THETIS checkout
- `training/sweep.py` — `python -m tennis_analyzer.training.sweep`. Grid lives in the YAML (`sweep:` — hidden 64/128 × dropout 0.3/0.5 × lr 1e-3/3e-4 = 8 trials); every trial is scored on **validation only**, the winner is evaluated on test **exactly once**, and the selection rule (val acc, then val loss) is fixed in code. Guard refuses grids above 12 trials. Applies the Day 12 augmentation recipe to the train fold by default (`--no-augment` to sweep the plain model) with a fresh, identically seeded `Augmenter` per trial, so trials differ only in their hyperparameters. Winner copied to `models/stroke_classifier_tuned.pt`
- `notebooks/02_error_analysis.ipynb` — confusion matrix (counts + row-normalized), class metrics, top misclassified clips, wrist-trajectory overlay of the worst errors vs. their true/predicted class means, confidence separation (right vs. wrong), per-actor bar chart, sweep table, and a Takeaways section to fill in after the real run
- 41 new tests (26 error-analysis, 15 sweep): margin semantics, confusion-matrix orientation, P/R/F1 on a hand-computed matrix, never-predicted class → 0 not NaN, worst-first CSV ordering, JSON-serializable summaries, grid validation (typo'd / scalar / empty params rejected), deterministic cartesian order, optional augmentation section, plus torch-gated end-to-end runs (val-only selection, test touched once, bit-exact augmented reruns)

Decisions: tiny grid on purpose — at a few hundred training clips a big search just overfits val. Most of this code was drafted in an interrupted earlier session and found uncommitted in the working tree; reviewed, extended (augmentation in the sweep), and committed today. Torch tests skip in this sandbox (CPU torch wheel unavailable) and run in CI. The real analysis still needs the preprocessed cache: download → preprocess → augmentation experiment → `error_analysis` → `sweep`, then fill in the notebook's Takeaways. Sync-layer issue again: `.git/` refuses unlinks, so stale `index.lock`/`HEAD.lock` files were moved into `.git/stale-locks/` (safe to delete).

Commits: `ef49b89` feat (error analysis), `273acce` feat (sweep), `e794ae7` test, plus docs commit.

## Day 12 — 2026-08-10 — Training-time augmentation + retrain comparison

Augmentation as regularization, with each transform tied to a real nuisance factor of the pipeline rather than augmenting for augmentation's sake.

- `data/augment.py` — three plain-NumPy transforms on `(60, 33, 3)` windows: **temporal jitter** (uniform ±4-frame shift with edge-frame replication — exactly what a slightly-offset segmentation window would contain; the classifier can't rely on contact sitting at frame 30), **horizontal mirroring** (reuses normalization's `MIRROR_PERMUTATION`; normalization canonicalizes to right-handed, but handedness *detection* can miss on low-visibility clips, so mirrored samples buy robustness to a missed canonicalization), and **keypoint noise** (Gaussian x/y in torso units, sd 0.02 ≈ 2% of torso length, gated by `visibility > 0` so padding frames stay exactly zero and confidences are never perturbed). `AugmentConfig` loads from a new `augmentation:` YAML section with the same unknown-key rejection as the other sections, plus range validation at construction
- `data/dataset.py` — `StrokeWindowDataset` takes an optional `Augmenter` applied per `__getitem__` (fresh variation every epoch, not a fixed enlarged dataset); `make_datasets` attaches it to the **train fold only**. NaN cleaning now happens before augmentation so the visibility gate sees canonical padding
- `training/augmentation_experiment.py` — the Day 12 entry point: `python -m tennis_analyzer.training.augmentation_experiment`. Trains plain and augmented BiGRUs on identical player-level folds (same seed end to end; the Augmenter owns a private RNG seeded from the training seed, so both arms are reproducible from the config alone), evaluates both best-val checkpoints on unaugmented val/test, writes `runs/day12_augmentation/metrics.json` + a Markdown table with the headline test-accuracy delta. Checkpoints: `models/stroke_classifier.pt` (plain, same path as Day 11) and `models/stroke_classifier_aug.pt`
- 27 new tests: 20 torch-free (jitter shift/edge/identity/validation semantics, noise gating + empirical sd, mirror wrist-swap, Augmenter determinism per seed, config round-trip from the repo YAML, out-of-range rejection) and 7 torch-gated (train-only augmentation, label preservation, fresh draws per epoch, the two-arm experiment end-to-end, bit-exact plain-arm reproducibility)

Decisions: augmentation happens at `__getitem__` time so effective dataset size scales with epochs for free; mirror kept at p=0.5 despite canonicalization because its role is robustness to detection misses (worth watching in Day 13's error analysis — if mirrored-looking confusions appear, drop it per-class). As with Days 9–11, torch tests skip in this sandbox and run in CI; the *real* retrain comparison still needs the preprocessed cache — on your machine: download → preprocess → `python -m tennis_analyzer.training.augmentation_experiment`. Also cleared another stale `.git/index.lock` from the synced-folder layer.

Commits: `997fc1a` feat (transforms), `a7e99dc` feat (dataset + experiment), `73a05c0` test, plus docs commit.

## Day 11 — 2026-08-10 — Experiment runner + logistic baseline

The first-real-training-run day, built as a controlled comparison so the BiGRU has to prove it earns its parameters.

- `training/baseline.py` — multinomial logistic regression in ~50 lines of plain NumPy (no scikit-learn dependency): flattened `(60, 99)` windows → 5,940 standardized features → softmax. Deliberately mirrors the neural loop where fairness demands it — same cross-entropy objective, L2 excluding bias (torch's `weight_decay` convention), early stopping on val loss with best-weights restore. Zero-init + full-batch GD makes every fit bit-for-bit reproducible with no RNG; standardization stats come from the training fold only (no leakage)
- `training/experiment.py` — the Day 11 entry point: `python -m tennis_analyzer.training.experiment`. Trains both models on *identical* player-level folds (fold seed = training seed, so reruns reproduce the exact actor assignment), evaluates the best-val checkpoint (not last-epoch) on held-out test actors, writes `runs/day11_baseline_vs_bigru/metrics.json` (Day 14's report reads this) and prints a Markdown comparison table
- `training/__init__.py` — torch symbols now re-exported lazily (PEP 562) so the NumPy baseline imports cleanly in torch-free environments; `from tennis_analyzer.training import train` unchanged
- 16 new tests: softmax stability at ±1e4 logits, zero-probability CE, blob convergence >95%, bit-exact determinism, constant-feature (never-detected landmark) NaN safety, early-stop and best-restore semantics, config round-trip from the repo YAML; experiment tests drive the full runner end-to-end on a synthetic separable cache through the real `write_index` path

Decisions: baseline in NumPy rather than sklearn keeps requirements untouched and the control model runnable in any environment (150 passed / 8 torch-skipped locally). The *actual* THETIS training run still needs the preprocessed cache (Day 6 deferral) + torch — on your machine: download → preprocess → `python -m tennis_analyzer.training.experiment`. Also cleared a stale `.git/index.lock` left by the synced-folder layer.

Commits: `75c92ac` feat (baseline), `c92e634` feat (experiment), `6f4743f` test, plus docs commit.

## Days 9–10 — 2026-07-27 — StrokeClassifier + training loop

The neural net and the machinery to train it.

- `models/stroke_classifier.py` — 2-layer BiGRU (128 hidden/direction) over `(60, 99)` windows → LayerNorm → dropout → linear head. ~0.5M params, CPU-trainable by design. Bidirectional because stroke identity is often clearest *after* contact (follow-through separates flat forehands from slices). `embed()` exposes the pooled backbone output separately from the head — Day 15's ExpertScorer reuses it with a binary head
- `configs/stroke_classifier.yaml` — model + training sections; both loaders reject unknown keys so a typo'd hyperparameter fails loudly instead of silently defaulting
- `training/loop.py` — Adam + cross-entropy with the pieces that matter at this dataset size: early stopping on val loss (patience 10; with ~500 windows a BiGRU memorizes fast), best-checkpoint saving (weights + config + metrics in one `.pt`, `weights_only=True` on load), optional TensorBoard scalars under `runs/`, full RNG seeding. `python -m tennis_analyzer.training.loop` is the Day 11 entry point
- 13 tests: forward/embed shapes (both directions), gradient flow to every parameter, laptop-sized param budget, eval determinism, config round-trips from the repo YAML, and the loop proven on a tiny separable synthetic dataset — learns to >90% val accuracy in 15 CPU epochs, early-stops with lr=0, checkpoint restores bit-identical outputs

Decisions: torch code can't execute in this sandbox (torch install blocked), so these tests skip locally and run in CI — treat the next CI run as the real verdict; smoke tests updated to skip torch-requiring subpackages likewise.

Commits: `fefebd4` feat (model), `3333ff3` feat (training), `9890559` test, plus docs commit.

## Day 8 — 2026-07-27 — Dataset + player-level splits

Week 2 begins: the bridge from cached `.npz` windows to PyTorch.

- `data/splits.py` — `player_level_split`: every actor lands in exactly one of train/val/test (each subject repeats each stroke 2–4×; clip-level splits would let models recognize *people*, not *technique* — this is the no-subject-leakage guarantee the README will call out). Stratified by skill group so all folds keep both beginners and experts (needed for ExpertScorer labels); cumulative-rounding allocation so fold sizes always sum exactly; deterministic per seed
- `data/dataset.py` — `StrokeWindowDataset`: lazy npz loads, items are `(60, 99)` float32 flattened windows plus both label heads (`stroke` class index, `expert` 0/1). NaNs → 0.0 at load time (GRUs can't eat NaN; visibility is already 0 wherever coords are missing, so padding stays distinguishable). `make_datasets` computes the split over actors actually present, so partial caches still yield valid folds
- 24 tests: split invariants (partition, determinism, stratification, partial/duplicate actor sets, bad fractions), dataset shapes/dtypes/label mapping/NaN handling/actor filtering/DataLoader collation, fold disjointness end-to-end

Also fixed CI: the Actions run had gone red on notebook linting — current ruff lints `.ipynb` by default (`zip` without `strict=`, docstring rules). Fixed the notebook, exempted `notebooks/*` from docstring rules, bumped local ruff to match CI (`5784773`).

Decisions: torch-dependent tests use `pytest.importorskip` so environments without torch (this sandbox) skip them while CI runs them; label space fixed to `V1_CLASSES` tuple order.

Commits: `a3bf054` feat (splits), `dda6837` feat (dataset), `79c4e7b` test, plus docs commit.

## Day 7 — 2026-07-27 — EDA notebook

Added `notebooks/01_thetis_eda.ipynb`, the Week-1 milestone check on the cache:

- Class balance per skill group (catches preprocessing failures skewing the labels)
- Source sequence lengths vs. the 60-frame window (how many clips need padding)
- Normalization provenance: torso-scale distribution, detected-handedness counts, swing-peak positions
- Landmark visibility coverage over a 200-clip sample (Kinect-era 640×480 — expect feet/hands to be the weak spots)
- The ExpertScorer's existence proof: mean ± sd wrist-speed profiles and overlaid wrist trajectories, experts vs. beginners, for forehand and backhand
- Ends with a takeaways cell to fill in after the real run

Added matplotlib + jupyter to requirements-dev.

Deferred: executing the notebook — it needs the preprocessed cache (see Day 6 deferral). It fails fast with a clear message if the cache is missing. **Week-1 milestone is code-complete but not yet data-verified**; run download → preprocess → this notebook to close it out.

Commits: `a018c8b` feat, plus docs commit.

## Day 6 — 2026-07-27 — THETIS download + preprocessing cache

Built the `data/` package: dataset in, cached model-ready sequences out.

- `data/thetis.py` — the dataset's layout as code: 12-class `StrokeClass` enum, verified subdir/filename-token maps, `parse_clip_name` (`p10_foreflat_s2.avi` → actor/class/repetition), and the beginner/expert rule (p1–31 vs p32–55) as a `ThetisClip.is_expert` property. `V1_CLASSES` = forehand, backhand, backhand-2h, serve
- `data/download.py` — downloader built on **git partial clone + sparse checkout** rather than scraping raw URLs: `--filter=blob:none` fetches the 8k-entry tree in seconds, sparse patterns then materialize only the v1 class dirs (~660 clips ≈ 1.2 GB of the full 3.7 GB). Resumable, integrity-checked, no API rate limits; `--all-classes` widens the checkout in place. CLI: `python -m tennis_analyzer.data.download`
- `data/preprocess.py` — `build_cache` runs load@30fps → pose → normalize → 60-frame window per clip and writes `data/cache/<clip_id>.npz` (keypoints + labels + normalization provenance) plus an `index.csv`. Window centers on argmax of smoothed wrist speed — THETIS clips contain exactly one stroke, so no peak thresholding needed (falls back to clip midpoint if the wrist is never tracked). Incremental with atomic writes; failures counted, not fatal. CLI: `python -m tennis_analyzer.data.preprocess`
- 23 tests: parser against real filenames from the repo tree (incl. the p31/p32 skill boundary), the downloader against a *local fixture git repo* (exercises actual sparse-checkout semantics, no network), cache build end-to-end with synthetic AVIs + injected fake estimator, skip/failure counting, index rebuild

Decisions: `StrokeClass(str, Enum)` with a UP042 noqa instead of 3.11's StrEnum so 3.10 environments (like this sandbox) can run the suite; estimator injected via a `Protocol` so preprocessing is testable without MediaPipe inference; index.csv always rebuilt from the npz files on disk, never appended.

Deferred: the actual dataset download + full preprocessing run — needs ~1.2 GB and MediaPipe model access, neither available in this sandbox. On your machine: `python -m tennis_analyzer.data.download && python -m tennis_analyzer.data.preprocess` (the pose pass over ~660 clips is a be-patient-once job; both commands resume if interrupted).

Commits: `6c50c0c` feat (layout+downloader), `f676da7` feat (preprocess), `1f0612d` test, plus docs commit.

## Day 5 — 2026-07-27 — Stroke segmentation from wrist kinematics

Built `segmentation/strokes.py`: normalized sequence in → detected stroke windows out.

- `wrist_speed` — central-difference speed of the (canonical right) wrist in torso-lengths/second; the unit normalization bought us, so one speed threshold works for every video. NaN detections poison only the speeds whose stencil reads them
- `smooth_speed` — NaN-aware centered moving average (5 frames ≈ 167 ms) implemented with `sliding_window_view` + manual finite-count mean, so isolated missed detections don't punch holes in the signal
- `find_stroke_peaks` — local maxima above `max(2.0 torso/s absolute floor, 0.5 × clip max)`; the floor rejects idle clips outright, the relative bar suppresses secondary wobbles. Peaks closer than 0.8 s merge via greedy non-maximum suppression (strongest wins)
- `extract_window` / `segment_strokes` / `extract_stroke_windows` — fixed `(60, 33, 3)` windows centered on each peak; windows *shift* at clip edges instead of padding (real frames beat synthetic), and sub-60-frame clips pad with the estimator's NaN/zero-visibility convention
- 25 tests with exact synthetic ground truth: constant-velocity speed recovery, NaN stencil behavior, separation merging, threshold logic, edge shifting, end-to-end detection within ±3 frames of planted strokes

Decisions: plain-NumPy peak detection (no SciPy for one argrelmax); windows are 2 s at 30 fps per the model input contract; `StrokeSegment` carries `peak_speed` for later confidence/debug UI.

Deferred: validation on a real pro clip (plan calls for it) — needs footage plus the pose model; runs as part of Day 21's in-the-wild pass.

Commits: `77f4568` feat, `3f099ec` test, plus docs commit.

## Day 4 — 2026-07-27 — Keypoint normalization

Built `pose/normalize.py`, the step that makes sequences comparable across videos — the math for each transform is documented in the module docstring:

- **Aspect correction** — estimator x/y are normalized by frame width/height separately, distorting proportions on 16:9 video; `x *= width/height` puts both axes in the same unit
- **Hip centering** — subtract the per-frame hip midpoint: translation invariance regardless of court position or camera pan
- **Torso-length scaling** — divide by one *clip-level* scale (median hip→shoulder distance over confidently-visible frames, visibility ≥ 0.5) rather than per-frame: torso length is anatomically constant, so per-frame division would only inject pose jitter
- **Handedness canonicalization** — `detect_dominant_hand` infers the racket hand from cumulative wrist travel (the racket wrist sweeps far more); left-handers get mirrored (negate x + swap all LEFT_*/RIGHT_* landmarks via `MIRROR_PERMUTATION`, derived programmatically from `Landmark` names so it can't drift out of sync)
- `NormalizedSequence` dataclass carries provenance (scale, dominant hand, whether mirrored); NaN frames propagate untouched, visibility passes through
- 24 tests on a synthetic stick figure with known anatomy: exact translation/scale invariance, mirror involution, lefty-vs-righty canonical equality, outlier/low-visibility robustness for the scale estimate

Decisions: clip-level median scale over per-frame (jitter); mirroring about x=0 is safe because any mirror axis differs only by a translation that hip-centering removes; handedness detected on aspect-corrected coords so horizontal and vertical wrist travel weigh equally.

Note: this day's session was interrupted mid-run last week by a stale `.git/index.lock`; work resumed and committed today.

Commits: `edb75c7` feat, `a9eefac` test, plus docs commit.

## Day 3 — 2026-07-20 — MediaPipe pose estimation + skeleton overlay

Wired the "vision" stage of the pipeline:

- `pose/landmarks.py` — the 33-landmark BlazePose topology as a MediaPipe-free constants module (`Landmark` enum + `SKELETON_CONNECTIONS`), so drawing and future joint-angle code never import MediaPipe
- `pose/estimator.py` — `PoseEstimator` wrapping the MediaPipe **Tasks** `PoseLandmarker` in VIDEO mode (temporal tracking between frames); output is `(T, 33, 3)` float32 of `(x, y, visibility)`, with undetected frames as `(NaN, NaN, 0.0)` so downstream code masks them explicitly
- `ensure_model()` — lazy download of the ~5 MB `pose_landmarker_lite.task` asset into `~/.cache/tennis-analyzer` (override via `$TENNIS_ANALYZER_CACHE`), pinned to a fixed model version
- `video/annotate.py` — pure-rendering skeleton overlay (`draw_skeleton`, `annotate_frames`), `write_video`, and an end-to-end `annotate_video(in, out)` convenience chaining load → pose → draw → write
- 23 tests: landmark topology invariants (contiguity, left/right symmetry), drawing behavior (visibility threshold, no-detection no-op, out-of-frame clipping), video write round-trip; estimator inference tests auto-skip where the model can't be downloaded and run in CI

Decisions: Tasks API over the legacy `mp.solutions.pose` (removed from MediaPipe ≥0.10.30-era wheels, so pinning old MediaPipe would be a dead end); `num_poses=1` since v1 targets single-player practice clips; model asset cached outside the repo rather than committed.

Deferred: saving an annotated demo clip of a real pro stroke — needs real footage and the model download, both unavailable in this environment. One-liner once local: `python -c "from tennis_analyzer.video import annotate_video; annotate_video('clip.mp4', 'annotated.mp4')"`.

Commits: `68b914c` feat (estimator), `595d198` feat (overlay), `886637b` test, plus docs commit.

## Day 2 — 2026-07-19 — Video I/O module

Built `src/tennis_analyzer/video/io.py`, the first pipeline stage:

- `probe_video` — metadata (fps, frame count, dimensions) with FPS sanitization against broken containers (0/NaN/absurd values → 30 fps fallback) and a decode-one-frame fallback when headers omit dimensions
- `iter_frames` / `load_frames` — streaming and in-memory frame extraction as BGR uint8 arrays, with `max_frames` cap to guard memory on long clips
- `resample_indices` — pure nearest-neighbor index selection that resamples any clip to `TARGET_FPS=30`, kept video-free so it's trivially unit-testable
- `VideoMetadata` dataclass with `duration_s` / `is_portrait` helpers; `VideoReadError` for clear failure modes
- 19 tests on synthetic `cv2.VideoWriter` clips: portrait video, MJPG/.avi odd-codec case, corrupt files, resampling duration and bounds invariants — no fixture files needed

Decisions: fixed 30 fps as the canonical rate for all downstream keypoint sequences; resampling is index selection (dup/drop) rather than interpolation, which is correct for pose extraction and keeps frames unmodified.

Commits: `b2b3063` feat, `3d3494e` test, plus docs commit.

Note: this day's code was found staged-but-uncommitted from an interrupted earlier session (along with stale `.git` lock files, now cleaned); verified with ruff + pytest before committing.

## Day 1 — 2026-07-13 — Repo scaffolding

Set up the project foundation:

- `src/tennis_analyzer/` package skeleton with subpackages for each pipeline stage: `video`, `pose`, `segmentation`, `data`, `models`, `training`, `feedback`
- CLI entry point (`tennis-analyzer analyze <video>`) with argument validation; pipeline wiring lands Day 20
- Tooling: `pyproject.toml` (ruff with Google-style docstring enforcement, pytest config, console script), `requirements.txt` / `requirements-dev.txt` split
- 11 smoke tests covering package imports and CLI behavior
- GitHub Actions CI: ruff check, format check, and pytest on Python 3.11
- Hygiene: `.gitignore` (data/, .env, caches), `.env.example` template

Decisions: numpy pinned `<2.0` for MediaPipe binary compatibility; tests exempt from docstring lint rules.

Commits: `b4c3d31` chore, `9090fab` feat, `205a7af` test, `087e658` ci.
