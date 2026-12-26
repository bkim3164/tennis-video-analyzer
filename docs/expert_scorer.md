# ExpertScorer: first training results

A BiGRU with one logit, trained on THETIS's beginner/expert labels. `sigmoid(logit) × 100` is the raw technique score. Reproduce with `python -m tennis_analyzer.training.expert_experiment`.

**Short version:** the model separates experts from beginners it has never seen (clip AUC about 0.83), but it does not beat logistic regression, and much of the signal is in average posture rather than motion. Treat it as a working first version, not a validated technique score.

## Results

Test metrics, mean ± sd over five player-level splits (seeds 42–46), each with 39 train / 7 validation / 9 test players.

| model | clip AUC | clip balanced acc | player AUC | player acc |
|---|---|---|---|---|
| logistic baseline | 0.821 ± 0.030 | 0.759 ± 0.016 | 0.990 ± 0.020 | 0.867 ± 0.083 |
| ExpertScorer, from scratch | 0.828 ± 0.095 | 0.781 ± 0.085 | 0.920 ± 0.068 | 0.867 ± 0.130 |
| ExpertScorer, StrokeClassifier backbone | 0.821 ± 0.069 | 0.760 ± 0.086 | 0.920 ± 0.075 | 0.844 ± 0.089 |

Player metrics use each player's mean logit. The from-scratch arm is kept because it has the lowest mean validation loss. Its seed-42 checkpoint scores a test AUC of 0.878, with a 95% player-bootstrap interval of 0.70–0.99.

- **The network does not beat the linear baseline.** The clip-AUC gap is far smaller than the spread between splits, and the baseline is steadier. With 39 training players, the limit is the number of people, not model capacity.
- **Reusing the stroke backbone does not help.** Recognizing a stroke and judging its quality seem to need different features.
- **One split says little.** The kept arm's test AUC ranges from 0.69 to 0.94 depending on who is held out.

The StrokeClassifier backbones trained along the way reach 87–98% stroke accuracy on held-out players (mean 92%).

## What the score is reading

A one-off probe (not part of the experiment command) refitted the logistic baseline on reduced inputs, using the same five splits:

| input | clip AUC |
|---|---|
| full window | 0.821 ± 0.030 |
| mean pose only, no motion | 0.792 ± 0.032 |
| x/y motion only, mean pose removed | 0.746 ± 0.090 |
| visibility channel only | 0.710 ± 0.077 |

Average pose alone recovers most of the performance. Some of that is legitimate (stance, knee bend), but it can also reflect build or camera position. Visibility alone scoring 0.71 is a warning sign, because tracking confidence is not technique. Motion does carry signal by itself.

## Caveats

- **Pose model.** These numbers use the `full` pose model bundled with MediaPipe 0.10.18, through its legacy API. The pipeline's default is `pose_landmarker_lite`. Rebuild the cache with the default and retrain before using a checkpoint in the app.
- **Handedness detection is unreliable on this data.** It labels 67% of clips left-handed and often disagrees between clips of the same player, so mirroring is applied inconsistently. This affects every model trained on the cache.
- **Raw scores are uncalibrated**, and binary labels cannot rank players within a group.
- **All data:** 660 clips, 55 players, four strokes; every clip was preprocessed successfully.
