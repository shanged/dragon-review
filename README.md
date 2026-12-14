# Dragon Review

CS 441 proof of concept for retrospective League of Legends analysis. From
pre-spawn team state, models predict whether Blue, Red or Neither captures a
non-Elder dragon within 120 seconds of its inferred spawn. The desktop viewer
shows player positions, all ten champions, inputs, probabilities, explanations,
actual outcomes and saved model comparisons. It runs offline on cached data.

## Data download and setup

**[Download the data from Google Drive](https://drive.google.com/drive/folders/1aHfdr4gtusT0WLCqWeAaHFNgn9YdIP0C)**

The data is distributed separately because it is approximately 2.42 GB. Download
the complete data folder and place its `data` directory directly in the repository
root, alongside `dragon_control`, `configs` and `artifacts`:

```text
DragonReview/
  README.md
  dragon_control/
  configs/
  artifacts/
  data/                     <- copy this from the Drive download
    raw/
    processed/
    manifests/
    holdout-december-v1/
```

Keep the filenames/subfolders unchanged. `/data/` is intentionally ignored by
Git. No Riot API key, Riot login, fresh collection or model training is needed
to run the demo. Installing Python dependencies requires internet.

## Run (Windows, Python 3.12)

Open PowerShell in the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m dragon_control.desktop
```

After setup you can also double-click `Launch Dragon Review.cmd`. PowerShell
environment activation is unnecessary. Use the pinned dependencies: the fitted
models require scikit-learn 1.9.1. Tkinter is part of standard Windows Python.
Other operating systems use `.venv/bin/python` and need Tkinter installed;
cached Windows font loading falls back to platform fonts where unsupported.

## Using the demo

Select a game, saved model and dragon opportunity. The default view contains
the released final-test games. Tabs provide positions/prediction, team comparison,
feature explanations, recorded inputs and overall model results. Blue and Red
are teams; Neither means no eligible capture during the 120-second window.
Probabilities are uncalibrated. The input list is read-only; hiding a map layer
does not change predictions. Filtering games does not change aggregate scores.
Source account tier is sampling provenance, not historical average lobby rank.

## Data, models and evaluation

- Population: NA ranked solo/duo, queue 420, map 11. Sixty public seed accounts
  were sampled, six per tier. This is an activity-screened convenience sample.
- Active development data: 1,065 usable games / 4,060 opportunities, split by
  chronological whole match into 798 training games / 3,028 opportunities and
  267 validation games / 1,032 opportunities. Preprocessing fits on training only.
- Final collection used a fixed December 5 00:00–December 7 00:00 UTC, 2026
  window, up to ten histories per seed, round-robin deduplication and a 250-pair
  target. Histories exhausted: 143 complete downloads plus two collection-time
  exclusions; processing yielded 138 eligible games / 524 opportunities.
- The frozen model protocol records the exact schemas, parameter searches,
  validation selection rule and environment. Seven fitted models are included:
  majority, two KNN, two logistic regression and two random forest models.
  Gold lead is the additional rule baseline. `model_04`, logistic regression
  with 42 inputs, was selected on validation before final evaluation.
- Selected model: 66.7% validation balanced accuracy; 67.5% final-test balanced
  accuracy, 63.4% ordinary accuracy and approximately 0.6333 macro F1.
- Original selected-minus-gold balanced-accuracy difference: 24.165 percentage
  points; 95% paired whole-match bootstrap interval [19.819, 28.397] points,
  2,000 draws. This does not establish superiority over every learned alternative.

Labels use inferred first spawn at 5:00 and subsequent elemental respawns five
minutes after capture, with soul/Elder handling. The snapshot is the latest
eligible frame at/before spawn, at most 60 seconds old; event features use only
strictly earlier events. The 42 inputs summarize economy, context, positioning,
availability and identified Smite-user XP/level with identity masks. No observed
Smite damage/cooldown or confirmed-steal labels are claimed. Complete feature
names are in the saved model protocol and visible in the UI.

Raw `match.json` and `timeline.json` files support reprocessing. Processed rows
include match ID, spawn/snapshot/game-start times, snapshot age, patch, feature
values/groups, baseline gold difference, label and raw-source fingerprint.
Audits record exclusions and incomplete follow-up. Raw caches include older or
excluded records so the original filtering can be reproduced. Not every raw
game is a training example. Public seed identifiers are not login credentials.

### Limitations

Every first-dragon final-test prediction was Neither. Much of the pooled gain
reflects game-stage composition and non-capture recall; it is not uniform
tactical discrimination. Source tiers overlap and do not establish lobby rank;
Diamond seeds supplied no final-test games. Repeated players connect cohorts:
130/138 test games contain a training player, so player-independent performance
is not established. Inferred spawns, coarse snapshots, missing vision/intent and
uncalibrated confidence constrain interpretation. Raw-event checks establish
software/data consistency; no independent human/replay validation is claimed.
Feature effects are associations, not causal recommendations. Post-hoc analyses
in `results/lab-study-v1` are exploratory, not new frozen competitors.

## Repository contents

| Folder/file | Purpose |
|---|---|
| `dragon_control/` | Collection, labeling, features, training, evaluation, analysis and desktop source. |
| `requirements.txt`, launcher | Dependencies and Windows launch shortcut. |
| `configs/` | Active dataset/model paths, actual experiments, frozen final plan and small test/example settings. |
| `artifacts/expanded-jungler-development-v1/` | Only the seven frozen final-evaluation models and their full protocol. Older model binaries are omitted. |
| `results/expanded-jungler-development-v1/` | Validation comparisons, diagnostics and plots. Historical development comparisons are summaries; older fitted runs are omitted. |
| `results/prospective-final-v1/` | Final comparison, confusion matrix, confidence/stage/tier slices, player overlap and examples. |
| `results/lab-study-v1/` | Detailed post-evaluation statistics and six supporting figures. |
| Other audit files in `results/` | Annotation consistency evidence; the immutable `human-review-v1/packet.json` is an original protocol binding, not evidence a human completed review. |
| `assets/riot/` | Offline minimap, portraits, fonts, source/checksum manifests and attribution. |
| `scripts/build_lab_figures.py` | Source for the supplementary figures/statistics; the analysis module is in `dragon_control/`. |
| `tests/` | Automated regression tests, including a small cleared notebook fixture used by a pipeline test. |

The separate Drive download contains `data/raw`, the active processed development
dataset, its collection/split/seed manifests, and the isolated final-test cache
with original processed rows, predictions, metrics, collection/processing receipts
and release marker. No final report, video, internal progress logs, decision
notes, credentials, virtual environment or obsolete model runs are included.

## Check and reproduce

Run these commands from the repository root after installing dependencies and
copying the data:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m dragon_control.final_protocol status
```

The first runs software tests with clearly synthetic fixtures, not additional
real-world accuracy experiments. The second verifies original frozen bindings
and confirms the final evaluation has already been released; it does not score
or fit models. Final predictions/metrics are in
`data/holdout-december-v1/test-results-v1.json` and `comparison.csv`.

Rebuild development features to a new path:

```powershell
.\.venv\Scripts\python.exe -m dragon_control build --config configs/expanded-jungler-development-v1.json --data data --output reproduction/development.json
```

Repeat the development experiment without overwriting the original models:

```powershell
.\.venv\Scripts\python.exe -m dragon_control train --dataset data/processed/expanded-16.23-jungler-v1.json --splits data/manifests/expanded-jungler-development-v1.json --experiments configs/expanded-jungler-experiments-v1.json --run reproduction/development-run
```

Rerun exploratory analysis from existing test predictions:

```powershell
.\.venv\Scripts\python.exe -m dragon_control.lab_analysis --output reproduction/lab-study
```

Do not remove the test release marker, rerun a one-time release, overwrite frozen
artifacts, or use the examined test cohort for model selection. New output paths
preserve originals; they do not make the same evaluated cohort untouched.
The figure script regenerates files in `results/lab-study-v1`; run it in a copy
if retaining original figure files is important. Collector source is included,
but optional new collection requires a personal Riot key and fresh paths.

## Acknowledgements

Developed with OpenAI Codex assistance in implementation, testing, analysis and
documentation. The course report supplies the author's/group's contributions.
Riot API statistics/timelines are the source data; this project defines its own
prediction task, annotation and evaluation. No curated ML benchmark is used.
Minimap, portraits and fonts remain Riot/third-party assets; preserve the asset
README/manifests. This project is not endorsed by Riot Games. External data/asset sources are Riot Games API and Data Dragon;
asset source URLs are in `assets/riot/README.md` and its manifests. The final
course report supplies the scientific references.
