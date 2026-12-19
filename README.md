# HGRI · Heterogeneity-Guided Neural Representation Intervention

**English** · [中文报告](README.zh-CN.md) · **[Open interactive report](https://allennella.github.io/HGRI/)** · [Day-level evidence](results/diagnose_strategy_s42/cases.csv) · [All strategies](results/joint_s42_01/summary.csv)

A neural speech decoder can make more mistakes on a new recording day. Can a few prompted sentences reveal what has changed since training, where to intervene and how strongly to correct it?

**Some shifts are reproducible within a day. Their repeatability and magnitude alone have yet to reliably identify which intervention will reduce decoding errors.** Different shifts may matter to the decoder to different degrees. A second explanation remains open. The intervention may address a different aspect of the signal from the one the diagnostic measures.

> Download and extract the repository ZIP, then open `index.html` locally. Compare 20 trajectories on 39 model-day combinations, inspect diagnostic tiers and switch languages offline. GitHub displays the HTML source.

## A day when the diagnostic and the intervention diverged

On **T15-H15 · D12**, two disjoint samples of ten sentences yielded similar temporal shift directions. Mean within-day cosine similarity was **0.887** and relative agreement with the previous target day was **0.815**. The diagnostic rule recommended temporal correction. Adding T2 to A5+S3+B2 increased full-day phoneme errors from **3,142 to 3,260**. On D26 under the same historical model, the same tier III diagnosis accompanied ten fewer errors with T2.

![Day-level temporal repeatability versus phoneme errors saved by adding T2](temporal.svg)

D06 measures within-sentence autocorrelation at several lags. T2 changes the relative duration of four segments. In T15-H15, the rule recommended T2 on 16 of 17 days. On seven of those 16 days it reduced errors. This leaves open both the relevance of temporal shifts and the value of alternative corrections. **T1 was outside this comparison.** [Diagnostic measurements](results/diagnose_strategy_s42/diagnostics.csv) · [Matched module contrasts](results/diagnose_strategy_s42/ablation.csv)

## 1 · Do combinations help at the same step count?

T12 and T15 are participant codes. H15 denotes a participant-specific Conformer trained on 15 historical days. Each strategy starts each day from the same historical checkpoint. The decoder predicts ten prompts before the training procedure receives their phoneme labels. Each update uses the latest ten sentences and up to ten earlier examples. Scoring includes the first batch and any short final batch.

Phoneme error rate (PER) is the sum of insertions, deletions and substitutions divided by the reference phoneme count. Lower is better. Each column pools counts within one scenario. **Bold** marks the lowest three-step fixed PER.

|Strategy|T12-H15 · 9 days|T15-H15 · 17 days|T15-H30 · 13 days|
|---|---:|---:|---:|
|A0 frozen|65.90%|47.95%|54.53%|
|B2 full fine-tuning, three steps|53.61%|41.90%|50.90%|
|S3+B2|51.38%|40.66%|**47.89%**|
|A5+S3+B2|50.20%|**40.24%**|47.96%|
|T2+A5+S3+B2|**49.99%**|40.52%|48.20%|
|B2x6 full fine-tuning, six steps|49.07%|39.17%|48.76%|
|RULE cyclic trial and rollback|55.26%|41.78%|50.74%|

At three steps per update, A5+S3+B2 saved **3,424, 1,378 and 2,018** errors relative to B2. Adding T2 saved another 210 errors in T12-H15 and added 230 and 166 in the T15 scenarios. Six-step B2 led in both H15 scenarios. Six-step combinations remain untested. Equal step counts can entail different runtimes. [Daily errors and costs](results/joint_s42_01/daily.csv) · [Batch curves](results/joint_s42_01/windows.csv)

- A4 learns channel gains. A5 learns gains and offsets. S3 is a rank-eight residual spatial map. The full path is T2 → A5 → S3 → decoder. B2 enables joint fine-tuning of the decoder. Fixed input interventions without B2 freeze the backbone. Training uses a shared CTC loss with learning rates 0.003 for modules and 0.0001 for the decoder.
- RULE cycles through toggling A5, S3, T2 and B2. It keeps the trial only if it makes fewer errors on the next batch. Rollback leaves incurred errors on the record. This script uses no shift diagnostics. The chart compares trajectories independently run from the start of the day. It cannot estimate the immediate effect of switching midstream.

## 2 · What do diagnostic tiers mean?

Freeze the historical model. Build a reference by equally weighting the first ten training sentences from each historical day. Draw two disjoint ten-sentence sets from the target day 50 times and compare directions relative to the reference. Random sampling assesses within-day repeatability. Online scoring preserves acquisition order.

- **I** · The fifth percentile of within-day cosine similarity is below 0.30. The shift may be weak or noisy.
- **II** · Both days pass that threshold and normalized cross-day agreement is below 0.80. Direction changed relative to the preceding observation.
- **III** · Both pass and agreement is at least 0.80. Direction persists, although magnitude may change.
- **U** · The current day passes but a reliable previous reference is unavailable.

The previous observation is the preceding target day under the same historical model. Divide mean cross-day cosine by the geometric mean of the two within-day means. Thresholds are exploratory. Resampling percentiles describe variability and do not provide confidence bounds. [Tier counts](results/diagnose_strategy_s42/tier_counts.csv)

The retrospective rule adds a module to B2 when repeatability passes and magnitude reaches the historical 75th percentile. D01 channel means or D02 log standard deviations suggest A5, D04 top-eight subspace suggests S3 and D06 autocorrelation suggests T2. The choices tied or placed first among 18 candidates on **2/9, 0/17 and 1/13** days. This analysis uses the whole day for explanation.

## 3 · Do diagnostics add value after ten prompts?

Within each scenario a kernel ridge model learns strategy gains from earlier days only. The first three target days supply initial history. Baseline features are time gaps from training and the previous observation, plus frozen first-batch PER. The enhanced model adds magnitudes and directions from four input diagnostics, three hidden layers and the output. Select one of 18 fixed trajectories and score from sentence 11 to day end.

|Scenario|Scored days|Baseline PER|With diagnostics|Errors saved|Changed choices|
|---|---:|---:|---:|---:|---:|
|T12-H15|6|53.40%|53.26%|101|2|
|T15-H15|14|44.25%|44.15%|64|2|
|T15-H30|10|58.07%|58.11%|−17|1|

One day drove most of each positive result. Including six-step B2 among the candidates changed errors saved to 0, 0 and −17. **Consistent incremental value remains unproven.** A future study could compare T1 and T2 at matched budgets and test shift-informed initialization against shuffled, reversed and identity controls. [Forward replay](results/diagnose_strategy_s42/forward.csv) · [Candidate scores](results/diagnose_strategy_s42/scores.csv)

## Evidence limits and reproduction

The main results use seed 42. The 39 model-day combinations cover 36 distinct participant-days. Three T15 days appear under both histories. This exploratory replay uses previously inspected archives and earlier outcomes for all branches, which may be unavailable in deployment. T17 is supplementary. Offline split metrics and online cumulative PER have different evaluation protocols.

Run `python verify.py` with Python 3.10+ to check the tables. Run `python dashboard.py` and `python figure.py` to rebuild the visuals. The release replaces dates with consistent participant-specific IDs and excludes raw recordings, prompts, labels, high-dimensional vectors, weights and external decoder dependencies. Training requires a separate research environment. See [data and reproduction notes](DATA.md).
