# HGRI · Heterogeneity-Guided Neural Representation Intervention

**English** · [中文](README.zh-CN.md) · [Interventions](https://allennella.github.io/HGRI/) · [Diagnostics](https://allennella.github.io/HGRI/diagnosis.html) · [Download the project and report](https://github.com/ALLENNELLA/HGRI/archive/refs/heads/main.zip)

HGRI studies cross-day calibration in speech brain–computer interfaces. Our goal is to use neural recordings from a user's first few attempts to speak each day to identify a mismatch with a previously trained decoder, choose a calibration strategy and reduce the number of phoneme errors accumulated over the day.

## 1. Background

A speech brain–computer interface decodes speech from neural activity recorded as a person attempts to speak. In phoneme decoding, the system extracts time-varying features from each recording channel. A decoder then maps these features to a sequence of phonemes.

Recordings from the same person can change from one day to the next. Activity may fluctuate more strongly in some channels, or the way several channels vary together may change. A decoder trained on previous days may consequently omit phonemes, insert extra ones or substitute one phoneme for another.

To restore performance, the user can attempt a set of known sentences shown on a screen. The system uses the new neural recordings and the phoneme sequences of those prompts to update the model. We call this process **calibration**.

## 2. Research question and goal

Full fine-tuning updates the entire decoder using the current day's data. It can reduce errors, but the error rate alone tells us little about what to correct first. Two days with similar error rates might differ in an important way. On one day, a few channels may change markedly. On the other, changes may involve relationships across many channels. Should these days receive different calibration strategies?

We call the decoder trained on earlier recordings the **historical model** and the new recording day the **target day**. We use historical data as a reference to examine two kinds of change.

- **Input feature shifts** are statistical changes in the neural features entering the decoder, such as a change in a channel's mean or standard deviation.
- **Representation shifts** are changes in the distribution of internal responses to target-day signals while the historical model remains fixed. We also inspect the output distribution to see whether changes extend to predictions.

Shifts can differ across days in location, direction, magnitude and persistence. We call these differences **shift heterogeneity**.

We hypothesize that reliably identifying these differences from a few prompts could help determine which channels or layers to adjust, how to correct them and by how much. Here we address a question the archived data can answer. **Given recordings from the entire day, how close does a strategy chosen from shift diagnostics alone come to the best strategy observed that day?**

## 3. Methods

### 3.1 Identify shifts

We freeze the historical model and use the same feature extraction and decoding pipeline on historical and target days. For each historical day, we compute statistics from the first ten training sentences. We average those statistics with equal weight per day. Subtracting this reference from the target-day statistics gives a shift vector. Its length measures the magnitude of change, and its direction retains information about which channels or representation dimensions changed and how.

|Location|Diagnostic|What it measures|
|---|---|---|
|Input channels|D01 channel means and D02 log standard deviations|Baseline and fluctuation amplitude|
|Across channels|D04 projection matrix for the top eight principal components|Dominant directions of joint variation|
|Within a sentence|D06 autocorrelation at lags of 1, 5 and 10 frames|How a channel relates to its earlier activity|
|Inside the decoder|Mean hidden representations at early, middle and late layers|How different layers respond to the input|
|Decoder output|Mean predicted probabilities for phonemes and the blank symbol|The decoder's tendency to emit each symbol|

**Within-day repeatability** asks whether another set of sentences from the same day yields a similar shift direction. **Cross-day persistence** compares that direction with the previous target day evaluated under the same historical model. A shift can persist in direction while changing in magnitude.

<details>
<summary>How we estimate repeatability and persistence</summary>

We draw two disjoint sets of ten sentences from the full day, repeat the draw 50 times and compute the cosine similarity of each pair of shift vectors. Tier I means the fifth percentile of within-day cosine similarity is below 0.30, so the evidence is weak. U means the current day passes but a reliable previous observation is unavailable.

When both days pass, we divide the mean cross-day cosine by the geometric mean of the two within-day means. Tier II indicates a change in direction, with relative agreement below 0.80. Tier III indicates persistence, with agreement of at least 0.80. The thresholds are exploratory. The resampling percentile describes variability and does not provide a confidence bound.

</details>

### 3.2 Measure how shifts affect model performance

How much does a repeatable change matter for decoding? Several shifts can occur together. We cannot observe what the same person would have experienced that day if only one shift had disappeared. We designed a **frozen-model perturbation experiment** to measure sensitivity to a particular direction in isolation.

For example, let $\Delta\mu$ be the measured shift in channel means on a target day. For a historical test sentence with neural input $X$, we hold its phoneme labels $Y$ and the decoder $f$ fixed. We add the same channel offset to each frame.

$$
X'_\lambda = X + \lambda\Delta\mu, \qquad
\Delta\mathrm{PER}(\lambda) = \mathrm{PER}(f(X'_\lambda),Y) - \mathrm{PER}(f(X),Y)
$$

We test five doses (0, 0.25, 0.5, 1 and 1.5) and pair each measured direction with 12 magnitude-matched random controls. For a mean shift, permuting the channel assignments preserves the vector norm. A consistently larger error increase along the measured direction would indicate that the model is especially sensitive to it.

The other experiments rescale channel fluctuations, rotate a subspace or modify within-sentence temporal correlations. Spatial and temporal perturbations approximate the measured changes, so we also check the changes they actually produce. **Results are pending.** An error increase under artificial perturbation cannot by itself tell us how much of a natural cross-day decline that shift caused.

### 3.3 Design calibration interventions

A decoder may be sensitive to a shift that a particular intervention cannot correct. We place trainable modules at the decoder input and compare full-day errors with and without each module while holding the rest of the strategy fixed.

|ID|Intervention|Operation on the input|
|---|---|---|
|A4|Channel scaling|Learn a positive gain per channel|
|A5|Channel affine correction|Learn both a gain and an offset per channel|
|S3|Low-rank spatial correction|Mix channels linearly and add a correction of rank at most eight to the input|
|T2|Local time remapping|Change how much source time each of four segments spans while preserving total sentence duration|

With `A5+S3+B2`, A5 adjusts channel amplitudes and baselines, S3 changes channel combinations and the decoder receives the transformed signal. B2 enables joint fine-tuning of the entire decoder. Omitting B2 freezes the decoder and trains only the input modules. With T2 included, the full path is T2 → A5 → S3 → decoder.

### 3.4 Evaluate the decision value of diagnostics

Our **retrospective diagnostic rule** starts with three-step full fine-tuning (B2). It uses the full day's signals to decide whether to add A5, S3 and T2. These three independent choices yield **eight candidates** comprising B2 alone and seven combinations with input modules.

A diagnostic triggers a recommendation when it passes the within-day repeatability check and its magnitude reaches the 75th percentile of the historical reference distribution. D01 or D02 suggests A5, D04 suggests S3 and D06 suggests T2. The rule uses only these four input diagnostics. The mappings are hypotheses under test.

|Selection method|How it chooses|
|---|---|
|Diagnostic rule|Recommend a combination from full-day shift measurements, then look up its trajectory from the start of that day|
|Best fixed strategy for the scenario|Use the same combination every day and identify the one with the fewest total errors in hindsight|
|Daily oracle|Look at the errors of all eight candidates and take the lowest count separately for each day, allowing ties|

The rule does not see the candidates' error rankings when choosing, but it uses recordings from the whole day. It measures how well diagnostics explain past outcomes. It cannot establish what a user would achieve at the start of a new day. The two retrospective benchmarks tell us whether varying the choice by day improves on a single strategy and how much room for improvement remains.

## 4. Experimental setup

T12 and T15 are participant codes. H15 and H30 mean the historical model was trained on the participant's first 15 or 30 days. The three scenarios cover 39 model-day combinations and 36 distinct participant-days. Three T15 dates appear under both historical models, so we report each scenario separately. The main experiment uses a single seed, 42.

On each target day, every strategy starts from the same participant-specific Conformer checkpoint. We replay sentences in acquisition order. For each batch of ten, we decode and score before releasing the prompt labels for training. The update uses those ten sentences and up to ten earlier examples. By default, each update takes three gradient steps on a shared CTC loss. The learning rates are 0.0001 for the decoder and 0.003 for the input modules.

**Cumulative phoneme error rate (PER)** divides total insertions, deletions and substitutions by the reference phoneme count. Lower is better. We pool counts within each scenario, including the first batch and any short final batch. Differences between fixed trajectories describe cumulative effects from the start of the day. They cannot estimate the immediate effect of switching midstream.

## 5. Main results

### 5.1 Which shifts repeat within a day?

The table counts target days passing the within-day repeatability check. Channel baselines show a particularly marked difference. The direction repeated on all nine T12 days but passed on none of the T15 days under either history. Weak shifts or measurement noise could both contribute.

|Input diagnostic|T12-H15|T15-H15|T15-H30|
|---|---:|---:|---:|
|D01 baseline|9/9|0/17|0/13|
|D02 amplitude|9/9|15/17|12/13|
|D04 spatial|9/9|17/17|13/13|
|D06 temporal|9/9|17/17|13/13|

[Daily measurements](HGRI/results/diagnose_strategy_s42/diagnostics.csv) · [Tiers and threshold sensitivity](HGRI/results/diagnose_strategy_s42/tier_counts.csv)

### 5.2 Full-day performance of fixed strategies

The table shows representative strategies from the published experiment. Bold marks the lowest PER among the original three-step fixed candidates. B2×6 tests the effect of increasing full fine-tuning to six steps per update.

|Calibration strategy|T12-H15 · 9 days|T15-H15 · 17 days|T15-H30 · 13 days|
|---|---:|---:|---:|
|A0 frozen|65.90%|47.95%|54.53%|
|B2 full fine-tuning|53.61%|41.90%|50.90%|
|S3+B2|51.38%|40.66%|**47.89%**|
|A5+S3+B2|50.20%|**40.24%**|47.96%|
|T2+A5+S3+B2|**49.99%**|40.52%|48.20%|
|B2×6 full fine-tuning|49.07%|39.17%|48.76%|

Compared with three-step B2, A5+S3+B2 reduced PER by 3.41, 1.66 and 2.94 percentage points. Adding T2 saved 210 errors in T12-H15 and added 230 and 166 errors in the T15 scenarios. Six-step B2 outperformed the three-step combinations shown in both H15 scenarios. Six-step combinations remain untested. Equal step counts can involve different runtimes.

[All 20 strategies](HGRI/results/joint_s42_01/summary.csv) · [Daily errors and costs](HGRI/results/joint_s42_01/daily.csv) · [Batch curves](HGRI/results/joint_s42_01/windows.csv)

### 5.3 How close does the retrospective rule come to the daily oracle?

All three selection methods use the same eight candidates from Section 3.4. We calculate gaps before rounding PER. A tie for first counts as a hit.

|Scenario|Rule PER|Best fixed PER|Daily oracle PER|Extra errors vs oracle|Hits|
|---|---:|---:|---:|---:|---:|
|T12-H15|51.17%|49.99%|49.89%|1,285 (1.28 pp)|2/9|
|T15-H15|40.44%|40.24%|39.37%|882 (1.06 pp)|1/17|
|T15-H30|48.06%|47.89%|47.41%|441 (0.64 pp)|1/13|

**The diagnostic rule beat three-step B2 alone in all three scenarios, but the best fixed strategy beat the rule in each one.** In T15-H30 the rule came within 0.64 percentage points of the daily oracle while picking a winner on just one of 13 days. Several strategies can make similar numbers of errors. A small cumulative gap therefore gives limited evidence that the rule identifies the best strategy each day.

<details>
<summary>View recommendations, eight-way winners and full-day errors for all 39 model-day combinations</summary>

|Scenario|Day|Rule pick|Errors|Daily winner(s)|Fewest errors|Gap|
|---|---|---|---:|---|---:|---:|
|T12-H15|D08|T2+A5+B2|4,529|T2+A5+S3+B2|4,382|147|
|T12-H15|D09|T2+A5+S3+B2|4,998|A5+S3+B2 / T2+A5+S3+B2|4,998|0|
|T12-H15|D10|T2+A5+S3+B2|2,651|A5+S3+B2|2,648|3|
|T12-H15|D11|T2+A5+B2|5,150|T2+A5+S3+B2|5,061|89|
|T12-H15|D12|T2+A5+B2|4,674|T2+A5+S3+B2|4,501|173|
|T12-H15|D13|T2+A5+S3+B2|4,183|T2+A5+S3+B2|4,183|0|
|T12-H15|D14|T2+A5+S3+B2|9,361|A5+B2|9,263|98|
|T12-H15|D15|T2+A5+B2|7,746|T2+A5+S3+B2|7,377|369|
|T12-H15|D16|T2+A5+B2|8,038|T2+A5+S3+B2|7,632|406|
|T15-H15|D01|B2|426|T2+A5+B2|418|8|
|T15-H15|D02|T2+B2|780|T2+B2|780|0|
|T15-H15|D03|T2+S3+B2|1,045|A5+B2|1,016|29|
|T15-H15|D04|T2+S3+B2|330|A5+S3+B2|321|9|
|T15-H15|D05|T2+S3+B2|654|T2+A5+S3+B2|630|24|
|T15-H15|D06|T2+S3+B2|321|T2+A5+S3+B2|301|20|
|T15-H15|D07|T2+S3+B2|2,214|A5+S3+B2|2,197|17|
|T15-H15|D08|T2+S3+B2|2,087|A5+S3+B2|1,987|100|
|T15-H15|D09|T2+S3+B2|2,700|A5+S3+B2|2,624|76|
|T15-H15|D10|T2+S3+B2|1,444|A5+S3+B2|1,425|19|
|T15-H15|D11|T2+S3+B2|2,413|A5+S3+B2|2,369|44|
|T15-H15|D12|T2+S3+B2|3,262|A5+S3+B2|3,142|120|
|T15-H15|D13|T2+S3+B2|3,161|T2+A5+S3+B2|3,116|45|
|T15-H15|D14|T2+S3+B2|3,462|A5+S3+B2|3,415|47|
|T15-H15|D25|T2+S3+B2|2,829|B2|2,667|162|
|T15-H15|D26|T2+S3+B2|4,318|B2|4,225|93|
|T15-H15|D27|T2+S3+B2|2,085|T2+B2|2,016|69|
|T15-H30|D15|T2+S3+B2|1,890|A5+S3+B2|1,856|34|
|T15-H30|D16|T2+S3+B2|2,199|T2+A5+S3+B2|2,160|39|
|T15-H30|D17|T2+S3+B2|1,477|A5+S3+B2|1,461|16|
|T15-H30|D18|T2+A5+S3+B2|1,593|A5+S3+B2|1,561|32|
|T15-H30|D19|T2+A5+S3+B2|3,860|A5+S3+B2|3,811|49|
|T15-H30|D20|T2+S3+B2|2,920|S3+B2|2,880|40|
|T15-H30|D21|T2+S3+B2|2,547|S3+B2|2,470|77|
|T15-H30|D22|T2+A5+S3+B2|2,844|T2+S3+B2|2,797|47|
|T15-H30|D23|T2+S3+B2|3,515|T2+S3+B2|3,515|0|
|T15-H30|D24|T2+S3+B2|1,839|S3+B2|1,824|15|
|T15-H30|D25|T2+S3+B2|2,532|T2+A5+B2|2,490|42|
|T15-H30|D26|T2+S3+B2|3,908|A5+S3+B2|3,891|17|
|T15-H30|D27|T2+A5+S3+B2|1,861|T2+S3+B2|1,828|33|

</details>

<details>
<summary>Why did the earlier seven-strategy pilot also come close to its daily oracle?</summary>

The [earlier pilot](HGRI/results/phase2_s42/summary.csv) compared A0, B2, A4, A5, S3, T2 and a fixed rotation on a separate set of eight target days, including supplementary participant T17. Always using B2 made 35,951 errors. Choosing the best of the seven each day made 35,917, a difference of 34. That candidate set left little room for daily selection. The eight-way comparison above evaluates the diagnostic rule separately.

</details>

### 5.4 Why can a repeatable shift be difficult to correct?

**T12-H15 · D13.** The rule recommended A5, S3 and T2 together. The full combination achieved the day's lowest count, 4,183 errors compared with 4,519 for B2 alone. Removing T2 added just seven errors. The benefit of the full combination tells us little about the importance of each individual module.

**T15-H15 · D12.** Temporal shift directions had a mean cosine similarity of 0.887 across sentence sets. The rule chose T2+S3+B2, which made 3,262 errors, 120 more than the winning A5+S3+B2. Those two strategies differ in both the temporal and channel modules. To isolate T2's contribution, we added it to A5+S3+B2. Full-day errors rose from 3,142 to 3,260. In this scenario the rule recommended T2 on 16 days. Adding T2 to this particular combination reduced errors on seven of them.

![Within-day repeatability of temporal shifts and phoneme errors saved by adding T2](HGRI/temporal.svg)

D06 measures correlations at several time lags. T2 changes the relative durations of four segments. They may capture different changes in the signal. The perturbation experiment in Section 3.2 will test the decoder's sensitivity to the measured direction. A separate question is whether correcting along that direction reduces errors on unseen sentences more than identity initialization, channel shuffling or reversing the correction.

[Daily recommendations](HGRI/results/diagnose_strategy_s42/cases.csv) · [Paired module contrasts](HGRI/results/diagnose_strategy_s42/ablation.csv)

## 6. Explore and verify

|Interactive page|What to explore|Offline file|
|---|---|---|
|[Interventions](https://allennella.github.io/HGRI/)|Compare batch and cumulative errors for 20 strategies and inspect trial and rollback decisions|`index.html`|
|[Diagnostics](https://allennella.github.io/HGRI/diagnosis.html)|Inspect eight diagnostics, retrospective recommendations, candidate rankings and matched module effects|`diagnosis.html`|

Extract the repository ZIP and open either file in a browser. Switching pages preserves the language, scenario and target day. The [HGRI directory](HGRI/) contains the source, results and verification tools.

<details>
<summary>How to reproduce the eight-candidate comparison in Section 5.3</summary>

Use the B2, A5+B2, S3+B2, T2+B2, A5+S3+B2, T2+A5+B2, T2+S3+B2 and T2+A5+S3+B2 columns in the [daily error table](HGRI/results/joint_s42_01/days.csv). Match each scenario and day to `daily_pick` in the recommendations table. `daily_errors` gives the selected trajectory's error count and `regret8` its excess over the daily minimum. For the best fixed strategy, minimize the column sums. For the daily oracle, sum the row minima. Divide each by the scenario's total reference phoneme count. The dashboard's 18-way ranking also includes frozen-backbone and A4 options.

</details>

<details>
<summary>Cyclic trial and rollback control (RULE)</summary>

RULE cycles through toggling A5, S3, T2 and B2. It retains the trial only if it makes strictly fewer errors on the next batch. Otherwise, it inherits the incumbent strategy's updated state. Trial errors always count. This control uses no shift diagnostics. Full-day PER was 55.26%, 41.78% and 50.74% in the three scenarios.

</details>

Run these commands from the repository root with Python 3.10 or later.

```bash
python HGRI/verify.py      # Check the public results
python HGRI/dashboard.py   # Rebuild both interactive reports
python HGRI/figure.py      # Regenerate the figures
```

The public repository replaces calendar dates with day IDs. Raw recordings, prompts, labels, shift vectors, weights and external decoder dependencies are excluded. These commands verify the tables and rebuild the displays. Full training requires the original research environment. See [data and reproduction notes](HGRI/DATA.md).
