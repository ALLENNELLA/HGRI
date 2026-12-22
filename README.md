# HGRI · Heterogeneity-Guided Neural Representation Intervention

**English** · [中文](README.zh-CN.md) · [Interventions](https://allennella.github.io/HGRI/) · [Diagnostics](https://allennella.github.io/HGRI/diagnosis.html) · [Download the project and reports](https://github.com/ALLENNELLA/HGRI/archive/refs/heads/main.zip)

Speech brain–computer interfaces decode neural activity recorded while a person attempts to speak. Signals can change from day to day, leading a previously accurate decoder to miss or confuse speech sounds. To maintain accuracy in everyday use, the system can recalibrate on new recordings as the person tries to say prompted sentences. Collecting extra examples takes time and effort.

**HGRI studies how to use the prompted sentences already available each day to choose a calibration strategy that reduces errors on later sentences.**

## Repeatable shifts and the benefit of correction

Cross-day calibration can update the full decoder or adjust its inputs. A shift may affect the amplitude of a few channels, the way channels vary together or the timing of a signal. We call these differences *shift heterogeneity*. Identifying the shift in the first few sentences gives us a candidate for correction.

A repeatable shift does not guarantee that the corresponding correction helps. In one replay for participant T15, a rule using full-day recordings recommended a timing correction on 16 of 17 days. Adding it to the same base strategy **reduced phoneme errors on only 7 of those days**. On day D12, separate sets of sentences showed a similar shift direction. Yet adding the correction increased full-day errors from 3,142 to 3,260.

![Within-day repeatability of the temporal shift and the change in error count after adding the timing correction](HGRI/temporal.svg)

The diagnostic measures correlations between time points. The correction changes the relative duration of four segments. To guide calibration, we need to test both how the measured shift affects decoding and how many errors the correction prevents. [See the paired comparisons and two case studies](docs/experiments.md).

## Public results

We replayed recordings from two participants in acquisition order. H15 and H30 refer to decoders trained on the first 15 and 30 days, respectively. All three rows below use the same eight calibration options. The metric is pooled full-day phoneme error rate (PER). Lower values are better.

| Selection method | T12-H15 · 9 days | T15-H15 · 17 days | T15-H30 · 13 days |
| --- | ---: | ---: | ---: |
| Daily choice based on full-day shift measurements | 51.17% | 40.44% | 48.06% |
| Best single strategy for each setting, selected in hindsight | 49.99% | 40.24% | 47.89% |
| Best strategy for each day, selected in hindsight | 49.89% | 39.37% | 47.41% |

The diagnostic rule had a higher pooled PER than the best fixed strategy in each setting. **This comparison is retrospective.** The rule used full-day recordings. The other two rows used observed error counts. To evaluate an early decision, we must score the sentences that follow it.

## Explore and verify

- [Intervention dashboard](https://allennella.github.io/HGRI/) compares batch and cumulative errors for 20 strategies.
- [Diagnostic dashboard](https://allennella.github.io/HGRI/diagnosis.html) shows daily recommendations, rankings and the effect of adding individual corrections.
- [Experiments and results](docs/experiments.md) covers the rule, fixed strategies, paired comparisons and all 39 model-day combinations.
- [Data and reproduction guide](HGRI/DATA.md) lists public files, dependencies and the scope of the checks.

Open `index.html` and `diagnosis.html` locally after extracting the archive. With Python 3.10 or newer, run `python HGRI/verify.py` from the repository root to check the published tables. Training also requires neural recordings, labels and model weights that are outside this release.
