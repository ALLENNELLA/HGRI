import argparse
import csv
import gzip
import json
import math
import statistics as stats
from collections import defaultdict
from itertools import combinations
from pathlib import Path


def read_jsonl(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig') as handle:
        return [json.loads(line) for line in handle]


def save(path, rows):
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(order)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[start]] == values[order[end]]:
            end += 1
        for index in order[start:end]:
            result[index] = (start + end - 1) / 2
        start = end
    return result


def rho(first, second):
    if len(first) < 3 or len(set(first)) < 2 or len(set(second)) < 2:
        return None
    return stats.correlation(ranks(first), ranks(second))


def identity(row):
    return row['subject'], row['day'], row['seed'], row['stage'], row['method']


def daily(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    output = []
    for key, group in sorted(groups.items()):
        assert sorted(row['seed'] for row in group) == [42, 43, 44]
        row = dict(zip(keys, key), n_seeds=3)
        for field in dict.fromkeys(name for item in group for name in item if name not in (*keys, 'seed')):
            values = [item[field] for item in group if item.get(field) is not None]
            row[f'{field}_n'] = len(values)
            row[f'{field}_mean'] = stats.mean(values) if values else None
            row[f'{field}_sd'] = stats.stdev(values) if len(values) > 1 else None
        output.append(row)
    return output


def trajectory_stats(trace):
    first, last = trace[0], trace[-1]
    best_loss = min(trace, key=lambda epoch: epoch['train']['ctc'])
    best_per = min(trace, key=lambda epoch: epoch['val']['per'])
    return dict(first_epoch=first['epoch'], last_epoch=last['epoch'],
                first_train_ctc=first['train']['ctc'], last_train_ctc=last['train']['ctc'],
                train_ctc_drop_pct=100 * (1 - last['train']['ctc'] / first['train']['ctc']),
                val_ctc_drop=first['val']['ctc'] - last['val']['ctc'],
                val_per_drop_pp=first['val']['per'] - last['val']['per'],
                min_train_ctc_epoch=best_loss['epoch'], val_per_at_min_train_ctc=best_loss['val']['per'],
                best_val_per=best_per['val']['per'], best_val_per_epoch=best_per['epoch'],
                rho_train_ctc_val_per=rho([epoch['train']['ctc'] for epoch in trace],
                                          [epoch['val']['per'] for epoch in trace]),
                rho_val_ctc_val_per=rho([epoch['val']['ctc'] for epoch in trace],
                                        [epoch['val']['per'] for epoch in trace]))


def per_seed_summary(rows, keys, summarize):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in (*keys, 'seed'))].append(row)
    return [dict(zip((*keys, 'seed'), group_key), n_days=len(group), **summarize(group))
            for group_key, group in sorted(groups.items())]


def summarize_t2(group):
    deviation = [row['mean_absolute_pp'] for row in group]
    output = dict(epoch_zero_count=sum(row['selected_epoch_zero'] for row in group),
                  epoch_zero_fraction=stats.mean(row['selected_epoch_zero'] for row in group),
                  mean_segment_deviation_pp=stats.mean(deviation))
    for index in range(1, 5):
        field = f'segment_{index}_absolute_deviation_pp'
        output[f'mean_{field}'] = stats.mean(row[field] for row in group)
    for field in ('train_ctc_drop', 'val_ctc_drop', 'val_per_drop_pp', 'test_gain_pp'):
        values = [row[field] for row in group]
        output[f'mean_{field}'] = stats.mean(values)
        output[f'rho_deviation_vs_{field}'] = rho(deviation, values)
    return output


def summarize_affine(group):
    counts = [row['channels'] for row in group]
    gains = [row['test_gain_pp'] for row in group]
    output = dict(days_with_extremes=sum(row['any_extreme'] for row in group),
                  extreme_channel_occurrences=sum(counts),
                  channel_occurrence_percent=stats.mean(row['channel_percent'] for row in group),
                  rho_extreme_count_vs_test_gain=rho(counts, gains))
    for field in ('raw_extreme_mean_variance_percentile', 'normalized_extreme_mean_variance_percentile',
                  'raw_median_variance_ratio', 'normalized_median_variance_ratio'):
        values = [row[field] for row in group if field in row]
        output[f'median_{field}'] = stats.median(values) if values else None
    return output


def affine_stats(row, scale, raw, normalized, extreme, direction):
    indexes = [index for index, factor in enumerate(scale) if factor >= extreme] if direction == 'up' else [
        index for index, factor in enumerate(scale) if factor <= 1 / extreme]
    mask = set(indexes)
    other = [index for index in range(len(scale)) if index not in mask]
    output = dict(row, fold_threshold=extreme, direction=direction, channels=len(indexes),
                  channel_percent=100 * len(indexes) / len(scale), any_extreme=int(bool(indexes)))
    for label, values in [('raw', raw), ('normalized', normalized)]:
        quantiles = ranks(values)
        if indexes:
            output[f'{label}_extreme_median_variance'] = stats.median(values[index] for index in indexes)
            output[f'{label}_extreme_mean_variance_percentile'] = 100 * stats.mean(
                quantiles[index] / (len(scale) - 1) for index in indexes)
        if other:
            output[f'{label}_other_median_variance'] = stats.median(values[index] for index in other)
        if indexes and other:
            output[f'{label}_median_variance_ratio'] = (output[f'{label}_extreme_median_variance'] /
                                                        output[f'{label}_other_median_variance'])
    return output, mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('evidence', type=Path)
    parser.add_argument('checkpoints', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    evidence = read_jsonl(args.evidence)
    parameters = {identity(row): row for row in read_jsonl(args.checkpoints)}
    results = {identity(row): row for row in evidence if row['kind'] == 'result'}
    variance = {(row['subject'], row['day']): row for row in evidence if row['kind'] == 'variance'}
    history_scale = {(row['subject'], row['seed']): row['scale'] for row in evidence
                     if row['kind'] == 'normalization'}
    t2, trajectories, epochs, affines, channels = [], [], [], [], []
    sets = defaultdict(dict)
    for key, result in sorted(results.items()):
        subject, day, seed, stage, method = key
        if method not in ('T2', 'A4', 'A5'):
            continue
        parameter = parameters[key]
        metrics = result['metrics']
        start_stage, start_method = ('E2', 'B2') if stage == 'E3' else ('E0', 'A0')
        start = results[subject, day, seed, start_stage, start_method]['metrics']
        reference = start if stage == 'E1' else results[subject, day, seed, 'E3', 'continue_B2']['metrics']
        assert metrics['test']['reference_tokens'] == reference['test']['reference_tokens']
        row = dict(subject=subject, day=day, seed=seed, stage=stage, method=method,
                   reference_test_per=reference['test']['per'], test_per=metrics['test']['per'],
                   test_gain_pp=reference['test']['per'] - metrics['test']['per'],
                   initial_test_per=start['test']['per'], initial_test_gain_pp=start['test']['per'] - metrics['test']['per'])
        timing = parameter['timings']
        selected = timing['selected_stage2_epoch'] if stage == 'E3' else timing['selected_epoch']
        if method == 'T2':
            fractions = [100 * value for value in parameter['fractions']]
            deviation = stats.mean(abs(value - 25) for value in fractions)
            exact_identity = int(all(abs(value - 25) < 1e-6 for value in fractions))
            assert exact_identity == int(selected == 0)
            trace = result['trajectory']
            phase_end = next(epoch['val'] for epoch in trace if epoch['epoch'] == 16) if stage == 'E4' else None
            t2.append(dict(row, selected_epoch=selected, selected_epoch_zero=int(selected == 0),
                           exact_identity=exact_identity,
                           **{f'segment_{index}_pct': value for index, value in enumerate(fractions, 1)},
                           **{f'segment_{index}_absolute_deviation_pp': abs(value - 25)
                              for index, value in enumerate(fractions, 1)},
                           mean_absolute_pp=deviation,
                           selected_train_ctc=metrics['train']['ctc'], selected_val_ctc=metrics['val']['ctc'],
                           selected_val_per=metrics['val']['per'],
                           train_ctc_drop=start['train']['ctc'] - metrics['train']['ctc'],
                           val_ctc_drop=start['val']['ctc'] - metrics['val']['ctc'],
                           val_per_drop_pp=start['val']['per'] - metrics['val']['per'],
                           e4_frozen_decoder_val_per_drop_pp=trace[0]['val']['per'] - phase_end['per'] if phase_end else None,
                           e4_frozen_decoder_val_ctc_drop=trace[0]['val']['ctc'] - phase_end['ctc'] if phase_end else None))
            if stage == 'E3':
                epochs.append(dict(subject=subject, day=day, stage=stage, seed=seed, phase=stage, epoch=0,
                                   selected=int(selected == 0), train_ctc=None, val_ctc=start['val']['ctc'],
                                   val_per=start['val']['per'], parameter_mean_absolute_pp=0))
            for epoch in trace:
                epoch_number = epoch['epoch']
                phase = ('intervention_frozen' if epoch_number > 16 else 'decoder_frozen') if stage == 'E4' else stage
                known_deviation = None
                if epoch_number == 0:
                    known_deviation = 0
                elif epoch_number == selected or (stage == 'E4' and epoch_number >= 16):
                    known_deviation = deviation
                epochs.append(dict(subject=subject, day=day, stage=stage, seed=seed, phase=phase,
                                   epoch=epoch_number, selected=int(epoch_number == selected),
                                   train_ctc=epoch['train']['ctc'] if epoch['train'] else None,
                                   val_ctc=epoch['val']['ctc'], val_per=epoch['val']['per'],
                                   parameter_mean_absolute_pp=known_deviation))
            train_trace = [epoch for epoch in trace if epoch['train'] is not None]
            phases = {'all': train_trace} if stage != 'E4' else {
                'decoder_frozen': train_trace[:16], 'intervention_frozen': train_trace[16:]}
            for phase, segment in phases.items():
                if segment:
                    trajectories.append(dict(row, phase=phase, **trajectory_stats(segment)))
            continue
        scale = parameter['scale']
        raw = variance[subject, day]['variance']
        normalized = [value / historical**2 for value, historical in zip(raw, history_scale[subject, seed], strict=True)]
        bias = parameter['state'].get('bias', [0.0] * len(scale))
        row.update(max_scale=max(scale), min_scale=min(scale), log_scale_rms=math.sqrt(stats.mean(
            value**2 for value in parameter['state']['log_scale'])),
            rho_scale_raw_variance=rho(scale, raw), rho_scale_normalized_variance=rho(scale, normalized))
        for threshold in (2, 5, 10):
            for direction in ('up', 'down'):
                summary, extreme = affine_stats(row, scale, raw, normalized, threshold, direction)
                affines.append(summary)
                sets[subject, day, stage, method, threshold, direction][seed] = extreme
        raw_rank, normalized_rank = ranks(raw), ranks(normalized)
        modality_rank = ranks(raw[:256]) + ranks(raw[256:]) if subject == 't12' else raw_rank
        for index, factor in enumerate(scale):
            if factor >= 2 or factor <= 0.5:
                channels.append(dict(subject=subject, day=day, seed=seed, stage=stage, method=method,
                                     channel_1based=index + 1, scale=factor, bias=bias[index],
                                     raw_variance=raw[index], normalized_variance=normalized[index],
                                     raw_variance_percentile=100 * raw_rank[index] / 511,
                                     t12_within_modality_raw_variance_percentile=100 * modality_rank[index] / 255 if subject == 't12' else None,
                                     normalized_variance_percentile=100 * normalized_rank[index] / 511,
                                     transformed_variance=normalized[index] * factor**2, test_gain_pp=row['test_gain_pp']))
    pairwise = []
    for key, seed_sets in sorted(sets.items()):
        row = dict(zip(('subject', 'day', 'stage', 'method', 'fold_threshold', 'direction'), key))
        row.update(seeds_with_extremes=sum(bool(values) for values in seed_sets.values()),
                   channels_in_all_3=len(set.intersection(*seed_sets.values())))
        for first, second in combinations((42, 43, 44), 2):
            left, right = seed_sets[first], seed_sets[second]
            row[f'jaccard_{first}_{second}'] = len(left & right) / len(left | right) if left | right else None
        pairwise.append(row)
    day_fields = ('subject', 'day', 'stage', 'method')
    assert (len(t2), len(trajectories), len(affines), len(pairwise)) == (264, 264, 3168, 1056)
    files = {'t2_by_seed': t2, 't2_by_day': daily(t2, day_fields), 't2_epochs': epochs,
             't2_per_seed_summary': per_seed_summary(t2, ('subject', 'stage'), summarize_t2),
             't2_trajectory_by_seed': trajectories, 't2_trajectory_by_day': daily(trajectories, (*day_fields, 'phase')),
             'affine_extremes_by_seed': affines,
             'affine_per_seed_summary': per_seed_summary(affines, ('subject', 'stage', 'method', 'fold_threshold', 'direction'), summarize_affine),
             'affine_extremes_by_day': daily(affines, (*day_fields, 'fold_threshold', 'direction')),
             'affine_extreme_channels': channels, 'affine_seed_overlap': pairwise,
             'feature_variance_by_day_channel': [dict(subject=subject, day=day, channel_1based=index + 1,
                                                       frames=row['frames'], trials=row['trials'], raw_variance=value)
                                                for (subject, day), row in sorted(variance.items())
                                                for index, value in enumerate(row['variance'])]}
    for filename, rows in files.items():
        save(args.output / f'{filename}.csv', rows)
        print(filename, len(rows))


if __name__ == '__main__':
    main()
