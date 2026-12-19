"""Independently replay and report original input interventions in the extension."""

import argparse
import csv
import json
from collections import Counter

import torch
from rapidfuzz.distance import Levenshtein

from candidate_experiment import OUTPUT as CANDIDATE, baseline_file, digest, load_history
from experiment1_base import normalize, run_epoch, setup, write_json
from experiment1_calibrate import Intervention
from experiment1_extension import (LEGACY, OUT, SEEDS, SPLITS, aggregate, build_decoder, legacy_result,
                                   load_subject, make_plan, run_folder, write_csv)


ROOT = OUT / 'original_intervention_comparison'
METHODS = ('A4', 'A5', 'S3')
STRATEGIES = ('E1', 'E5')
BASELINES = {'E1': 'A0', 'E5': 'B2-matched'}
SCORES = ('per', 'ctc', 'trials', 'reference_tokens', 'insertion', 'deletion', 'substitution', 'ctc_infeasible',
          'control_per', 'gain_pp', 'optimizer_steps', 'control_optimizer_steps', 'selected_epoch')
KEYS = ('scenario', 'architecture', 'subject', 'history_days', 'day', 'calibration_trials', 'strategy', 'method',
        'control', 'split')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def condition_paths(scenario, subject, seed, day, strategy, method):
    if scenario in LEGACY:
        metric = legacy_result(subject, seed, day, strategy, method)
    else:
        metric = run_folder(OUT, scenario, subject, seed, day) / strategy / method / 'metrics.json'
    weights = metric.with_name('checkpoint.pt' if scenario in LEGACY and strategy == 'E5' else 'parameters.pt')
    audit = run_folder(ROOT, scenario, subject, seed, day) / strategy / f'{method}.json'
    return metric, weights, audit


def replay(scenario, subject, day, seed, history, stats, history_hash, decoder, test):
    for strategy in STRATEGIES:
        control = BASELINES[strategy]
        control_path = baseline_file(scenario, subject, seed, day, control)
        control_metrics = read(control_path)
        audited_control = read(CANDIDATE / 'control_audits' / scenario / subject / str(seed) / day / f'{control}.json')
        if (audited_control['history_sha256'] != history_hash or audited_control['metrics_sha256'] != digest(control_path)
                or audited_control['per'] != control_metrics['test']['per']):
            raise ValueError(f'Unverified control for {scenario} {subject} {day} seed {seed}: {control}')
        for method in METHODS:
            metric_path, weight_path, audit_path = condition_paths(scenario, subject, seed, day, strategy, method)
            prediction_path = metric_path.with_name('test_predictions.json')
            saved = read(metric_path)
            if strategy == 'E5' and saved['optimizer_steps'] != control_metrics['optimizer_steps']:
                raise ValueError(f'Unmatched optimizer steps: {metric_path}')
            identity = dict(history_sha256=history_hash, metrics_sha256=digest(metric_path),
                            weights_sha256=digest(weight_path), predictions_sha256=digest(prediction_path))
            cached = read(audit_path) if audit_path.is_file() else {}
            if all(cached.get(k) == v for k, v in identity.items()):
                continue
            previous = read(prediction_path)
            weights = torch.load(weight_path, map_location='cpu', weights_only=True)
            setup(seed)
            intervention = Intervention(method, len(stats[subject][0])).to('cuda').eval()
            intervention.load_state_dict(weights if scenario in LEGACY and strategy == 'E1' else weights['intervention'])
            decoder.load_state_dict(history['model'] if strategy == 'E1' else weights['model'])
            metrics, predictions = run_epoch(decoder.eval(), test, torch.device('cuda'), 1, intervention=intervention,
                                             save_output=True)
            fields = ('trial', 'reference', 'hypothesis')
            different_predictions = len(predictions) != len(previous) or any(
                any(actual[k] != original[k] for k in fields) for actual, original in zip(predictions, previous))
            tokens = sum(len(row['reference']) for row in predictions)
            errors = sum(Levenshtein.distance(row['reference'], row['hypothesis']) for row in predictions)
            if different_predictions or len(predictions) != len(test) or metrics['per'] != 100 * errors / tokens:
                raise ValueError(f'Test trial references, decoded phonemes, or recomputed PER differ: {metric_path}')
            if any(metrics[key] != saved['test'][key] for key in SCORES[:8] if key != 'ctc'):
                raise ValueError(f'Replayed test metrics differ: {metric_path}')
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            write_json(audit_path, {**identity, 'test_trials': len(predictions), 'test_per': metrics['per'],
                                   'reference_tokens': tokens, 'errors': errors, 'identical_frames': predictions == previous,
                                   'ctc_delta': metrics['ctc'] - saved['test']['ctc'],
                                   'control_metrics_sha256': audited_control['metrics_sha256'], 'control': control})
    print(scenario, subject, day, seed, '6/6 verified or already verified', flush=True)


def audit(args):
    data, protocol = make_plan()
    if protocol != read(OUT / 'protocol.json'):
        raise ValueError('The current data split checksums differ from the extension protocol')
    jobs = [(key, spec, seed) for key, spec in protocol['scenarios'].items() for seed in SEEDS
            if (not args.scenario or args.scenario == key) and (args.seed is None or args.seed == seed)]
    failures = 0
    for scenario, spec, seed in jobs[args.worker::args.workers]:
        path, history, stats = load_history(scenario, spec, seed)
        history_hash = digest(path)
        setup(seed)
        for subject, dates in spec['targets'].items():
            decoder = build_decoder(spec['architecture'] == 'Fogg MU5', stats, subject, torch.device('cuda'))
            for day in dates[:1] if args.first_day else dates:
                try:
                    test = load_subject(subject, data[subject][day]['test'])
                    normalize(test, *stats[subject])
                    replay(scenario, subject, day, seed, history, stats, history_hash, decoder, test)
                except (OSError, KeyError, RuntimeError, ValueError) as error:
                    failures += 1
                    print(f'FAILED {scenario} {subject} {day} {seed}: {error}', flush=True)
    return bool(failures)


def export():
    records, summary, pending = [], Counter(), []
    for scenario, spec in read(OUT / 'protocol.json')['scenarios'].items():
        for subject, dates in spec['targets'].items():
            for day in dates:
                for seed in SEEDS:
                    for strategy in STRATEGIES:
                        control = BASELINES[strategy]
                        baseline = read(baseline_file(scenario, subject, seed, day, control))
                        for method in METHODS:
                            path, _, audit_path = condition_paths(scenario, subject, seed, day, strategy, method)
                            audit = read(audit_path) if audit_path.is_file() else None
                            saved = read(path)
                            verified = bool(audit and audit['metrics_sha256'] == digest(path))
                            if not verified:
                                pending.append((scenario, subject, day, seed, strategy, method))
                            summary[scenario, subject, strategy, method, 'saved'] += 1
                            summary[scenario, subject, strategy, method, 'verified'] += int(verified)
                            for split in SPLITS:
                                result = saved[split]
                                reference = baseline[split]['per']
                                records.append(dict(scenario=scenario, architecture=spec['architecture'], subject=subject,
                                                    history_days=len(spec['history'][subject]), day=day,
                                                    calibration_trials=saved['train']['trials'], seed=seed,
                                                    strategy=strategy, method=method, control=control, split=split,
                                                    **{name: result[name] for name in SCORES[:8]}, control_per=reference,
                                                    gain_pp=reference - result['per'], optimizer_steps=saved.get('optimizer_steps'),
                                                    control_optimizer_steps=baseline.get('optimizer_steps'),
                                                    selected_epoch=saved['selected_epoch'], test_replayed=verified,
                                                    identical_frames=audit['identical_frames'] if verified else None,
                                                    result_file=str(path)))
    report = ROOT / 'report'
    report.mkdir(parents=True, exist_ok=True)
    write_csv(report / 'by_seed.csv', records,
              (*KEYS, 'seed', *SCORES, 'test_replayed', 'identical_frames', 'result_file'))
    confirmed = [{k: row[k] for k in (*KEYS, 'seed', *SCORES)} for row in records if row['test_replayed']]
    write_csv(report / 'reproduced_by_day.csv', aggregate(confirmed, KEYS, SCORES),
              (*KEYS, 'n_seeds', 'seeds', *(f'{score}_{stat}' for score in SCORES for stat in ('mean', 'sd'))))
    with (report / 'pending.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('scenario', 'subject', 'day', 'seed', 'strategy', 'method'))
        writer.writerows(pending)
    coverage = [dict(scenario=sc, subject=sub, strategy=st, method=m, saved=summary[sc, sub, st, m, 'saved'],
                     verified=summary[sc, sub, st, m, 'verified'])
                for sc, sub, st, m, status in sorted(summary) if status == 'saved']
    write_json(report / 'coverage.json', {'conditions_total': len(records) // len(SPLITS),
                                        'pending_replay': len(pending), 'coverage': coverage})
    print(f'{len(records) // len(SPLITS)} saved, {len(pending)} pending replay', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('audit', 'export'))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--worker', type=int, default=0)
    parser.add_argument('--scenario')
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--first-day', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.worker < args.workers:
        parser.error('Worker index must be between zero and workers - 1')
    if args.action == 'audit':
        return audit(args)
    export()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
