import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import random
import statistics
import time
from collections import defaultdict
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from cross_subject.data import PhonemeTokenizer, _clean_sentence
from experiment1_base import PROJECT, SOURCE, decode_model, load_trials, normalize, partitions, run_epoch, setup, training_stats, trial_id, write_json
from experiment1_calibrate import CONTROLS, HIGH, LOW, Intervention, grid_search
from experiment1_e3 import BATCH_SIZE, EPOCHS, SEEDS
from experiment1_e45 import INTERVENTIONS

RUN = PROJECT / 'HGRI/experiment1'
OUT = RUN.parent / 'experiment1_extension'
BIT = PROJECT / 'bit_repro'
FOGG = BIT / 'research/P05/fogg_mu5_su2/code/model.py'
SENTENCES = BIT / 'research/P04/t16_v2/sentence_ctc'
REFERENCE = BIT / 'research/P04/reference_index.jsonl'
VOCAB = SOURCE / 'configs/phoneme_vocab.json'
SPLITS = ('train', 'val', 'test')
HISTORIES = {'t12': (7, 15, 21), 't15': (15, 30, 42), 't17': (4, 7)}
LEGACY = {'t12_h15', 't15_h30'}
METHODS = tuple(('control' if method in ('A0', 'B2', 'T1-roundtrip') else 'E1', method)
                for method in LOW + HIGH + CONTROLS) + (('control', 'B2-matched'),) + tuple(
                    ('E5', method) for method in INTERVENTIONS)


def rows(path):
    with path.open(encoding='utf-8') as stream:
        yield from map(json.loads, stream)


def t17_days():
    sources = [row for split in SPLITS for row in rows(SENTENCES / f'source_{split}.jsonl')
               if row['subject'] == 't17']
    identifiers = {row['id'] for row in sources}
    if len(identifiers) != len(sources):
        raise ValueError('Duplicate T17 trial')
    texts = {row['id']: row['text'] for row in rows(REFERENCE) if row['id'] in identifiers}
    blocks = defaultdict(lambda: defaultdict(list))
    for row in sources:
        if (row['dataset'], row['bin_ms'], row['channels']) != ('jude2026', 20, 256):
            raise ValueError(f"Unexpected T17 data source: {row['id']}")
        blocks[f"t17.{row['session'].replace('-', '.')}"][row['block']].append({**row, 'text': texts[row['id']]})
    if len(blocks) != 9:
        raise ValueError('Expected nine T17 sentence days')
    days = {}
    for day, groups in sorted(blocks.items()):
        generator = random.Random(f'42:{day}')
        order = sorted(groups)
        generator.shuffle(order)
        if len(order) == 2:
            held = sorted(groups[order[1]], key=lambda row: row['id'])
            generator.shuffle(held)
            middle = len(held) // 2
            days[day] = dict(train=groups[order[0]], val=held[:middle], test=held[middle:])
        else:
            size = max(1, round(len(order) * 0.2))
            selections = (order[2 * size:], order[:size], order[size:2 * size])
            days[day] = {split: [row for block in selected for row in groups[block]]
                         for split, selected in zip(SPLITS, selections)}
    return days


def make_plan():
    days = {subject: partitions(subject)[0] for subject in ('t12', 't15')}
    days['t17'] = t17_days()
    dates = {subject: sorted(items) for subject, items in days.items()}
    scenarios = {}
    for subject, ordered in dates.items():
        for size in HISTORIES[subject]:
            targets = ordered[size:]
            if (subject, size) == ('t12', 7):
                targets = ordered[7:14] + ordered[-3:]
            elif (subject, size) == ('t15', 15):
                targets = ordered[15:30] + ordered[-3:]
            scenarios[f'{subject}_h{size}'] = dict(history={subject: ordered[:size]},
                                                   targets={subject: targets}, architecture='Conformer')
    scenarios['joint_fogg'] = dict(history={subject: ordered[:-2] for subject, ordered in dates.items()},
                                   targets={subject: ordered[-2:] for subject, ordered in dates.items()},
                                   architecture='Fogg MU5')
    for scenario in scenarios.values():
        scenario['excluded'] = {}
        for subject, targets in scenario['targets'].items():
            missing = {day: [split for split in SPLITS if not days[subject][day].get(split)] for day in targets}
            scenario['excluded'][subject] = {day: gaps for day, gaps in missing.items() if gaps}
            scenario['targets'][subject] = [day for day in targets if not missing[day]]
            if set(targets) & set(scenario['history'][subject]):
                raise ValueError(f'{subject} target dates overlap history')
    counts, hashes = {}, {}
    for subject, items in days.items():
        for day, groups in items.items():
            identities = {split: [row['id'] if subject == 't17' else trial_id(row) for row in groups.get(split, [])]
                          for split in SPLITS}
            flat = [identifier for group in identities.values() for identifier in group]
            if len(set(flat)) != len(flat):
                raise ValueError(f'Trial appears twice on {day}')
            counts[day] = {split: len(group) for split, group in identities.items()}
            hashes[day] = hashlib.sha256(json.dumps(identities).encode()).hexdigest()
    return days, dict(scenarios=scenarios, dates=dates, counts=counts, split_hashes=hashes, seeds=list(SEEDS),
                      fogg_sha256=hashlib.sha256(FOGG.read_bytes()).hexdigest())


@lru_cache(maxsize=1)
def t17_encoder():
    return lru_cache(maxsize=None)(PhonemeTokenizer(VOCAB).encode)


def load_subject(subject, records):
    if subject != 't17':
        return load_trials(records)
    encode = t17_encoder()
    examples = []
    for row in records:
        signal = np.load(BIT / row['feature_path'], allow_pickle=False)
        if signal.shape != (row['n_bins'], row['channels']) or not np.isfinite(signal).all():
            raise ValueError(f"Invalid T17 feature: {row['id']}")
        examples.append((torch.from_numpy(signal.astype(np.float32, copy=False)),
                         torch.from_numpy(encode(_clean_sentence(row['text']))), row['id']))
    return examples


@lru_cache(maxsize=1)
def fogg_decoder():
    spec = importlib.util.spec_from_file_location('fogg_mu5_model', FOGG)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Decoder


class FoggInput(nn.Module):
    def __init__(self, channels, subject):
        super().__init__()
        self.decoder = fogg_decoder()(channels)
        self.subject = subject

    def forward_with_lengths(self, inputs, lengths):
        items = [(signal[:size], None) for signal, size in zip(inputs, lengths.tolist())]
        result = self.decoder([(self.subject, items)])
        return result['logits'], result['lengths'].cpu()


def save_checkpoint(path, contents):
    temp = path.with_suffix('.tmp')
    torch.save(contents, temp)
    os.replace(temp, path)


def cloned_state(module):
    return {name: tensor.detach().cpu().clone() for name, tensor in module.state_dict().items()}


def history_folder(root, key, seed):
    if root == OUT and key in LEGACY:
        return RUN / 'base' / key.split('_')[0] / str(seed)
    return root / 'base' / key / str(seed)


def build_decoder(joint, stats, subject, device):
    if joint:
        return FoggInput({name: len(values[0]) for name, values in stats.items()}, subject).to(device)
    return decode_model(len(stats[subject][0]), device)


def eligible_fogg(example):
    signal, label, _ = example
    minimum = len(label) + int((label[1:] == label[:-1]).sum())
    return (len(signal) + 4) // 5 >= minimum


def joint_epoch(model, train, optimizer, steps):
    total = 0.0
    for _ in range(steps):
        groups = [(subject, random.choices(examples, k=8)) for subject, examples in train.items()]
        inputs = [(subject, [(signal, label.tolist()) for signal, label, _ in examples])
                  for subject, examples in groups]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = model.decoder(inputs, loss=True)['loss']
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite joint history CTC')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        total += float(loss.detach())
    return {'optimizer_steps': steps, 'ctc_with_auxiliary_losses': total / steps}


def train_history(root, key, seed, scenario, days, smoke):
    output = history_folder(root, key, seed)
    if (output / 'finished.json').exists():
        return
    if root == OUT and key in LEGACY:
        raise FileNotFoundError(output / 'finished.json')
    output.mkdir(parents=True, exist_ok=True)
    setup(seed)
    device = torch.device('cuda')
    train, val, stats = {}, {}, {}
    joint = scenario['architecture'] == 'Fogg MU5'
    exclusions = {}
    for subject, history in scenario['history'].items():
        for split, storage in [('train', train), ('val', val)]:
            records = [row for day in history for row in days[subject][day][split]]
            if split == 'val' and os.environ.get('HGRI_EXTRA_VALIDATION_DAY') in history:
                records.extend(days[subject][os.environ.get('HGRI_EXTRA_VALIDATION_DAY')]['test'])
            storage[subject] = load_subject(subject, records[:32] if smoke else records)
        if joint:
            exclusions[subject] = [example[2] for example in train[subject] if not eligible_fogg(example)]
            train[subject] = [example for example in train[subject] if eligible_fogg(example)]
        stats[subject] = training_stats(train[subject])
        normalize(train[subject], *stats[subject])
        normalize(val[subject], *stats[subject])
    write_json(output / 'data.json', {'history': scenario['history'], 'excluded_ctc_train': exclusions,
               'counts': {split: {subject: len(data) for subject, data in storage.items()}
                          for split, storage in [('train', train), ('val', val)]}})
    subject = next(iter(train))
    model = build_decoder(joint, stats, subject, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-5)
    best, best_epoch, steps = float('inf'), 0, 0
    started = time.monotonic()
    for epoch in range(1, 2 if smoke else 81):
        tick = time.monotonic()
        model.train()
        if joint:
            training = joint_epoch(model, train, optimizer, math.ceil(sum(map(len, train.values())) / 24))
        else:
            training, _ = run_epoch(model, train[subject], device, 16, optimizer)
        steps += training['optimizer_steps']
        model.eval()
        validations = {}
        for name, examples in val.items():
            if joint:
                model.subject = name
            validations[name], _ = run_epoch(model, examples, device, 1)
        score = statistics.mean(metrics['per'] for metrics in validations.values())
        if score < best:
            best, best_epoch = score, epoch
            save_checkpoint(output / 'best.pt', dict(model=cloned_state(model), stats=stats, epoch=epoch, val=validations))
        print(json.dumps(dict(scenario=key, seed=seed, epoch=epoch, steps=steps, train=training,
                              val=validations, seconds=round(time.monotonic() - tick, 2))), flush=True)
        if epoch - best_epoch >= 12 or steps >= 20000:
            break
    write_json(output / 'finished.json', dict(best_epoch=best_epoch, best_val_per=best, trained_epochs=epoch,
               optimizer_steps=steps, seconds=time.monotonic() - started))


def fit(model, intervention, data, device, seed, update_model, epochs, patience=None, *, intervention_lr=3e-3):
    model.requires_grad_(update_model)
    groups = []
    if update_model:
        groups.append({'params': model.parameters(), 'lr': 1e-4})
    if intervention is not None:
        groups.append({'params': intervention.parameters(), 'lr': intervention_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=0)
    best = (float('inf'), float('inf'))
    trajectory = []
    for epoch in range(epochs + 1):
        training = None
        if epoch:
            model.train(update_model)
            if patience is None:
                random.seed(seed + epoch)
            training, _ = run_epoch(model, data['train'], device, BATCH_SIZE, optimizer, intervention)
        model.eval()
        validation, _ = run_epoch(model, data['val'], device, 1, intervention=intervention)
        trajectory.append(dict(epoch=epoch, train=training, val=validation))
        score = (validation['per'], validation['ctc'])
        if score < best:
            best, best_epoch = score, epoch
            decoder_state = cloned_state(model) if update_model else None
            input_state = cloned_state(intervention) if intervention is not None else None
        if patience is not None and epoch - best_epoch >= patience:
            break
    if decoder_state is not None:
        model.load_state_dict(decoder_state)
    if input_state is not None:
        intervention.load_state_dict(input_state)
    return best_epoch, trajectory


def legacy_result(subject, seed, day, strategy, method):
    if strategy == 'E5':
        return RUN / 'e45/runs' / subject / str(seed) / day / strategy / method / 'metrics.json'
    if method == 'continue_B2':
        return RUN / 'e3/runs' / subject / str(seed) / day / method / 'metrics.json'
    return RUN / 'calibration' / subject / str(seed) / day / method / 'metrics.json'


def run_folder(root, key, subject, seed, day):
    return root / 'runs' / key / subject / str(seed) / day


def calibrate_day(root, key, subject, seed, day, scenario, records, smoke):
    output = run_folder(root, key, subject, seed, day)
    legacy = root == OUT and key in LEGACY
    methods = METHODS if not legacy else (('control', 'B2-matched'),)
    if smoke:
        methods = (('control', 'A0'), ('E1', 'T1'), ('control', 'B2'), ('control', 'B2-matched'), ('E5', 'T2'))
    if all((output / strategy / method / 'metrics.json').exists() for strategy, method in methods):
        return
    parent = history_folder(root, key, seed)
    if not (parent / 'finished.json').is_file():
        raise FileNotFoundError(parent / 'finished.json')
    if legacy and json.loads((parent / 'protocol.json').read_text())['history'] != scenario['history'][subject]:
        raise ValueError(f'Legacy historical dates differ for {key}')
    checkpoint = torch.load(parent / 'best.pt', map_location='cpu', weights_only=True)
    stats = {subject: (checkpoint['center'], checkpoint['scale'])} if legacy else checkpoint['stats']
    device = torch.device('cuda')
    model = build_decoder(scenario['architecture'] == 'Fogg MU5', stats, subject, device)
    data = {split: load_subject(subject, records[split][:8] if smoke else records[split]) for split in SPLITS}
    for examples in data.values():
        normalize(examples, *stats[subject])
    available = {}
    if legacy:
        available['control', 'B2'] = json.loads(legacy_result(subject, seed, day, 'control', 'B2').read_text())
    for strategy, method in methods:
        folder = output / strategy / method
        report = folder / 'metrics.json'
        if report.is_file():
            available[strategy, method] = json.loads(report.read_text())
            continue
        folder.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        setup(seed)
        model.load_state_dict(checkpoint['model'])
        model.requires_grad_(False).eval()
        update_model = strategy == 'E5' or method in ('B2', 'B2-matched')
        intervention = None
        if not update_model or strategy == 'E5':
            if method != 'A0':
                intervention = Intervention(method, len(stats[subject][0])).to(device)
        selected, trajectory = 0, []
        if method == 'T1':
            grid = grid_search(model, intervention, data['train'], data['val'], device, available['control', 'A0'])
            write_json(folder / 'grid.json', grid)
        elif method == 'T1-roundtrip':
            intervention.alpha = available['E1', 'T1']['parameters']['alpha']
        elif method != 'A0':
            if strategy == 'E5' or method == 'B2-matched':
                epochs = available['control', 'B2']['trained_epochs'] + (1 if smoke else EPOCHS)
                patience = None
            else:
                epochs, patience = (1 if smoke else 40), 8
            selected, trajectory = fit(model, intervention, data, device, seed, update_model, epochs, patience)
            write_json(folder / 'trajectory.json', trajectory)
        updates = sum(entry['train']['optimizer_steps'] for entry in trajectory[1:])
        if strategy == 'E5' and updates != available['control', 'B2-matched']['optimizer_steps']:
            raise ValueError(f'E5 and decoder-only control update counts differ for {key} {day} {seed} {method}')
        if legacy:
            for candidate in INTERVENTIONS:
                prior = json.loads(legacy_result(subject, seed, day, 'E5', candidate).read_text())
                if updates != prior['optimizer_steps']:
                    raise ValueError(f'Legacy E5 update count differs for {key} {day} {seed} {candidate}')
        result = {}
        for split, examples in data.items():
            result[split], predictions = run_epoch(model, examples, device, 1, intervention=intervention, save_output=True)
            write_json(folder / f'{split}_predictions.json', predictions)
        if trajectory:
            weights = {}
            if update_model:
                weights['model'] = cloned_state(model)
            if intervention is not None:
                weights['intervention'] = cloned_state(intervention)
            save_checkpoint(folder / 'parameters.pt', weights)
        result.update(dict(scenario=key, subject=subject, day=day, seed=seed, strategy=strategy, method=method,
                           selected_epoch=selected, trained_epochs=max(0, len(trajectory) - 1), optimizer_steps=updates,
                           parameters=intervention.report_parameters() if intervention is not None else {},
                           parameter_count=(1 if method == 'T1' else sum(parameter.numel() for parameter in intervention.parameters())
                                            if intervention is not None else 0)
                           + (sum(parameter.numel() for parameter in model.parameters()) if update_model else 0),
                           seconds=time.monotonic() - started))
        write_json(report, result)
        available[strategy, method] = result
        print(json.dumps(dict(scenario=key, day=day, seed=seed, strategy=strategy, method=method,
                              test_per=result['test']['per'], steps=updates, seconds=round(result['seconds'], 2))), flush=True)


def write_csv(path, records, fields):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    os.replace(temporary, path)


def aggregate(records, keys, scores):
    grouped = defaultdict(list)
    for row in records:
        grouped[tuple(row[key] for key in keys)].append(row)
    for key, group in grouped.items():
        result = dict(zip(keys, key))
        result['n_seeds'] = len(group)
        result['seeds'] = ' '.join(str(row['seed']) for row in sorted(group, key=lambda row: row['seed']))
        for metric in scores:
            values = [row[metric] for row in group if row[metric] is not None]
            result[f'{metric}_mean'] = statistics.mean(values) if values else None
            result[f'{metric}_sd'] = statistics.stdev(values) if len(values) > 1 else None
        yield result


def export_results(protocol):
    results, pending = [], []
    keys = ('scenario', 'architecture', 'subject', 'day_number', 'day', 'strategy', 'method', 'split')
    scores = ('per', 'ctc', 'trials', 'reference_tokens', 'insertion', 'deletion', 'substitution',
              'ctc_infeasible', 'control_per', 'gain_pp')
    for key, scenario in protocol['scenarios'].items():
        methods = METHODS + ((('control', 'continue_B2'),) if key in LEGACY else ())
        for subject, dates in scenario['targets'].items():
            for day in dates:
                for seed in SEEDS:
                    available = {}
                    for strategy, method in methods:
                        if key in LEGACY and method != 'B2-matched':
                            path = legacy_result(subject, seed, day, strategy, method)
                        else:
                            path = run_folder(OUT, key, subject, seed, day) / strategy / method / 'metrics.json'
                        if path.is_file():
                            available[strategy, method] = json.loads(path.read_text())
                        else:
                            pending.append([key, subject, day, seed, strategy, method])
                    for (strategy, method), record in available.items():
                        baseline = {'E1': 'A0', 'E5': 'B2-matched'}.get(strategy)
                        comparison = available.get(('control', baseline))
                        for split in SPLITS:
                            row = dict(scenario=key, architecture=scenario['architecture'], subject=subject,
                                       day_number=protocol['dates'][subject].index(day) + 1, day=day,
                                       strategy=strategy, method=method, split=split, seed=seed)
                            row.update({metric: record[split].get(metric) for metric in scores})
                            if comparison:
                                row['control_per'] = comparison[split]['per']
                                row['gain_pp'] = row['control_per'] - row['per']
                            results.append(row)
    root = OUT / 'summary'
    root.mkdir(exist_ok=True)
    write_csv(root / 'by_seed.csv', results, (*keys, 'seed', *scores))
    write_csv(root / 'by_day.csv', aggregate(results, keys, scores),
              (*keys, 'n_seeds', 'seeds', *(f'{metric}_{stat}' for metric in scores for stat in ('mean', 'sd'))))
    cases = defaultdict(dict)
    pair_keys = ('subject', 'day_number', 'day', 'strategy', 'method', 'split')
    for row in results:
        cases[tuple(row[name] for name in (*pair_keys, 'seed'))][row['scenario']] = row
    pairs = []
    for identity, alternatives in cases.items():
        subject = identity[0]
        options = [f'{subject}_h{size}' for size in HISTORIES[subject]] + ['joint_fogg']
        for index, smaller in enumerate(options[:-1]):
            for larger in options[index + 1:]:
                if smaller not in alternatives or larger not in alternatives:
                    continue
                small, large = alternatives[smaller], alternatives[larger]
                gain_change = None
                if small['gain_pp'] is not None and large['gain_pp'] is not None:
                    gain_change = large['gain_pp'] - small['gain_pp']
                pair = dict(zip((*pair_keys, 'seed'), identity))
                pair.update(smaller=smaller, larger=larger, smaller_per=small['per'], larger_per=large['per'],
                            per_reduction_pp=small['per'] - large['per'], gain_change_pp=gain_change)
                pairs.append(pair)
    pair_keys += ('smaller', 'larger')
    pair_scores = ('smaller_per', 'larger_per', 'per_reduction_pp', 'gain_change_pp')
    write_csv(root / 'paired_history_by_seed.csv', pairs, (*pair_keys, 'seed', *pair_scores))
    write_csv(root / 'paired_history_by_day.csv', aggregate(pairs, pair_keys, pair_scores),
              (*pair_keys, 'n_seeds', 'seeds', *(f'{metric}_{stat}' for metric in pair_scores for stat in ('mean', 'sd'))))
    write_json(root / 'coverage.json', dict(completed=len(results) // len(SPLITS), pending=len(pending),
               missing_columns=['scenario', 'subject', 'day', 'seed', 'strategy', 'method'], missing=pending))
    print(f'{len(results) // len(SPLITS)} completed runs, {len(pending)} pending', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('plan', 'base', 'calibrate', 'summary'))
    parser.add_argument('--scenario')
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    days, protocol = make_plan()
    OUT.mkdir(exist_ok=True)
    path = OUT / 'protocol.json'
    if not path.exists():
        write_json(path, protocol)
    if protocol != json.loads(path.read_text()):
        raise ValueError('Protocol does not match previously recorded scenario and data split definitions')
    if args.action == 'plan':
        for key, scenario in protocol['scenarios'].items():
            print(key, {subject: len(dates) for subject, dates in scenario['history'].items()},
                  {subject: len(dates) for subject, dates in scenario['targets'].items()}, scenario['excluded'])
        return
    if args.action == 'summary':
        export_results(protocol)
        return
    if args.scenario not in protocol['scenarios'] or args.seed is None:
        parser.error('A valid --scenario and --seed are required for base and calibrate')
    scenario = protocol['scenarios'][args.scenario]
    root = OUT / 'smoke' if args.smoke else OUT
    if args.action == 'base':
        train_history(root, args.scenario, args.seed, scenario, days, args.smoke)
    else:
        for subject, dates in scenario['targets'].items():
            for day in dates[:1] if args.smoke else dates:
                calibrate_day(root, args.scenario, subject, args.seed, day, scenario, days[subject][day], args.smoke)


if __name__ == '__main__':
    main()
