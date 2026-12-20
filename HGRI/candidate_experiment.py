import argparse
import hashlib
import json
import random
import time

import torch
from rapidfuzz.distance import Levenshtein

from candidate_interventions import AdaptedDecoder, COMBINED, FROZEN, GEOMETRY, JOINT, LATER, METHOD_NAMES, STATISTICAL, covariance, moments
from candidate_geometry import riemann_reference
from experiment1_base import normalize, run_epoch, setup, write_json
from experiment1_extension import (OUT as EXTENSION, LEGACY, SPLITS, SEEDS, BATCH_SIZE, EPOCHS, build_decoder,
                                   cloned_state, history_folder, legacy_result, load_subject, make_plan,
                                   run_folder, save_checkpoint, write_csv, aggregate, eligible_fogg)

OUTPUT = EXTENSION.parent / 'candidate_interventions'
CONTROLS = ('A0', 'B2', 'B2-matched')
WAVE_PATHS = {2: 'geometry_nhs', 3: 'cycle_gan', 4: 'riemann_rotation', 5: 'combinations'}


def condition_methods(joint, wave=1):
    if wave == 5:
        return [('control', 'A0'), ('control', 'B2')] + [
            ('E1', method) for method in ('I01', 'I06-middle', 'I12', *COMBINED)]
    if wave == 4:
        return [('control', 'A0'), ('control', 'B2'), ('E1', 'I03-rotate')]
    if wave == 3:
        return [('control', 'A0'), ('control', 'B2'), ('E1', 'I09')]
    if wave == 2:
        return ([('control', 'A0'), ('control', 'B2'), ('control', 'B2-matched')]
                + [('E1', method) for method in LATER] + [('E5', 'I05')])
    return ([('control', method) for method in CONTROLS]
            + [('E1', method) for method in FROZEN if method != 'I07' or not joint]
            + [('E5', method) for method in JOINT])


def baseline_file(scenario, subject, seed, day, method):
    if scenario in LEGACY and method != 'B2-matched':
        return legacy_result(subject, seed, day, 'control', method)
    path = run_folder(EXTENSION, scenario, subject, seed, day) / 'control' / method / 'metrics.json'
    if not path.is_file():
        candidate = run_folder(OUTPUT, scenario, subject, seed, day) / 'control' / method / 'metrics.json'
        if (candidate.parent / 'independent_audit.json').is_file() and candidate.is_file():
            return candidate
    return path


def configure(model, method, strategy):
    model.requires_grad_(False).eval()
    train_decoder = strategy == 'E5' or method in ('B2', 'B2-matched')
    if train_decoder:
        model.decoder.requires_grad_(True)
    if method == 'I13':
        model.head.requires_grad_(True)
    local = []
    for name in ('bias', 'gain'):
        value = getattr(model, name, None)
        if value is not None:
            local.append(value.requires_grad_(True))
    if method == 'I05':
        for name, parameter in model.named_parameters():
            if not name.startswith('decoder.'):
                local.append(parameter.requires_grad_(True))
    base = [parameter for parameter in model.decoder.parameters() if parameter.requires_grad]
    groups = []
    if base:
        groups.append(dict(params=base, lr=1e-4))
    if local:
        groups.append(dict(params=local, lr=3e-3))
    return groups, train_decoder


def fit(model, data, groups, train_decoder, device, seed, limit, patience):
    optimizer = torch.optim.AdamW(groups, weight_decay=0)
    trajectory = []
    best = (float('inf'), float('inf'))
    for epoch in range(limit + 1):
        training = None
        if epoch:
            model.train(train_decoder)
            if patience is None:
                random.seed(seed + epoch)
            training, _ = run_epoch(model, data['train'], device, BATCH_SIZE, optimizer)
        model.eval()
        validation, _ = run_epoch(model, data['val'], device, 1)
        trajectory.append(dict(epoch=epoch, train=training, val=validation))
        score = (validation['per'], validation['ctc'])
        if score < best:
            best, selected, weights = score, epoch, cloned_state(model)
        if patience is not None and epoch - selected >= patience:
            break
    model.load_state_dict(weights)
    return selected, trajectory


def verify_test(model, data, device, folder, metrics, changed):
    state = torch.load(folder / 'weights.pt', map_location='cpu', weights_only=True)
    if set(state) != set(changed) or set(state) - set(model.state_dict()):
        raise ValueError(f'Unexpected checkpoint keys: {folder}')
    model.load_state_dict(state, strict=False)
    reproduced, predictions = run_epoch(model.eval(), data, device, 1, save_output=True)
    original = json.loads((folder / 'test_predictions.json').read_text())
    if predictions != original or len(predictions) != len(data):
        raise ValueError(f'Checkpoint test predictions differ: {folder}')
    edits = sum(Levenshtein.distance(item['reference'], item['hypothesis']) for item in predictions)
    tokens = sum(len(item['reference']) for item in predictions)
    if 100 * edits / tokens != metrics['per'] or reproduced != metrics:
        raise ValueError(f'Checkpoint test metrics differ: {folder}')
    return dict(test_trials=len(predictions), reference_tokens=tokens, errors=edits, per=reproduced['per'])


def digest(path):
    with path.open('rb') as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1048576), b''):
            result.update(block)
        return result.hexdigest()


def history_statistics(subject, scenario, days, stats, device, smoke):
    history = [row for day in scenario['history'][subject] for row in days[subject][day]['train']]
    center, scale = stats[subject]
    total = None
    for start in range(0, len(history) if not smoke else 1, 192):
        subset = history[start:start + (16 if smoke else 192)]
        examples = load_subject(subject, subset)
        if scenario['architecture'] == 'Fogg MU5' and not smoke:
            examples = [example for example in examples if eligible_fogg(example)]
        if not examples:
            continue
        normalize(examples, center, scale)
        current = moments(examples, device, covariance=True)
        total = current if total is None else tuple(left + right for left, right in zip(total, current))
    return total


def cycle_history(subject, scenario, days, stats, smoke):
    samples = []
    rng = random.Random(42)
    for day in scenario['history'][subject]:
        records = days[subject][day]['train']
        subset = rng.sample(records, min(len(records), 1 if smoke else 64))
        examples = load_subject(subject, subset)
        if scenario['architecture'] == 'Fogg MU5':
            examples = [example for example in examples if eligible_fogg(example)]
        normalize(examples, *stats[subject])
        for signal, _, _ in examples:
            frame_ids = rng.sample(range(len(signal)), min(len(signal), 16 if smoke else 64))
            samples.append(signal[frame_ids])
    return torch.cat(samples)


def audit_parameters(model, initial):
    current = model.state_dict()
    allowed = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if model.method == 'I07' or model.decoder.training or any(name.startswith('decoder.') for name in allowed) and model.method != 'I13':
        allowed.update(name for name in current if name.endswith(('running_mean', 'running_var', 'num_batches_tracked')))
    if model.method in ('I01', 'I02', *GEOMETRY, *COMBINED):
        allowed.update(name for name, _ in model.named_buffers() if not name.startswith('decoder.'))
    changes = [name for name, value in current.items() if not torch.equal(value.cpu(), initial[name])]
    if set(changes) - allowed:
        raise ValueError(f'Unintended state changes: {set(changes) - allowed}')
    return dict(changed=changes, allowed=sorted(allowed))


def run_condition(root, key, subject, day, seed, scenario, records, checkpoint, stats, history, device, smoke,
                  wave=1, reference=None):
    setup(seed)
    output = run_folder(root, key, subject, seed, day)
    joint = scenario['architecture'] == 'Fogg MU5'
    data = {split: load_subject(subject, records[split][:32 if wave == 4 and split == 'train' else 8]
                               if smoke else records[split]) for split in SPLITS}
    for examples in data.values():
        normalize(examples, *stats[subject])
    available = {}
    if not smoke:
        recorded = baseline_file(key, subject, seed, day, 'A0')
        if recorded.is_file():
            decoder = build_decoder(joint, stats, subject, device)
            decoder.load_state_dict(checkpoint['model'])
            validation, _ = run_epoch(decoder.eval(), data['val'], device, 1)
            prior = json.loads(recorded.read_text())['val']
            if any(validation[metric] != prior[metric] for metric in ('per', 'trials', 'reference_tokens', 'insertion', 'deletion', 'substitution')):
                raise ValueError(f'Historical decoder does not reproduce A0 validation: {key} {subject} {day} {seed}')
    for strategy, method in condition_methods(joint, wave):
        folder = output / strategy / method
        report = folder / 'metrics.json'
        if report.exists():
            available[method] = json.loads(report.read_text())
            continue
        source = baseline_file(key, subject, seed, day, method)
        if strategy == 'control' and source.exists() and not smoke:
            available[method] = json.loads(source.read_text())
            continue
        decoder = build_decoder(joint, stats, subject, device)
        decoder.load_state_dict(checkpoint['model'])
        setup(seed)
        model = AdaptedDecoder(decoder, method, len(stats[subject][0])).to(device)
        groups, train_decoder = configure(model, method, strategy)
        initial = cloned_state(model)
        selected, trajectory = 0, []
        started = time.monotonic()
        geometry = {}
        cycle_details = {}
        if method in STATISTICAL:
            model.fit_statistics(data['train'], history, device)
        elif method in GEOMETRY:
            geometry = model.fit_geometry(data['train'], history, reference, device)
        elif method == 'I09':
            from candidate_cycle import fit_cycle

            selected, trajectory, cycle_details = fit_cycle(
                model, data['train'], history, lambda: run_epoch(model, data['val'], device, 1)[0],
                device, seed, smoke)
        elif groups:
            if method in COMBINED:
                model.fit_statistics(data['train'], history, device)
            fixed = strategy == 'E5' or method == 'B2-matched'
            epochs = available['B2']['trained_epochs'] + (1 if smoke else EPOCHS) if fixed else (1 if smoke else 40)
            if wave == 5 and strategy == 'E1':
                fixed, epochs = True, 1 if smoke else EPOCHS
            setup(seed)
            selected, trajectory = fit(model, data, groups, train_decoder, device, seed, epochs, None if fixed else 8)
        steps = sum(row['optimizer_steps'] if method == 'I09' else row['train']['optimizer_steps']
                    for row in trajectory[1:])
        if strategy == 'E5' and steps != available['B2-matched']['optimizer_steps']:
            raise ValueError(f'Unmatched optimizer budget for {key} {subject} {day} {seed} {method}')
        if method in COMBINED and steps != available[method.split('+')[1]]['optimizer_steps']:
            raise ValueError(f'Unmatched single-method optimizer budget for {key} {subject} {day} {seed} {method}')
        fit_seconds = time.monotonic() - started
        changes = audit_parameters(model, initial)
        if groups and selected and not changes['changed']:
            raise ValueError(f'Selected trained checkpoint has no state changes: {method}')
        folder.mkdir(parents=True, exist_ok=True)
        result = {}
        for split, examples in data.items():
            result[split], predictions = run_epoch(model.eval(), examples, device, 1, save_output=split == 'test')
            if split == 'test':
                write_json(folder / 'test_predictions.json', predictions)
        saved_state = cloned_state(model)
        save_checkpoint(folder / 'weights.pt', {name: saved_state[name] for name in changes['changed']})
        write_json(folder / 'trajectory.json', trajectory)
        reloaded = AdaptedDecoder(build_decoder(joint, stats, subject, device), method, len(stats[subject][0])).to(device)
        reloaded.load_state_dict(initial)
        write_json(folder / 'audit.json', {**changes, **verify_test(reloaded, data['test'], device, folder,
                                                                  result['test'], changes['changed'])})
        groups_summary = [dict(lr=group['lr'], parameters=sum(value.numel() for value in group['params'])) for group in groups]
        result.update(dict(scenario=key, subject=subject, day=day, seed=seed, strategy=strategy, method=method,
                           selected_epoch=selected, trained_epochs=max(0, len(trajectory) - 1), optimizer_steps=steps,
                           parameter_count=cycle_details.get('training_parameters', sum(group['parameters'] for group in groups_summary)),
                           optimizer_groups=groups_summary,
                           fitted_statistics={'I01': 2 * len(stats[subject][0]),
                                              **{item: 2 * len(stats[subject][0]) for item in COMBINED},
                                              'I02': len(stats[subject][0]) ** 2,
                                              'I04': len(stats[subject][0]) ** 2 + len(stats[subject][0]),
                                              'I03-center': 16 * len(stats[subject][0]) + 2 * 16 ** 2,
                                              'I03-scale': 16 * len(stats[subject][0]) + 2 * 16 ** 2 + 1,
                                              'I03-rotate': 16 * len(stats[subject][0]) + 2 * 16 ** 2 + 1 + 136 ** 2,
                                              'I07': sum(2 * module.num_features for module in model.modules()
                                                         if isinstance(module, torch.nn.BatchNorm1d))}.get(method, 0),
                           block_number=getattr(model, 'block_number', None), fit_seconds=fit_seconds, geometry=geometry,
                           seconds=time.monotonic() - started, target_labels=bool(groups) or method == 'I09',
                           cycle=cycle_details))
        write_json(report, result)
        available[method] = result
        print(json.dumps({key: result[key] for key in ('scenario', 'subject', 'day', 'seed', 'strategy', 'method', 'seconds')}
                         | {'test_per': result['test']['per'], 'steps': steps}), flush=True)


def load_history(key, scenario, seed):
    parent = history_folder(EXTENSION, key, seed)
    checkpoint_path = parent / 'best.pt'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if key in LEGACY:
        previous = json.loads((parent / 'protocol.json').read_text())
        if previous['history'] != scenario['history'][previous['subject']]:
            raise ValueError(f'History mismatch: {key} {seed}')
        stats = {previous['subject']: (checkpoint['center'], checkpoint['scale'])}
    else:
        stats = checkpoint['stats']
    return checkpoint_path, checkpoint, stats


def sweep(root, key, scenario, seed, days, smoke, wave=1):
    checkpoint_path, checkpoint, stats = load_history(key, scenario, seed)
    device = torch.device('cuda')
    provenance = root / 'provenance' / key / f'{seed}.json'
    provenance.parent.mkdir(parents=True, exist_ok=True)
    info = dict(base=str(checkpoint_path), sha256=digest(checkpoint_path), history=scenario['history'], seed=seed)
    if provenance.exists() and json.loads(provenance.read_text()) != info:
        raise ValueError(f'Historical checkpoint changed: {key} {seed}')
    write_json(provenance, info)
    for subject, targets in scenario['targets'].items():
        if wave == 3:
            history = cycle_history(subject, scenario, days, stats, smoke)
            for day in targets[:1] if smoke else targets:
                run_condition(root, key, subject, day, seed, scenario, days[subject][day], checkpoint,
                              stats, history, device, smoke, wave)
            continue
        cache = root / 'provenance' / key / f'{seed}_{subject}_moments.pt'
        if cache.exists():
            history = torch.load(cache, map_location='cpu', weights_only=True)
        else:
            count, sums, squares = history_statistics(subject, scenario, days, stats, device, smoke)
            history = (count, sums.cpu(), squares.cpu())
            save_checkpoint(cache, history)
        reference = None
        if wave in (2, 4):
            reference_file = cache.with_name(f'{seed}_{subject}_riemann.pt')
            if reference_file.exists():
                reference = torch.load(reference_file, map_location='cpu', weights_only=True)
            else:
                history_records = [row for day in scenario['history'][subject] for row in days[subject][day]['train']]
                sample_limit = (64 if wave == 4 else 16) if smoke else 512
                sampled = random.Random(42).sample(history_records, min(len(history_records), sample_limit))
                examples = load_subject(subject, sampled)
                if scenario['architecture'] == 'Fogg MU5':
                    examples = [example for example in examples if eligible_fogg(example)]
                normalize(examples, *stats[subject])
                _, vectors = torch.linalg.eigh(covariance(history).to(device))
                basis = vectors[:, -16:]
                center = torch.zeros(basis.shape[0], device=device, dtype=basis.dtype)
                if wave == 4:
                    from candidate_geometry import mean_and_dispersion, project_covariances, tangent_samples

                    covariances = project_covariances(examples, basis, center)
                    mean, dispersion = mean_and_dispersion(covariances)
                    reference = (basis, mean, dispersion, tangent_samples(covariances, mean))
                else:
                    reference = (basis, *riemann_reference(examples, basis, center))
                save_checkpoint(reference_file, tuple(value.cpu() for value in reference))
        for day in targets[:1] if smoke else targets:
            run_condition(root, key, subject, day, seed, scenario, days[subject][day], checkpoint,
                          stats, history, device, smoke, wave, reference)


def audit_sweep(root, key, scenario, seed, days, smoke, wave=1):
    checkpoint_path, checkpoint, stats = load_history(key, scenario, seed)
    provenance = json.loads((root / 'provenance' / key / f'{seed}.json').read_text())
    if digest(checkpoint_path) != provenance['sha256']:
        raise ValueError(f'History checkpoint checksum changed: {key} {seed}')
    setup(seed)
    device = torch.device('cuda')
    joint = scenario['architecture'] == 'Fogg MU5'
    verified = 0
    for subject, targets in scenario['targets'].items():
        for day in targets[:1] if smoke else targets:
            records = days[subject][day]['test']
            data = load_subject(subject, records[:8] if smoke else records)
            normalize(data, *stats[subject])
            output = run_folder(root, key, subject, seed, day)
            for strategy, method in condition_methods(joint, wave):
                folder = output / strategy / method
                report = folder / 'metrics.json'
                if strategy == 'control' and not report.is_file():
                    continue
                result = json.loads(report.read_text())
                prior = json.loads((folder / 'audit.json').read_text())
                decoder = build_decoder(joint, stats, subject, device)
                decoder.load_state_dict(checkpoint['model'])
                setup(seed)
                model = AdaptedDecoder(decoder, method, len(stats[subject][0])).to(device)
                verified_metrics = verify_test(model, data, device, folder, result['test'], prior['changed'])
                if strategy == 'E5':
                    control = output / 'control/B2-matched/metrics.json'
                    if not control.is_file():
                        control = baseline_file(key, subject, seed, day, 'B2-matched')
                    if json.loads(control.read_text())['optimizer_steps'] != result['optimizer_steps']:
                        raise ValueError(f'Unmatched E5 optimizer budget: {folder}')
                if method in COMBINED:
                    control = output / 'E1' / method.split('+')[1] / 'metrics.json'
                    if json.loads(control.read_text())['optimizer_steps'] != result['optimizer_steps']:
                        raise ValueError(f'Unmatched single-method optimizer budget: {folder}')
                write_json(folder / 'independent_audit.json', {**verified_metrics, 'history_sha256': provenance['sha256'],
                                                              'delta_sha256': digest(folder / 'weights.pt')})
                verified += 1
    print(f'{key} seed={seed}: independently reproduced {verified} saved checkpoints', flush=True)


def summarize(protocol, root, wave):
    results, pending = [], []
    keys = ('scenario', 'architecture', 'subject', 'day', 'strategy', 'method', 'method_name', 'split')
    fields = ('per', 'ctc', 'trials', 'insertion', 'deletion', 'substitution', 'ctc_infeasible',
              'reference_tokens', 'gain_pp', 'control_per', 'parameters', 'fit_seconds', 'total_seconds', 'optimizer_steps')
    for key, scenario in protocol['scenarios'].items():
        methods = condition_methods(scenario['architecture'] == 'Fogg MU5', wave)
        for subject, targets in scenario['targets'].items():
            for day in targets:
                for seed in SEEDS:
                    available = {}
                    for strategy, method in methods:
                        path = run_folder(root, key, subject, seed, day) / strategy / method / 'metrics.json'
                        if not path.exists() and strategy == 'control':
                            path = baseline_file(key, subject, seed, day, method)
                        if path.is_file():
                            available[strategy, method] = json.loads(path.read_text())
                        else:
                            pending.append([key, subject, day, seed, strategy, method])
                    for (strategy, method), result in available.items():
                        baseline = {'E1': 'A0', 'E5': 'B2-matched'}.get(strategy)
                        control = available.get(('control', baseline))
                        for split in SPLITS:
                            row = dict(scenario=key, architecture=scenario['architecture'], subject=subject,
                                       day=day, seed=seed, strategy=strategy, method=method,
                                       method_name=METHOD_NAMES.get(method, method), split=split)
                            row.update({metric: result[split].get(metric) for metric in fields})
                            row.update(control_per=control[split]['per'] if control else None,
                                       parameters=result.get('parameter_count'), optimizer_steps=result.get('optimizer_steps'),
                                       fit_seconds=result.get('fit_seconds', result.get('calibration_seconds')),
                                       total_seconds=result.get('total_seconds', result.get('seconds')),
                                       target_labels=strategy == 'E5' or method not in ('A0', *STATISTICAL, *GEOMETRY),
                                       fitted_statistics=result.get('fitted_statistics'), control=baseline)
                            if control:
                                row['gain_pp'] = row['control_per'] - row['per']
                            results.append(row)
    folder = root / 'summary'
    folder.mkdir(exist_ok=True)
    keys += ('control', 'target_labels')
    fields += ('fitted_statistics',)
    write_csv(folder / 'by_seed.csv', results, (*keys, 'seed', *fields))
    write_csv(folder / 'by_day.csv', aggregate(results, keys, fields),
              (*keys, 'n_seeds', 'seeds', *(f'{metric}_{stat}' for metric in fields for stat in ('mean', 'sd'))))
    write_json(folder / 'coverage.json', dict(completed=len(results) // len(SPLITS), pending=pending))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('run', 'audit', 'summary'))
    parser.add_argument('--scenario')
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--wave', type=int, choices=(1, 2, 3, 4, 5), default=1)
    args = parser.parse_args()
    days, protocol = make_plan()
    if protocol != json.loads((EXTENSION / 'protocol.json').read_text()):
        raise ValueError('Candidate sweep data differs from the extension protocol')
    root = OUTPUT / WAVE_PATHS[args.wave] if args.wave in WAVE_PATHS else OUTPUT
    root = root / 'smoke' if args.smoke else root
    if args.action == 'summary':
        summarize(protocol, root, args.wave)
        return
    if args.scenario not in protocol['scenarios'] or args.seed is None:
        parser.error('run requires --scenario and --seed')
    parent = history_folder(EXTENSION, args.scenario, args.seed)
    if not (parent / 'finished.json').is_file():
        raise FileNotFoundError(parent / 'finished.json')
    task = audit_sweep if args.action == 'audit' else sweep
    task(root, args.scenario, protocol['scenarios'][args.scenario], args.seed, days, args.smoke, args.wave)


if __name__ == '__main__':
    main()
