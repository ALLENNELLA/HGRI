import argparse
import json
import math
import os
import random
import time

import torch

from experiment1_base import RUN, decode_model, load_trials, normalize, run_epoch, setup, write_json
from experiment1_calibrate import Intervention
from experiment1_e3 import BATCH_SIZE, EPOCHS, METHODS, cases


OUTPUT = RUN / 'e45'
STRATEGIES = ('E4', 'E5')
INTERVENTIONS = METHODS[1:]


def configure_stage(model, intervention, update_model, update_intervention):
    model.requires_grad_(update_model).train(update_model)
    intervention.requires_grad_(update_intervention).train(update_intervention)
    groups = []
    if update_model:
        groups.append({'params': model.parameters(), 'lr': 1e-4})
    if update_intervention:
        groups.append({'params': intervention.parameters(), 'lr': 3e-3})
    return torch.optim.AdamW(groups, weight_decay=0)


def snapshot(model, intervention):
    return {name: {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}
            for name, module in (('model', model), ('intervention', intervention))}


def train_strategy(model, intervention, datasets, device, strategy, seed, initial_epochs, total_epochs):
    steps_per_epoch = math.ceil(len(datasets['train']) / BATCH_SIZE)
    trajectory = []
    best_score = (float('inf'), float('inf'))
    optimizer = None
    updates = 0
    for epoch in range(total_epochs + 1):
        if epoch:
            update_model = strategy == 'E5' or epoch > initial_epochs
            update_intervention = strategy == 'E5' or epoch <= initial_epochs
            if epoch == 1 or (strategy == 'E4' and epoch == initial_epochs + 1):
                optimizer = configure_stage(model, intervention, update_model, update_intervention)
            model.train(update_model)
            random.seed(seed + epoch)
            train, _ = run_epoch(model, datasets['train'], device, BATCH_SIZE, optimizer, intervention)
            if train['optimizer_steps'] != steps_per_epoch or train['ctc_infeasible']:
                raise RuntimeError(f'Unexpected update count or CTC feasibility at epoch {epoch}: {train}')
            updates += train['optimizer_steps']
        else:
            train = None
        model.eval()
        validation, _ = run_epoch(model, datasets['val'], device, 1, intervention=intervention)
        trajectory.append({'epoch': epoch, 'optimizer_steps': updates, 'train': train, 'val': validation})
        score = (validation['per'], validation['ctc'])
        if (strategy == 'E5' or epoch > initial_epochs) and score < best_score:
            best_score = score
            best_epoch = epoch
            best_state = snapshot(model, intervention)
    model.load_state_dict(best_state['model'])
    intervention.load_state_dict(best_state['intervention'])
    return best_epoch, best_state, trajectory


def run_case(subject, seed, day, splits, strategy, smoke=False):
    output = OUTPUT / ('smoke' if smoke else 'runs') / subject / str(seed) / day / strategy
    if all((output / method / 'metrics.json').exists() for method in INTERVENTIONS):
        return
    baseline_path = RUN / 'calibration' / subject / str(seed) / day / 'B2' / 'metrics.json'
    baseline = json.loads(baseline_path.read_text())
    decoder_epochs = baseline['trained_epochs']
    if decoder_epochs < 1:
        raise ValueError(f'B2 must have run at least one training epoch: {baseline_path}')
    history = torch.load(RUN / 'base' / subject / str(seed) / 'best.pt', map_location='cpu', weights_only=True)
    center, scale = history['center'], history['scale']
    device = torch.device('cuda')
    setup(seed)
    model = decode_model(len(center), device)
    datasets = {split: load_trials(records) for split, records in splits.items()}
    for examples in datasets.values():
        normalize(examples, center, scale)
    initial_epochs = 1 if smoke else EPOCHS
    total_epochs = initial_epochs + (1 if smoke else decoder_epochs)

    for method in INTERVENTIONS:
        method_dir = output / method
        method_dir.mkdir(parents=True, exist_ok=True)
        report = method_dir / 'metrics.json'
        if report.exists():
            continue
        started = time.monotonic()
        setup(seed)
        model.load_state_dict(history['model'])
        intervention = Intervention(method, len(center)).to(device)
        best_epoch, state, trajectory = train_strategy(model, intervention, datasets, device, strategy, seed,
                                                       initial_epochs, total_epochs)
        metrics = {}
        for split, examples in datasets.items():
            metrics[split], predictions = run_epoch(model, examples, device, 1, intervention=intervention,
                                                    save_output=split == 'test')
            if split == 'test':
                write_json(method_dir / 'test_predictions.json', predictions)
        write_json(method_dir / 'trajectory.json', trajectory)
        torch.save(state, method_dir / 'checkpoint.tmp')
        os.replace(method_dir / 'checkpoint.tmp', method_dir / 'checkpoint.pt')
        metrics.update({'subject': subject, 'seed': seed, 'day': day, 'strategy': strategy, 'method': method,
                        'b2_selected_epoch': baseline['selected_epoch'], 'b2_trained_epochs': decoder_epochs,
                        'b2_test_per': baseline['test']['per'],
                        'epochs': total_epochs, 'optimizer_steps': trajectory[-1]['optimizer_steps'],
                        'selected_epoch': best_epoch, 'selected_steps': trajectory[best_epoch]['optimizer_steps'],
                        'intervention_only_epochs': initial_epochs if strategy == 'E4' else 0,
                        'parameters': intervention.report_parameters(), 'seconds': time.monotonic() - started})
        write_json(report, metrics)
        print(f'{subject} {day} seed {seed} {strategy} {method} '
              f'{metrics["optimizer_steps"]} updates, selected epoch {best_epoch}, '
              f'test PER {metrics["test"]["per"]:.3f}, {metrics["seconds"]:.1f}s', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--worker', type=int, default=0)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.worker < args.workers:
        parser.error('Worker index must be between zero and workers - 1')
    for index, (subject, seed, day, splits) in enumerate(cases()):
        for offset, strategy in enumerate(STRATEGIES):
            if args.smoke or (2 * index + offset) % args.workers == args.worker:
                run_case(subject, seed, day, splits, strategy, args.smoke)
        if args.smoke:
            break


if __name__ == '__main__':
    main()
