import argparse
import json
import math
import time

import torch

from experiment1_base import RUN, decode_model, load_trials, normalize, partitions, run_epoch, setup, write_json
from experiment1_calibrate import Intervention


OUTPUT = RUN / 'e3'
SEEDS = (42, 43, 44)
METHODS = ('continue_B2', 'T2', 'A4', 'A5', 'S3')
BATCH_SIZE = 8
EPOCHS = 16


def cases():
    for subject in ('t12', 't15'):
        days, _, future = partitions(subject)
        for day in future:
            if all(days[day][split] for split in ('train', 'val', 'test')):
                for seed in SEEDS:
                    yield subject, seed, day, days[day]


def fit(model, intervention, datasets, device, epochs, learning_rate, baseline_val):
    parameters = model if intervention is None else intervention
    optimizer = torch.optim.AdamW(parameters.parameters(), lr=learning_rate, weight_decay=0)
    best_score = (baseline_val['per'], baseline_val['ctc'])
    best_epoch = 0
    best_state = {key: value.detach().cpu().clone() for key, value in parameters.state_dict().items()}
    expected_steps = math.ceil(len(datasets['train']) / BATCH_SIZE)
    trajectory = []
    for epoch in range(1, epochs + 1):
        model.train(intervention is None)
        training, _ = run_epoch(model, datasets['train'], device, BATCH_SIZE, optimizer, intervention)
        if training['optimizer_steps'] != expected_steps or training['ctc_infeasible']:
            raise RuntimeError(f'Unequal optimization budget or CTC feasibility at epoch {epoch}: {training}')
        model.eval()
        validation, _ = run_epoch(model, datasets['val'], device, 1, intervention=intervention)
        trajectory.append({'epoch': epoch, 'train': training, 'val': validation})
        score = (validation['per'], validation['ctc'])
        if score < best_score:
            best_score = score
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in parameters.state_dict().items()}
    parameters.load_state_dict(best_state)
    return best_epoch, trajectory


def run_case(subject, seed, day, splits, output, epochs):
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = RUN / 'calibration' / subject / str(seed) / day / 'B2'
    checkpoint = torch.load(checkpoint_dir / 'parameters.pt', map_location='cpu', weights_only=True)
    baseline = json.loads((checkpoint_dir / 'metrics.json').read_text())
    history = torch.load(RUN / 'base' / subject / str(seed) / 'best.pt', map_location='cpu', weights_only=True)
    center, scale = history['center'], history['scale']
    device = torch.device('cuda')
    setup(seed)
    model = decode_model(len(center), device)
    datasets = {split: load_trials(records) for split, records in splits.items()}
    for examples in datasets.values():
        normalize(examples, center, scale)
    model.load_state_dict(checkpoint)
    model.eval().requires_grad_(False)
    for split in ('val', 'test'):
        metrics, _ = run_epoch(model, datasets[split], device, 1)
        for metric in ('per', 'reference_tokens', 'insertion', 'deletion', 'substitution'):
            if metrics[metric] != baseline[split][metric]:
                raise RuntimeError(f'B2 checkpoint does not reproduce {day} seed {seed} {split} {metric}')

    for method in METHODS:
        method_dir = output / method
        method_dir.mkdir(exist_ok=True)
        report = method_dir / 'metrics.json'
        if report.is_file():
            continue
        setup(seed)
        started = time.monotonic()
        model.load_state_dict(checkpoint)
        model.requires_grad_(method == 'continue_B2').eval()
        intervention = None if method == 'continue_B2' else Intervention(method, len(center)).to(device)
        learning_rate = 1e-4 if intervention is None else 3e-3
        parameters = model if intervention is None else intervention
        selected_epoch, trajectory = fit(model, intervention, datasets, device, epochs, learning_rate, baseline['val'])
        metrics = {}
        for split, examples in datasets.items():
            metrics[split], predictions = run_epoch(model, examples, device, 1, intervention=intervention,
                                                    save_output=split == 'test')
            if split == 'test':
                write_json(method_dir / 'test_predictions.json', predictions)
        if intervention is not None:
            torch.save(intervention.state_dict(), method_dir / 'parameters.pt')
        write_json(method_dir / 'trajectory.json', trajectory)
        metrics.update({'subject': subject, 'seed': seed, 'day': day, 'method': method,
                        'stage1_epoch': baseline['selected_epoch'], 'stage2_epochs': epochs,
                        'stage2_steps': sum(row['train']['optimizer_steps'] for row in trajectory),
                        'selected_stage2_epoch': selected_epoch, 'learning_rate': learning_rate,
                        'updated_parameter_count': sum(parameter.numel() for parameter in parameters.parameters()),
                        'seconds': time.monotonic() - started,
                        'baseline_val_per': baseline['val']['per'], 'baseline_test_per': baseline['test']['per']})
        write_json(report, metrics)
        print(f'{subject} {day} {seed} {method} test PER={metrics["test"]["per"]:.3f} '
              f'updated {metrics["stage2_steps"]} steps, selected epoch {selected_epoch}, '
              f'{metrics["seconds"]:.1f}s', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--worker', type=int, default=0)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.worker < args.workers:
        parser.error('Worker index must be between zero and workers - 1')
    for index, (subject, seed, day, splits) in enumerate(cases()):
        if index % args.workers != args.worker:
            continue
        output = OUTPUT / ('smoke' if args.smoke else 'runs') / subject / str(seed) / day
        if all((output / method / 'metrics.json').is_file() for method in METHODS):
            continue
        run_case(subject, seed, day, splits, output, 1 if args.smoke else EPOCHS)
        if args.smoke:
            return


if __name__ == '__main__':
    main()
