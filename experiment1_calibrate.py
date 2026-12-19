import argparse
import json
import math
import time

import torch
from torch import nn

from experiment1_base import RUN, decode_model, load_trials, normalize, partitions, run_epoch, setup, write_json


LOW = ('A0', 'T1', 'T2', 'A1', 'A2')
HIGH = ('A3', 'A4', 'A5', 'S1', 'S2', 'S3')
CONTROLS = ('B1-r1', 'B1-r4', 'B1-r8', 'B2', 'T1-roundtrip')


def interpolate(inputs, position, lengths, new_lengths):
    valid = torch.arange(position.shape[1], device=inputs.device) < new_lengths.to(inputs.device)[:, None]
    position = position.clamp_min(0).minimum((lengths.to(inputs.device) - 1)[:, None])
    left = position.floor().long()
    right = (left + 1).clamp_max(inputs.shape[1] - 1)
    weight = (position - left).unsqueeze(-1)
    first = inputs.gather(1, left.unsqueeze(-1).expand(-1, -1, inputs.shape[-1]))
    second = inputs.gather(1, right.unsqueeze(-1).expand(-1, -1, inputs.shape[-1]))
    return (first + weight * (second - first)).masked_fill(~valid.unsqueeze(-1), 0)


class Intervention(nn.Module):
    def __init__(self, kind, channels):
        super().__init__()
        self.kind = kind
        self.alpha = 1.0
        if kind in ('A1', 'A3', 'A5'):
            self.bias = nn.Parameter(torch.zeros(1 if kind == 'A1' else channels))
        if kind in ('A2', 'A4', 'A5'):
            self.log_scale = nn.Parameter(torch.zeros(1 if kind == 'A2' else channels))
        if kind == 'T2':
            self.segment_logits = nn.Parameter(torch.zeros(3))
        if kind.startswith(('S', 'B1')):
            rank = {'S1': 1, 'S2': 4, 'S3': 8}.get(kind) if kind.startswith('S') else int(kind.split('-r')[1])
            self.down = nn.Parameter(torch.randn(channels, rank) / math.sqrt(channels))
            self.up = nn.Parameter(torch.zeros(rank, channels))

    def fractions(self):
        return torch.cat((self.segment_logits, self.segment_logits.new_zeros(1))).softmax(0)

    def forward(self, inputs, lengths):
        if self.kind in ('T1', 'T1-roundtrip'):
            if self.alpha == 1.0:
                return inputs, lengths
            stretched = ((lengths - 1) * self.alpha).round().long() + 1
            grid = torch.arange(max(32, int(stretched.max())), device=inputs.device, dtype=inputs.dtype)
            values = interpolate(inputs, (grid[None, :] / self.alpha).expand(len(lengths), -1), lengths, stretched)
            if self.kind == 'T1':
                return values, stretched
            grid = torch.arange(inputs.shape[1], device=inputs.device, dtype=inputs.dtype)
            return interpolate(values, (grid[None, :] * self.alpha).expand(len(lengths), -1), stretched, lengths), lengths
        if self.kind == 'T2':
            grid = torch.arange(inputs.shape[1], device=inputs.device, dtype=inputs.dtype)
            extent = (lengths.to(inputs.device) - 1).clamp_min(1)[:, None]
            phase = (4 * grid[None, :] / extent).clamp(0, 4)
            segments = phase.floor().long().clamp_max(3)
            fractions = self.fractions()
            edges = torch.cat((fractions.new_zeros(1), fractions.cumsum(0)))
            position = (edges[segments] + (phase - segments) * fractions[segments]) * extent
            return interpolate(inputs, position, lengths, lengths), lengths
        if hasattr(self, 'log_scale'):
            inputs = inputs * self.log_scale.exp()
        if hasattr(self, 'bias'):
            inputs = inputs + self.bias
        if hasattr(self, 'down'):
            hidden = inputs @ self.down
            if self.kind.startswith('B1'):
                hidden = torch.nn.functional.gelu(hidden)
            inputs = inputs + hidden @ self.up
        valid = torch.arange(inputs.shape[1], device=inputs.device) < lengths.to(inputs.device)[:, None]
        return inputs.masked_fill(~valid.unsqueeze(-1), 0), lengths

    def report_parameters(self):
        if self.kind.startswith('T1'):
            return {'alpha': self.alpha}
        if self.kind == 'T2':
            return {'source_segment_fractions': self.fractions().detach().cpu().tolist()}
        if self.kind.startswith('S'):
            return {'residual_frobenius': float((self.down @ self.up).detach().norm())}
        values = {}
        if hasattr(self, 'log_scale'):
            values['scale'] = self.log_scale.detach().exp().cpu().tolist()
        if hasattr(self, 'bias'):
            values['bias'] = self.bias.detach().cpu().tolist()
        return values


def grid_search(model, intervention, train, val, device, baseline):
    candidates = []
    for index in range(14, 29):
        intervention.alpha = index / 20
        train_metrics, _ = run_epoch(model, train, device, 8, intervention=intervention)
        val_metrics, _ = run_epoch(model, val, device, 1, intervention=intervention)
        candidates.append({'alpha': intervention.alpha, 'train': train_metrics, 'val': val_metrics})
    admissible = [candidate for candidate in candidates
                  if candidate['train']['ctc_infeasible'] <= baseline['train']['ctc_infeasible']
                  and candidate['val']['ctc_infeasible'] <= baseline['val']['ctc_infeasible']]
    shortlist = sorted(admissible, key=lambda row: (row['train']['ctc'], abs(row['alpha'] - 1)))[:5]
    shortlist.extend(candidate for candidate in admissible if candidate['alpha'] == 1)
    best = min(shortlist, key=lambda row: (row['val']['per'], row['val']['ctc'], abs(row['alpha'] - 1)))
    intervention.alpha = best['alpha']
    return candidates


def fit(model, intervention, train, val, device, epochs, lr):
    tuned = model if intervention is None else intervention
    optimizer = torch.optim.AdamW(tuned.parameters(), lr=lr, weight_decay=0)
    best = (float('inf'), float('inf'))
    best_epoch = 0
    for epoch in range(epochs + 1):
        if epoch:
            model.train(intervention is None)
            run_epoch(model, train, device, 8, optimizer, intervention)
        model.eval()
        metrics, _ = run_epoch(model, val, device, 1, intervention=intervention)
        score = (metrics['per'], metrics['ctc'])
        if score < best:
            best = score
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in tuned.state_dict().items()}
        if epoch - best_epoch >= 8:
            break
    tuned.load_state_dict(best_state)
    return best_epoch, epoch


def calibrate(subject, seed, phase, epochs, only_day):
    setup(seed)
    device = torch.device('cuda')
    base_dir = RUN / 'base' / subject / str(seed)
    if not (base_dir / 'finished.json').exists():
        raise FileNotFoundError(f'Historical checkpoint not finalized: {base_dir}')
    checkpoint = torch.load(base_dir / 'best.pt', map_location='cpu', weights_only=True)
    center, scale = checkpoint['center'], checkpoint['scale']
    model = decode_model(len(center), device)
    days, _, future = partitions(subject)
    methods = {'low': LOW, 'high': HIGH, 'controls': CONTROLS}[phase]
    for day in future:
        if (only_day and day != only_day) or not all(days[day][split] for split in ('train', 'val', 'test')):
            continue
        day_dir = RUN / 'calibration' / subject / str(seed) / day
        if all((day_dir / method / 'metrics.json').exists() for method in methods):
            continue
        datasets = {split: load_trials(days[day][split]) for split in ('train', 'val', 'test')}
        for examples in datasets.values():
            normalize(examples, center, scale)
        for method in methods:
            output = day_dir / method
            output.mkdir(parents=True, exist_ok=True)
            if (output / 'metrics.json').exists():
                continue
            setup(seed)
            started = time.monotonic()
            model.load_state_dict(checkpoint['model'])
            model.requires_grad_(method == 'B2').eval()
            intervention = None if method in ('A0', 'B2') else Intervention(method, len(center)).to(device)
            selected_epoch = trained_epochs = 0
            if method == 'T1':
                baseline = json.loads((day_dir / 'A0' / 'metrics.json').read_text())
                grid = grid_search(model, intervention, datasets['train'], datasets['val'], device, baseline)
                write_json(output / 'grid.json', grid)
            elif method == 'T1-roundtrip':
                intervention.alpha = json.loads((day_dir / 'T1' / 'metrics.json').read_text())['parameters']['alpha']
            elif method != 'A0':
                lr = 1e-4 if method == 'B2' else 3e-3
                selected_epoch, trained_epochs = fit(model, intervention, datasets['train'], datasets['val'], device, epochs, lr)
            calibration_seconds = time.monotonic() - started
            metrics = {}
            for split, examples in datasets.items():
                metrics[split], outputs = run_epoch(model, examples, device, 1, intervention=intervention, save_output=True)
                write_json(output / f'{split}_predictions.json', outputs)
            if method == 'B2' or (intervention is not None and method not in ('T1', 'T1-roundtrip')):
                torch.save((model if method == 'B2' else intervention).state_dict(), output / 'parameters.pt')
            metrics.update({'subject': subject, 'seed': seed, 'day': day, 'method': method, 'selected_epoch': selected_epoch,
                            'trained_epochs': trained_epochs, 'calibration_seconds': calibration_seconds,
                            'total_seconds': time.monotonic() - started,
                            'parameter_count': (1 if method == 'T1' else sum(parameter.numel() for parameter in
                                  (model if method == 'B2' else intervention).parameters())) if method not in ('A0', 'T1-roundtrip') else 0,
                            'parameters': intervention.report_parameters() if intervention is not None else {}})
            write_json(output / 'metrics.json', metrics)
            print(json.dumps({'day': day, 'method': method, 'seed': seed, 'test_per': metrics['test']['per'],
                              'seconds': round(metrics['total_seconds'], 1)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('subject', choices=('t12', 't15'))
    parser.add_argument('seed', type=int, choices=(42, 43, 44))
    parser.add_argument('phase', choices=('low', 'high', 'controls'))
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--day')
    args = parser.parse_args()
    calibrate(args.subject, args.seed, args.phase, args.epochs, args.day)
