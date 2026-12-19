import copy
import time
from dataclasses import dataclass

import torch

from evaluation import evaluate, improved
from experiment1_base import setup
from experiment1_calibrate import grid_search
from experiment1_extension import fit
from registry import JOINT, Registry
from toolbox import describe


@dataclass
class Solution:
    adapter: object
    intervention: object
    report: dict

    def forward_with_lengths(self, inputs, lengths):
        if self.intervention is not None:
            inputs, lengths = self.intervention(inputs, lengths)
        return self.adapter.forward_with_lengths(inputs, lengths)

    def checkpoint(self):
        return {'plan': self.report['selected'], 'decoder': self.adapter.state_dict(),
                'intervention': self.intervention.state_dict() if self.intervention is not None else None,
                'alpha': getattr(self.intervention, 'alpha', None)}


def restore(adapter, checkpoint):
    candidate = copy.deepcopy(adapter).eval()
    candidate.load_state_dict(checkpoint['decoder'])
    plan = checkpoint['plan']
    module = None
    if plan:
        module = Registry(candidate).build(plan).to(next(candidate.parameters()).device).eval()
        module.load_state_dict(checkpoint['intervention'])
        if checkpoint['alpha'] is not None:
            module.alpha = checkpoint['alpha']
    return Solution(candidate, module, {'selected': plan})


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


class Executor:
    """Each candidate owns a copy. Discarding it rolls back weights and running statistics."""

    def __init__(self, adapter, reference, history_sample, seed):
        self.adapter = adapter
        self.registry = Registry(adapter)
        self.reference = reference
        self.history_sample = history_sample
        self.seed = seed
        self.device = next(adapter.parameters()).device

    def inspect(self, train):
        return {'model': self.adapter.name, 'metrics': self.reference.measure(describe(train)),
                'reference': self.reference.report(), 'calibration_trials': len(train)}

    def _fit(self, candidate, module, plan, data, baseline):
        if plan['tool'] == 'I03-center':
            module.fit_statistics(self.reference, self.history_sample, data['train'])
            return {'optimizer_steps': 0}
        if plan['tool'] == 'T1':
            base = {'train': evaluate(candidate, None, data['train']), 'val': baseline}
            grid = grid_search(candidate, module, data['train'], data['val'], self.device, base)
            return {'alpha': module.alpha, 'grid_size': len(grid), 'optimizer_steps': 0}
        joint = plan['strategy'] == JOINT
        selected, trajectory = fit(candidate, module, data, self.device, self.seed, joint, plan['max_epochs'],
                                   patience=None if joint else 8, intervention_lr=plan['learning_rate'])
        return {'selected_epoch': selected, 'trained_epochs': len(trajectory) - 1,
                'optimizer_steps': sum(row['train']['optimizer_steps'] for row in trajectory[1:])}

    def run(self, train, validation, policy):
        if not train or not validation or {x[2] for x in train} & {x[2] for x in validation}:
            raise ValueError('Provide disjoint, nonempty training and validation trials')
        setup(self.seed)
        started = time.perf_counter()
        observations = self.inspect(train)
        detected = time.perf_counter()
        request = policy(copy.deepcopy(observations), copy.deepcopy(self.registry.catalog()))
        plan = self.registry.validate(request) if request is not None else None
        decided = time.perf_counter()
        base = copy.deepcopy(self.adapter).eval()
        baseline = evaluate(base, None, validation)
        pre = self.reference.measure(describe(validation))
        report = {'seed': self.seed, 'observations': observations, 'instruction': plan,
                  'detection_seconds': detected - started, 'decision_seconds': decided - detected,
                  'baseline_val': baseline, 'before_val_shift': pre, 'attempts': [],
                  'selected': None, 'final_val': baseline, 'after_val_shift': pre,
                  'status': 'abstained' if plan is None else 'rolled_back'}
        data = {'train': train, 'val': validation}
        while plan:
            setup(self.seed)
            candidate = copy.deepcopy(base)
            module = self.registry.build(plan).to(self.device)
            attempt = {'plan': plan, 'tool_parameters': sum(p.numel() for p in module.parameters())}
            report['attempts'].append(attempt)
            synchronize(self.device)
            started = time.perf_counter()
            try:
                attempt.update(self._fit(candidate, module, plan, data, baseline))
                synchronize(self.device)
                attempt['fit_seconds'] = time.perf_counter() - started
                module.eval()
                metrics = evaluate(candidate, module, validation)
                after = self.reference.measure(describe(validation, module, self.device))
                attempt.update(validation=metrics, validation_shift=after,
                               gain_pp=baseline['per'] - metrics['per'], accepted=improved(baseline, metrics))
                if attempt['accepted']:
                    report.update(selected=plan, final_val=metrics, after_val_shift=after, status='accepted')
                    return Solution(candidate, module, report)
            except (FloatingPointError, ValueError, torch.linalg.LinAlgError) as error:
                synchronize(self.device)
                attempt.update(accepted=False, error=str(error))
                attempt.setdefault('fit_seconds', time.perf_counter() - started)
            plan = self.registry.fallback(plan) if 'fallback' in plan else None
        return Solution(base, None, report)
