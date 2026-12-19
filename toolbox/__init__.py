import math
from dataclasses import dataclass

import torch

from .amplitude import detectors as amplitude
from .spatial import detectors as spatial
from .temporal import detectors as temporal


DETECTORS = {'amplitude': amplitude.describe, 'spatial': spatial.describe, 'temporal': temporal.describe}


@dataclass
class Description:
    features: dict
    covariance: torch.Tensor
    trials: int


@torch.no_grad()
def describe(examples, transform=None, device='cpu'):
    if not examples:
        raise ValueError('No trials to describe')
    signals = []
    for signal, _, _ in examples:
        if transform is not None:
            batch, lengths = transform(signal[None].to(device), torch.tensor([len(signal)]))
            signal = batch[0, :int(lengths[0])].cpu()
        if signal.ndim != 2 or not len(signal) or not torch.isfinite(signal).all():
            raise ValueError('Expected a finite time by channel signal')
        signals.append(signal)
    frames = torch.cat(signals).double()
    mean = frames.mean(0)
    centered = frames - mean
    cov = centered.T @ centered / (len(frames) - 1)
    features = {}
    for detector in DETECTORS.values():
        features.update(detector(signals, mean, cov))
    return Description(features, cov, len(signals))


def distance(name, difference):
    if name == 'subspace_shift':
        return float(difference.norm())
    return float(difference.square().mean().sqrt())


class Reference:
    """One normalized training split per historical date, equally weighted."""

    def __init__(self, days):
        if len(days) < 2:
            raise ValueError('At least two historical dates are required')
        self.dates = list(days)
        self.counts = [day.trials for day in days.values()]
        self.covariance = torch.stack([day.covariance for day in days.values()]).mean(0)
        self.center = {}
        self.distribution = {}
        for name in next(iter(days.values())).features:
            features = torch.stack([day.features[name] for day in days.values()])
            self.center[name] = features.mean(0)
            deviations = (features - self.center[name]) * (len(days) / (len(days) - 1))
            self.distribution[name] = [distance(name, delta) for delta in deviations]

    def measure(self, day):
        result = {}
        for name, reference in self.distribution.items():
            value = distance(name, day.features[name] - self.center[name])
            if not math.isfinite(value) or not all(map(math.isfinite, reference)):
                raise ValueError(f'Invalid measurement: {name}')
            result[name] = {'value': value, 'percentile': sum(v < value for v in reference) / len(reference)}
        return result

    def report(self):
        return {'history_dates': self.dates, 'history_trials': self.counts,
                'leave_one_day_out': self.distribution}
