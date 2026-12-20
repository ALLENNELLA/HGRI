import torch


def describe(signals, mean, covariance):
    # Form pairs within trials only. Center separately to remove trial offsets.
    lags = (1, 5, 10)
    totals = mean.new_zeros((len(lags), 3, len(mean)))
    for signal in signals:
        centered = signal.double() - signal.double().mean(0)
        for index, lag in enumerate(lags):
            if len(signal) > lag:
                left, right = centered[:-lag], centered[lag:]
                totals[index, 0] += (left * right).sum(0)
                totals[index, 1] += left.square().sum(0)
                totals[index, 2] += right.square().sum(0)
    denominator = (totals[:, 1] * totals[:, 2]).sqrt()
    if (denominator.sum(1) == 0).any():
        raise ValueError('Temporal detection requires variable trials longer than ten frames')
    return {'temporal_shift': totals[:, 0] / denominator.clamp_min(1e-12)}
