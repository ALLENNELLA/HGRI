def describe(signals, mean, covariance):
    std = covariance.diagonal().clamp_min(1e-8).sqrt()
    return {'amplitude_shift': std.log(), 'baseline_shift': mean}
