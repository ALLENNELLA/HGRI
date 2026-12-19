import torch


def describe(signals, mean, covariance):
    # A projector is invariant to rotations and sign flips inside the selected space.
    rank = min(8, len(mean) // 2)
    values, vectors = torch.linalg.eigh(covariance)
    if rank == 0 or values[-rank] <= 1e-10:
        raise ValueError('Insufficient spatial rank for the subspace detector')
    basis = vectors[:, -rank:]
    return {'subspace_shift': (basis @ basis.T) / (2 * rank) ** 0.5}
