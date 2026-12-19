import torch

from candidate_interventions import covariance, spd_power


def symmetric_log(matrix):
    values, vectors = torch.linalg.eigh(matrix)
    return (vectors * values.clamp_min(1e-12).log().unsqueeze(-2)) @ vectors.mT


def project_covariances(examples, basis, center):
    eye = torch.eye(basis.shape[1], device=basis.device, dtype=basis.dtype)
    covariances = []
    for signal, _, _ in examples:
        projected = (signal.to(basis) - center) @ basis
        centered = projected - projected.mean(0)
        covariances.append(centered.T @ centered / max(1, len(projected) - 1) + 0.1 * eye)
    return torch.stack(covariances)


def mean_and_dispersion(covariances):
    center = covariances.mean(0)
    for _ in range(100):
        half, whitening = spd_power(center, 0.5), spd_power(center, -0.5)
        logs = symmetric_log(whitening @ covariances @ whitening)
        update = logs.mean(0)
        if update.norm() < 1e-7:
            return center, logs.square().sum((-2, -1)).mean().sqrt()
        center = half @ torch.matrix_exp(0.5 * update) @ half
    center = covariances.mean(0)
    whitening = spd_power(center, -0.5)
    whitened = whitening @ covariances @ whitening
    logs = symmetric_log((whitened + whitened.mT) * 0.5)
    objective = logs.square().sum((-2, -1)).mean()
    objective_tolerance = 1e-8 * objective
    for _ in range(300):
        update = logs.mean(0)
        residual = update.norm()
        if residual < 1e-5:
            return center, objective.sqrt()
        half = spd_power(center, 0.5)
        step = 0.5
        while step >= 2 ** -20:
            candidate = half @ torch.matrix_exp(step * update) @ half
            candidate = (candidate + candidate.mT) * 0.5
            whitening = spd_power(candidate, -0.5)
            whitened = whitening @ covariances @ whitening
            candidate_logs = symmetric_log((whitened + whitened.mT) * 0.5)
            loss = candidate_logs.square().sum((-2, -1)).mean()
            if (loss < objective - objective_tolerance or
                    (loss <= objective + objective_tolerance and candidate_logs.mean(0).norm() < residual)):
                center, logs, objective = candidate, candidate_logs, loss
                break
            step *= 0.5
        else:
            break
    raise ValueError('Geometric covariance mean failed to converge')


def factor_analysis(cov, ranks=10):
    variance = cov.diag()
    noise = variance.clamp_min(1e-4).clone()
    for _ in range(80):
        inverse_std = noise.rsqrt()
        values, vectors = torch.linalg.eigh(cov * inverse_std[:, None] * inverse_std[None])
        loadings = noise.sqrt()[:, None] * vectors[:, -ranks:] * (values[-ranks:] - 1).clamp_min(0).sqrt()
        next_noise = (variance - loadings.square().sum(1)).clamp_min(1e-4)
        if (next_noise - noise).norm() <= 1e-5 * noise.norm():
            break
        noise = next_noise
    return loadings, noise


def align_loadings(history, target):
    ranks = history.shape[1]
    selected = torch.where((history.norm(dim=1) >= 0.01) & (target.norm(dim=1) >= 0.01))[0]
    if len(selected) < ranks:
        raise ValueError('Too few nontrivial shared channel loadings for Procrustes alignment')
    keep = max(ranks, len(selected) // 2)
    while True:
        left, singular, right = torch.linalg.svd(target[selected].T @ history[selected])
        rotation = left @ right
        if len(selected) == keep:
            if singular[-1] < 1e-9:
                raise ValueError('Stable loadings do not span the FA space')
            return rotation, selected
        residual = (target[selected] @ rotation - history[selected]).norm(dim=1)
        selected = selected[residual.argsort()[:-1]]


def factor_map(history, target, device):
    history_cov, target_cov = covariance(history).to(device), covariance(target).to(device)
    history_loadings, _ = factor_analysis(history_cov)
    target_loadings, target_noise = factor_analysis(target_cov)
    rotation, stable = align_loadings(history_loadings, target_loadings)
    weighted = target_loadings / target_noise[:, None]
    posterior = torch.linalg.solve(torch.eye(weighted.shape[1], device=device, dtype=weighted.dtype)
                                   + weighted.T @ target_loadings, weighted.T).T
    matrix = torch.eye(len(weighted), device=device, dtype=weighted.dtype)
    matrix += posterior @ (rotation @ history_loadings.T - target_loadings.T)
    target_mean, history_mean = target[1] / target[0], (history[1] / history[0]).to(device)
    return matrix, history_mean - target_mean @ matrix, stable


def riemann_reference(examples, basis, center):
    return mean_and_dispersion(project_covariances(examples, basis, center))


def vectorize_symmetric(matrix):
    row, column = torch.triu_indices(matrix.shape[-1], matrix.shape[-1], device=matrix.device)
    weights = torch.where(row == column, 1.0, 2.0 ** 0.5).to(matrix)
    return matrix[..., row, column] * weights


def unvectorize_symmetric(vector, width):
    row, column = torch.triu_indices(width, width, device=vector.device)
    weights = torch.where(row == column, 1.0, 2.0 ** 0.5).to(vector)
    matrix = vector.new_zeros(*vector.shape[:-1], width, width)
    matrix[..., row, column] = vector / weights
    matrix[..., column, row] = vector / weights
    return matrix


def tangent_samples(covariances, center):
    whitening = spd_power(center, -0.5)
    return vectorize_symmetric(symmetric_log(whitening @ covariances @ whitening))


def unpaired_rotation(history, target, rank=16):
    if min(len(history), len(target)) <= rank:
        raise ValueError('Too few independent trials to estimate the tangent rotation')
    _, history_singular, history_vectors = torch.linalg.svd(history, full_matrices=False)
    _, target_singular, target_vectors = torch.linalg.svd(target, full_matrices=False)
    if min(history_singular[rank - 1], target_singular[rank - 1]) <= 1e-8:
        raise ValueError('The selected tangent subspace is rank deficient')
    history_axes, target_axes = history_vectors[:rank], target_vectors[:rank]
    signs = (history_axes * target_axes).sum(1).sign()
    target_axes = target_axes * torch.where(signs == 0, 1, signs)[:, None]
    eye = torch.eye(history.shape[-1], device=history.device, dtype=history.dtype)
    cross = target_axes.T @ history_axes
    complement = (eye - target_axes.T @ target_axes) @ (eye - history_axes.T @ history_axes)
    left, _, right = torch.linalg.svd(cross + complement)
    rotation = left @ right
    if not torch.allclose(target_axes @ rotation, history_axes, atol=1e-6, rtol=0):
        raise ValueError('Rotation does not align the retained tangent axes')
    return rotation


def temporal_covariance_map(regularized, ratio, rotation):
    tangent = vectorize_symmetric(symmetric_log(regularized)) * ratio
    destination = torch.matrix_exp(unvectorize_symmetric(tangent @ rotation, len(regularized)))
    return spd_power(regularized, -0.5) @ spd_power(destination, 0.5)


def riemann_forward(inputs, lengths, basis, target_whitening, history_coloring, ratio, rotation=None):
    output = []
    for sample, length in zip(inputs, lengths.tolist()):
        basis = basis.to(device=sample.device, dtype=torch.float64)
        projected = sample[:length].double() @ basis
        whitened = projected @ target_whitening.double()
        if ratio is not None and length > 1:
            centered = whitened - whitened.mean(0)
            cov = centered.T @ centered / (length - 1)
            regularized = cov + 0.1 * (target_whitening.double() @ target_whitening.double())
            mapper = (spd_power(regularized, (float(ratio) - 1) / 2) if rotation is None else
                      temporal_covariance_map(regularized, ratio.double(), rotation.double()))
            whitened = centered @ mapper + whitened.mean(0)
        mapped = whitened @ history_coloring.double()
        residual = (mapped - projected) @ basis.T
        output.append(torch.nn.functional.pad(sample[:length] + residual.to(sample), (0, 0, 0, len(sample) - length)))
    return torch.stack(output)
