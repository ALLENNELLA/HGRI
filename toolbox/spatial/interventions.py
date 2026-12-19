import torch
from torch import nn

from candidate_geometry import project_covariances, mean_and_dispersion, riemann_forward
from candidate_interventions import spd_power
from experiment1_calibrate import Intervention


class Recenter(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.register_buffer('basis', torch.zeros(channels, 16, dtype=torch.float64))
        self.register_buffer('whitening', torch.eye(16, dtype=torch.float64))
        self.register_buffer('coloring', torch.eye(16, dtype=torch.float64))

    @torch.no_grad()
    def fit_statistics(self, reference, history, train):
        _, vectors = torch.linalg.eigh(reference.covariance)
        self.basis.copy_(vectors[:, -16:])
        center = self.basis.new_zeros(self.basis.shape[0])
        history_cov = project_covariances(history, self.basis, center)
        target_cov = project_covariances(train, self.basis, center)
        self.whitening.copy_(spd_power(mean_and_dispersion(target_cov)[0], -0.5))
        self.coloring.copy_(spd_power(mean_and_dispersion(history_cov)[0], 0.5))

    def forward(self, inputs, lengths):
        transformed = riemann_forward(inputs, lengths, self.basis, self.whitening, self.coloring, None)
        return transformed, lengths


def build(name, channels, options):
    if name == 'I03-center':
        return Recenter(channels)
    return Intervention(name, channels)
