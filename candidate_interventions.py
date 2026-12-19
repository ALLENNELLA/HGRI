import torch
from torch import nn

from experiment1_base import batches


FROZEN = ('I01', 'I02', 'I06-shallow', 'I06-middle', 'I06-deep', 'I07', 'I11', 'I12', 'I13')
JOINT = ('I06-shallow', 'I06-middle', 'I06-deep')
STATISTICAL = ('I01', 'I02', 'I07')
COMBINED = ('I01+I06-middle', 'I01+I12')
METHOD_NAMES = {
    'I01': 'Statistical Alignment', 'I02': 'CORAL', 'I06-shallow': 'LHUC shallow block',
    'I06-middle': 'LHUC middle block', 'I06-deep': 'LHUC deep block', 'I07': 'AdaBN',
    'I11': 'CTC non-blank bias', 'I12': 'CTC blank bias', 'I13': 'CTC classification head',
}
LATER = ('I03-center', 'I03-scale', 'I04', 'I05')
GEOMETRY = ('I03-center', 'I03-scale', 'I03-rotate', 'I04')
METHOD_NAMES.update({'I03-center': 'Riemannian covariance recentering',
                     'I03-scale': 'Riemannian recentering and dispersion scaling',
                     'I03-rotate': 'Riemannian unpaired tangent rotation',
                     'I04': 'Factor-analysis subspace alignment', 'I05': 'NHS-style gated calibration',
                     'I09': 'CycleGAN input alignment',
                     'I01+I06-middle': 'Statistical Alignment + middle-block LHUC',
                     'I01+I12': 'Statistical Alignment + CTC blank bias'})


def moments(examples, device, covariance=False):
    channels = examples[0][0].shape[-1]
    count = 0
    sums = torch.zeros(channels, device=device, dtype=torch.float64)
    squares = torch.zeros((channels, channels) if covariance else channels, device=device, dtype=torch.float64)
    for start in range(0, len(examples), 16):
        frames = torch.cat([signal for signal, _, _ in examples[start:start + 16]]).to(device, dtype=torch.float64)
        count += len(frames)
        sums += frames.sum(0)
        squares += frames.T @ frames if covariance else frames.square().sum(0)
    return count, sums, squares


def covariance(moment):
    count, sums, squares = moment
    return (squares - torch.outer(sums, sums) / count) / (count - 1)


def spd_power(matrix, power):
    values, vectors = torch.linalg.eigh(matrix)
    return (vectors * values.clamp_min(1e-12).pow(power)) @ vectors.T


def coral_matrix(target, history, ridge=1.0):
    eye = torch.eye(len(target), device=target.device, dtype=target.dtype)
    return spd_power(target + ridge * eye, -0.5) @ spd_power(history + ridge * eye, 0.5)


class AdaptedDecoder(nn.Module):
    def __init__(self, decoder, method, channels):
        super().__init__()
        self.decoder = decoder
        self.method = method
        self.components = method.split('+')
        self.conformer = not hasattr(decoder, 'forward_with_lengths')
        if method == 'I09':
            from candidate_cycle import FrameGenerator

            self.to_history = FrameGenerator(channels)
        if 'I01' in self.components:
            self.register_buffer('scale', torch.ones(channels))
            self.register_buffer('offset', torch.zeros(channels))
        if method == 'I02':
            self.register_buffer('matrix', torch.eye(channels))
        if method == 'I04':
            self.register_buffer('matrix', torch.eye(channels))
            self.register_buffer('offset', torch.zeros(channels))
        if method.startswith('I03-'):
            self.register_buffer('basis', torch.zeros(channels, 16))
            self.register_buffer('target_whitening', torch.eye(16))
            self.register_buffer('history_coloring', torch.eye(16))
            self.register_buffer('ratio', torch.ones(()))
            if method == 'I03-rotate':
                self.register_buffer('rotation', torch.eye(136))
        if method == 'I05':
            width = self.head.in_features
            self.hammer = nn.Linear(width, width)
            self.film = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, width * 2))
            self.day_embedding = nn.Parameter(torch.zeros(16))
            self.gate = nn.Parameter(torch.zeros(()))
            nn.init.zeros_(self.hammer.weight)
            nn.init.zeros_(self.hammer.bias)
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)
            front_end = decoder.input_projection if self.conformer else decoder.decoder.patch
            front_end.register_forward_hook(self.nhs)
        hidden = next((item for item in self.components if item.startswith('I06-')), None)
        if hidden:
            blocks = decoder.conformer_blocks if self.conformer else decoder.decoder.blocks
            index = {'shallow': 0, 'middle': len(blocks) // 2, 'deep': len(blocks) - 1}[hidden.split('-')[1]]
            self.gain = nn.Parameter(torch.zeros(self.head.in_features))
            blocks[index].register_forward_hook(self.scale_hidden)
            self.block_number = index + 1
        if 'I11' in self.components or 'I12' in self.components:
            count = self.head.out_features - 1 if method == 'I11' else 1
            self.bias = nn.Parameter(torch.zeros(count))

    @property
    def head(self):
        return self.decoder.fc_decoder_out if self.conformer else self.decoder.decoder.head

    def scale_hidden(self, module, args, output):
        return output * (2 * self.gain.sigmoid())

    def nhs(self, module, args, output):
        scale, offset = self.film(self.day_embedding).chunk(2)
        gate = self.gate.sigmoid()
        return output + torch.tanh(gate * self.hammer(output) + (1 - gate) * (output * scale + offset))

    def forward_with_lengths(self, inputs, lengths):
        if self.method == 'I09':
            inputs = self.to_history(inputs)
            valid = torch.arange(inputs.shape[1], device=inputs.device)[None] < lengths.to(inputs.device)[:, None]
            inputs = inputs.masked_fill(~valid.unsqueeze(-1), 0)
        if 'I01' in self.components:
            inputs = inputs * self.scale + self.offset
            valid = torch.arange(inputs.shape[1], device=inputs.device)[None] < lengths.to(inputs.device)[:, None]
            inputs = inputs.masked_fill(~valid.unsqueeze(-1), 0)
        if self.method == 'I02':
            inputs = inputs @ self.matrix
        if self.method == 'I04':
            inputs = inputs @ self.matrix + self.offset
            valid = torch.arange(inputs.shape[1], device=inputs.device)[None] < lengths.to(inputs.device)[:, None]
            inputs = inputs.masked_fill(~valid.unsqueeze(-1), 0)
        if self.method.startswith('I03-'):
            from candidate_geometry import riemann_forward

            ratio = self.ratio if self.method != 'I03-center' else None
            inputs = riemann_forward(inputs, lengths, self.basis, self.target_whitening, self.history_coloring,
                                     ratio, getattr(self, 'rotation', None))
        if self.conformer:
            output = self.decoder(inputs)
            output_lengths = ((lengths - self.decoder.kernelLen) // self.decoder.strideLen + 1).clamp_min(0)
        else:
            output, output_lengths = self.decoder.forward_with_lengths(inputs, lengths)
        if self.method == 'I11':
            output = output + torch.cat((self.bias.new_zeros(1), self.bias))
        if 'I12' in self.components:
            output = output + torch.cat((self.bias, self.bias.new_zeros(self.head.out_features - 1)))
        return output, output_lengths

    def fit_statistics(self, train, history_moments, device):
        self.eval()
        with torch.no_grad():
            if 'I01' in self.components:
                count, sums, squares = moments(train, device)
                mean = sums / count
                history_count, history_sum, _ = history_moments
                history_mean = history_sum.to(device) / history_count
                history_var = covariance(history_moments).diag().to(device) * (history_count - 1) / history_count
                target_var = (squares / count - mean.square()).clamp_min(1e-8)
                self.scale.copy_((history_var.clamp_min(1e-8) / target_var).sqrt())
                self.offset.copy_(history_mean - mean * self.scale)
            if self.method == 'I02':
                target = covariance(moments(train, device, covariance=True))
                self.matrix.copy_(coral_matrix(target, covariance(history_moments).to(device)))
            if self.method == 'I07':
                self.refresh_bn(train, device)

    def fit_geometry(self, train, history, reference, device):
        from candidate_geometry import factor_map, mean_and_dispersion, project_covariances, tangent_samples, unpaired_rotation

        if self.method == 'I04':
            matrix, offset, stable = factor_map(history, moments(train, device, covariance=True), device)
            self.matrix.copy_(matrix)
            self.offset.copy_(offset)
            return {'stable_loading_channels': stable.tolist(), 'latent_rank': 10}
        basis, history_center, history_dispersion, *extra = (value.to(device) for value in reference)
        target_covariances = project_covariances(train, basis, basis.new_zeros(basis.shape[0]))
        target_center, target_dispersion = mean_and_dispersion(target_covariances)
        ratio = history_dispersion / target_dispersion.clamp_min(1e-8)
        self.basis.copy_(basis)
        self.target_whitening.copy_(spd_power(target_center, -0.5))
        self.history_coloring.copy_(spd_power(history_center, 0.5))
        self.ratio.copy_(ratio)
        details = {'history_dispersion': float(history_dispersion), 'target_dispersion': float(target_dispersion),
                   'dispersion_ratio': float(ratio), 'latent_rank': 16}
        if self.method == 'I03-rotate':
            self.rotation.copy_(unpaired_rotation(extra[0], tangent_samples(target_covariances, target_center) * ratio))
            details['tangent_axes'] = 16
        return details

    def refresh_bn(self, train, device):
        layers = [module for module in self.modules() if isinstance(module, nn.BatchNorm1d)]
        if not layers:
            raise ValueError('AdaBN requires a decoder with BatchNorm1d')
        for layer in layers:
            count = 0
            sums = torch.zeros_like(layer.running_mean, dtype=torch.float64)
            squares = torch.zeros_like(sums)

            def collect(module, args):
                nonlocal count
                activation = args[0].double()
                count += activation.shape[0] * activation.shape[2]
                sums.add_(activation.sum((0, 2)))
                squares.add_(activation.square().sum((0, 2)))

            hook = layer.register_forward_pre_hook(collect)
            try:
                for inputs, lengths, *_ in batches(train, 1, False):
                    if int(lengths[0]) >= self.decoder.kernelLen:
                        self.forward_with_lengths(inputs.to(device), lengths)
            finally:
                hook.remove()
            if count < 2:
                raise ValueError('Too few valid AdaBN frames')
            layer.running_mean.copy_(sums / count)
            layer.running_var.copy_((squares / count - (sums / count).square()).clamp_min(0))
