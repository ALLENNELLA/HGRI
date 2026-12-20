import unittest
import sys

import torch
from torch import nn

from candidate_experiment import audit_parameters, condition_methods, configure
from candidate_interventions import COMBINED, GEOMETRY, STATISTICAL, AdaptedDecoder, coral_matrix, covariance, moments
from experiment1_extension import build_decoder, cloned_state


class CandidateTests(unittest.TestCase):
    def test_tangent_rotation_and_frame_covariance(self):
        if WAVE != 4:
            self.skipTest('Tangent rotation experiment batch only')
        from candidate_geometry import temporal_covariance_map, unpaired_rotation, unvectorize_symmetric, vectorize_symmetric

        rng = torch.Generator().manual_seed(42)
        random = torch.randn(6, 6, generator=rng, dtype=torch.float64)
        shift = torch.matrix_exp(0.05 * (random - random.T))
        history = torch.randn(98, 6, generator=rng, dtype=torch.float64) * torch.arange(1, 7)
        target = history @ shift
        rotation = unpaired_rotation(history, target, rank=6)
        torch.testing.assert_close(target @ rotation, history)
        matrix_log = unvectorize_symmetric(history[0], 3)
        torch.testing.assert_close(vectorize_symmetric(matrix_log), history[0])
        covariance_matrix = torch.matrix_exp(matrix_log)
        mapper = temporal_covariance_map(covariance_matrix, 0.8, rotation)
        expected = torch.matrix_exp(unvectorize_symmetric(0.8 * (history[0] @ rotation), 3))
        torch.testing.assert_close(mapper.T @ covariance_matrix @ mapper, expected)

    def test_cycle_direction_and_optimizers(self):
        if WAVE != 3:
            self.skipTest('CycleGAN experiment batch only')
        from candidate_cycle import cycle_outputs, fit_cycle

        class Translation(nn.Module):
            def __init__(self, shift):
                super().__init__()
                self.shift = shift

            def forward(self, frames):
                return frames + self.shift

        generator = torch.Generator().manual_seed(42)
        history = torch.randn(768, 4, generator=generator) - 1
        target = history + 3
        mapped_history, mapped_target, cycle, identity = cycle_outputs(Translation(-3), Translation(3), history, target)
        torch.testing.assert_close(mapped_history, history)
        torch.testing.assert_close(mapped_target, target)
        torch.testing.assert_close(cycle, torch.zeros(()), atol=1e-6, rtol=0)
        torch.testing.assert_close(identity, torch.tensor(6.))
        torch.manual_seed(43)
        decoder = nn.Linear(4, 4)
        model = AdaptedDecoder(decoder, 'I09', 4)
        configure(model, 'I09', 'E1')
        initial = cloned_state(model)
        torch.testing.assert_close(model.to_history(history), history, atol=0, rtol=0)
        evaluations = iter(({'per': 1., 'ctc': 1.}, {'per': 0., 'ctc': 1.}))
        selected, trajectory, details = fit_cycle(model, [(target, None, None)], history, lambda: next(evaluations),
                                                   torch.device('cpu'), 42, True)
        self.assertEqual(selected, 1)
        self.assertEqual(trajectory[-1]['optimizer_steps'], 6)
        self.assertEqual(details['target_frames'], len(target))
        changed = audit_parameters(model, initial)['changed']
        self.assertTrue(changed and all(name.startswith('to_history.') for name in changed))

    def test_factor_rotation_and_riemannian_reference(self):
        if WAVE != 2:
            self.skipTest('Second experiment batch only')
        from candidate_geometry import align_loadings, mean_and_dispersion, symmetric_log

        generator = torch.Generator().manual_seed(43)
        loadings = torch.randn(24, 10, generator=generator, dtype=torch.float64)
        rotation = torch.linalg.qr(torch.randn(10, 10, generator=generator, dtype=torch.float64))[0]
        mapped, stable = align_loadings(loadings, loadings @ rotation)
        torch.testing.assert_close(loadings @ rotation @ mapped, loadings)
        self.assertEqual(len(stable), 12)
        matrices = torch.diag_embed(torch.tensor([[1., 2.], [4., 8.]], dtype=torch.float64))
        center, spread = mean_and_dispersion(matrices)
        torch.testing.assert_close(center, torch.diag(torch.tensor([2., 4.], dtype=torch.float64)))
        self.assertGreater(float(spread), 0)
        torch.testing.assert_close(torch.matrix_exp(symmetric_log(matrices)), matrices)

    def test_moment_alignment_and_coral_direction(self):
        generator = torch.Generator().manual_seed(42)
        history = torch.randn(600, 4, generator=generator, dtype=torch.float64)
        target = history @ torch.tensor([[2, 1, 0, 0], [0, 3, 1, 0], [0, 0, 0.4, 1], [1, 0, 0, 2]], dtype=torch.float64)
        target = target + 3
        reference = moments([(history, None, None)], 'cpu', covariance=True)
        target_moment = moments([(target, None, None)], 'cpu', covariance=True)
        align = AdaptedDecoder(nn.Identity(), 'I01', 4).double()
        align.fit_statistics([(target, None, None)], reference, 'cpu')
        corrected = target * align.scale + align.offset
        torch.testing.assert_close(corrected.mean(0), history.mean(0))
        torch.testing.assert_close(corrected.var(0), history.var(0))
        source_cov, target_cov = covariance(reference), covariance(target_moment)
        eye = torch.eye(4, dtype=torch.float64)
        matrix = coral_matrix(target_cov, source_cov)
        torch.testing.assert_close(matrix.T @ (target_cov + eye) @ matrix, source_cov + eye)
        torch.testing.assert_close(coral_matrix(source_cov, source_cov), eye)

    @unittest.skipUnless(torch.cuda.is_available(), 'GPU required for the Fogg decoder')
    def test_identity_and_gradient_on_both_decoders(self):
        torch.manual_seed(42)
        device = torch.device('cuda')
        stats = {'t12': (torch.zeros(8), torch.ones(8)), 't17': (torch.zeros(4), torch.ones(4))}
        inputs = torch.randn(1, 64, 8, device=device)
        lengths = torch.tensor([64])
        for joint in (False, True):
            decoder = build_decoder(joint, stats, 't12', device).eval()
            baseline, base_lengths = AdaptedDecoder(decoder, 'A0', 8).forward_with_lengths(inputs, lengths)
            methods = condition_methods(joint, WAVE)
            for strategy, method in methods:
                if strategy == 'control':
                    continue
                with self.subTest(joint=joint, strategy=strategy, method=method):
                    replica = build_decoder(joint, stats, 't12', device)
                    replica.load_state_dict(decoder.state_dict())
                    model = AdaptedDecoder(replica, method, 8).to(device)
                    groups, _ = configure(model, method, strategy)
                    original = cloned_state(model)
                    emissions, actual_lengths = model.forward_with_lengths(inputs, lengths)
                    torch.testing.assert_close(emissions, baseline, rtol=0, atol=0)
                    torch.testing.assert_close(actual_lengths, base_lengths)
                    if method == 'I07':
                        trial = [(inputs[0].cpu(), torch.tensor([1]), 'synthetic')]
                        model.fit_statistics(trial, None, device)
                        changes = audit_parameters(model, original)['changed']
                        self.assertEqual(sum(name.endswith('running_mean') for name in changes), 3)
                        self.assertEqual(sum(name.endswith('running_var') for name in changes), 3)
                    if method in (*STATISTICAL, *GEOMETRY, 'I09'):
                        continue
                    optimizer = torch.optim.AdamW(groups, weight_decay=0)
                    log_probs = emissions.log_softmax(-1).transpose(0, 1)
                    loss = nn.CTCLoss()(log_probs, torch.tensor([1, 2], device=device), actual_lengths, torch.tensor([2]))
                    loss.backward()
                    self.assertTrue(all(parameter.grad is None for parameter in model.parameters() if not parameter.requires_grad))
                    optimizer.step()
                    changed = audit_parameters(model, original)['changed']
                    local = {'I11': 'bias', 'I12': 'bias', 'I13': 'weight'}.get(method.split('+')[-1], 'gain')
                    if method == 'I05':
                        self.assertTrue(any(name.startswith(('hammer.', 'film.')) for name in changed))
                    else:
                        self.assertTrue(any(name.endswith(local) for name in changed))
                    if method.split('+')[-1] in ('I11', 'I12'):
                        perturbed, _ = model.forward_with_lengths(inputs, lengths)
                        fixed = slice(0, 1) if method == 'I11' else slice(1, None)
                        torch.testing.assert_close(perturbed[..., fixed], baseline[..., fixed], rtol=0, atol=0)
                    if method in COMBINED:
                        signal = inputs[0].cpu() + 3
                        reference = moments([(inputs[0].cpu(), None, None)], device, covariance=True)
                        model.fit_statistics([(signal, None, None)], reference, device)
                        torch.testing.assert_close(signal.to(device) * model.scale + model.offset, inputs[0])


WAVE = next((wave for wave in (2, 3, 4, 5) if f'--wave{wave}' in sys.argv), 1)
if __name__ == '__main__':
    if WAVE != 1:
        sys.argv.remove(f'--wave{WAVE}')
    unittest.main(verbosity=2)
