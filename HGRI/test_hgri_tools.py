import json
import unittest
from unittest.mock import patch

import torch

from agent import rule_policy
from evaluation import evaluate
from executor import Executor, restore
from experiment1_base import setup
from experiment1_extension import build_decoder, cloned_state
from models import adapt
from registry import Registry
from toolbox import Reference, describe


def trials(tag, seed, count=5):
    generator = torch.Generator().manual_seed(seed)
    return [(torch.randn((70 + i, 20), generator=generator), torch.tensor([1, 2]), f'{tag}-{i}')
            for i in range(count)]


def instruction(tool, **extra):
    plan = {'tool': tool, 'strategy': 'freeze_backbone', 'position': 'input'}
    if tool not in ('I03-center', 'T1'):
        plan['max_epochs'] = 1
    return plan | extra


class DetectorTests(unittest.TestCase):
    def test_reference_and_shifts(self):
        samples = trials('history', 42)
        first = describe(samples)
        reference = Reference({'one': first, 'two': describe(trials('other', 43))})
        self.assertEqual(reference.counts, [5, 5])
        self.assertAlmostEqual(*reference.distribution['amplitude_shift'])
        changed = describe([(x * 2 + 3, None, i) for x, _, i in samples])
        shift = reference.measure(changed)
        self.assertGreater(shift['baseline_shift']['value'], 2)
        self.assertGreater(shift['amplitude_shift']['value'], 0.6)
        self.assertLess((changed.features['subspace_shift'] - first.features['subspace_shift']).norm(), 1e-5)
        self.assertLess((changed.features['temporal_shift'] - first.features['temporal_shift']).norm(), 1e-5)
        warped = describe([(x.repeat_interleave(2, dim=0), None, i) for x, _, i in samples])
        rotated = describe([(x.flip(-1), None, i) for x, _, i in samples])
        self.assertGreater((warped.features['temporal_shift'] - first.features['temporal_shift']).norm(), 1)
        self.assertGreater((rotated.features['subspace_shift'] - first.features['subspace_shift']).norm(), 0.2)
        with self.assertRaises(ValueError):
            Reference({'one': first})

    def test_rule(self):
        metrics = {key: {'percentile': 0} for key in describe(trials('a', 42)).features}
        catalog = {'tools': ('A4', 'A5', 'S3', 'T2')}
        self.assertIsNone(rule_policy({'metrics': metrics}, catalog))
        metrics['amplitude_shift']['percentile'] = 1
        self.assertEqual(rule_policy({'metrics': metrics}, catalog)['tool'], 'A4')
        metrics['baseline_shift']['percentile'] = 1
        metrics['subspace_shift']['percentile'] = 0.8
        plan = rule_policy({'metrics': metrics}, catalog)
        self.assertEqual((plan['tool'], plan['fallback']), ('A5', 'S3'))


@unittest.skipUnless(torch.cuda.is_available(), 'Fogg requires the experiment GPU runtime')
class ToolTests(unittest.TestCase):
    def setUp(self):
        setup(42)
        self.train = trials('train', 11)
        self.val = trials('val', 12, 3)
        self.history = trials('history', 13)
        self.reference = Reference({'d1': describe(self.history), 'd2': describe(trials('other', 14))})

    def adapter(self, joint=False):
        stats = {'t12': (torch.zeros(20), torch.ones(20))}
        model = build_decoder(joint, stats, 't12', torch.device('cuda')).eval()
        return adapt('Fogg MU5' if joint else 'Conformer', model, 20)

    def test_schema(self):
        adapter = self.adapter()
        registry = Registry(adapter)
        json.dumps(registry.catalog(), allow_nan=False)
        for invalid in [instruction('new'), instruction('A5', bias=[1]), instruction('A5', max_epochs=True),
                        instruction('T1', strategy='joint_training'), instruction('A4', position='encoder.middle'),
                        instruction('A4', max_scale=1), instruction('A5', fallback='A5'),
                        instruction('A5', strategy='joint_training', fallback='T1'),
                        instruction('S3', learning_rate=float('nan')), instruction('A5', max_epochs=101)]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                registry.validate(invalid)
        module = registry.build(instruction('A5', max_scale=2))
        module.parametrizations.log_scale.original.data.fill_(9)
        self.assertAlmostEqual(float(module.log_scale.exp().max().detach()), 2.0)
        self.assertEqual(sum(p.numel() for p in module.parameters()), 40)

    def test_tools_on_both_models(self):
        for joint in (False, True):
            adapter = self.adapter(joint)
            registry = Registry(adapter)
            original = cloned_state(adapter)
            runner = Executor(adapter, self.reference, self.history, 42)
            for position in adapter.capabilities()['positions']:
                self.assertIsInstance(adapter.resolve(position), torch.nn.Module)
            for name, spec in registry.tools.items():
                for strategy in spec['strategies']:
                    with self.subTest(model=adapter.name, tool=name, strategy=strategy):
                        plan = instruction(name, strategy=strategy)
                        result = runner.run(self.train, self.val, lambda *_: plan)
                        attempt = result.report['attempts'][0]
                        self.assertNotIn('error', attempt)
                        self.assertEqual(attempt['tool_parameters'], spec['learned_parameters'])
                        if spec['learned_parameters']:
                            self.assertEqual(attempt['optimizer_steps'], 1)
                        self.assertLessEqual(result.report['final_val']['per'], result.report['baseline_val']['per'])
                        replay = restore(adapter, result.checkpoint())
                        self.assertEqual(evaluate(replay.adapter, replay.intervention, self.val), result.report['final_val'])
                        self.assertTrue(all(torch.equal(v.cpu(), original[k]) for k, v in adapter.state_dict().items()))

    def test_rollback_and_fallback(self):
        adapter = self.adapter()
        runner = Executor(adapter, self.reference, self.history, 42)
        plan = instruction('A5', strategy='joint_training', fallback='S3', max_scale=2)
        with patch('executor.improved', return_value=False):
            result = runner.run(self.train, self.val, lambda *_: plan)
            separate = runner.run(self.train, self.val, lambda *_: instruction('S3', strategy='joint_training'))
        self.assertEqual([r['plan']['tool'] for r in result.report['attempts']], ['A5', 'S3'])
        self.assertEqual(result.report['attempts'][1]['validation'], separate.report['attempts'][0]['validation'])
        self.assertEqual(result.report['status'], 'rolled_back')
        self.assertIsNone(result.intervention)
        self.assertEqual(evaluate(result.adapter, None, self.val), result.report['baseline_val'])
        with self.assertRaises(ValueError):
            runner.run(self.train, self.train, lambda *_: plan)


if __name__ == '__main__':
    unittest.main()
