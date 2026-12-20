import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from experiment1_base import setup
from experiment1_extension import build_decoder
from models import adapt
from session import Session, sample_past, digest
from stream import ordered
from test_hgri_tools import trials
from toolbox import Reference, describe


class StreamTests(unittest.TestCase):
    def test_order_and_replay(self):
        items = [dict(id=str(k), block=k//10, trial_order=k%10) for k in [13, 10, 2, 1]]
        self.assertEqual([r['id'] for k, r in ordered('t17', items)], ['1','2','10','13'])
        with self.assertRaises(ValueError):
            ordered('t17', items + items)
        for n in range(10, 571, 10):
            replay = sample_past(42, n)
            self.assertEqual(len(set(replay)), min(10, n-10))
            self.assertTrue(all(i < n-10 for i in replay))


class OnlineTests(unittest.TestCase):
    def setUp(self):
        setup(42)
        model = build_decoder(False, {'t15': (torch.zeros(20), torch.ones(20))}, 't15',
                              torch.device('cuda')).eval()
        self.adapter = adapt('Conformer', model, 20)
        self.ref = Reference({str(i): describe(trials('ref', i)) for i in (1,2)})
        self.data = trials('day', 50, 24)

    def fresh(self, method='cycle', **kwargs):
        return Session(self.adapter, self.ref, {'seed': 42}, method, steps=1, **kwargs)

    def test_future_labels_and_tail(self):
        a, b = self.fresh(), self.fresh()
        for i, (x, y, key) in enumerate(self.data):
            a.observe((x, y, key))
            b.observe((x, y if i < 10 else y.flip(0), key))
        self.assertEqual([t['hypothesis'] for t in a.trials[:20]],
                         [t['hypothesis'] for t in b.trials[:20]])
        self.assertEqual(a.events[0]['action'], b.events[0]['action'])
        self.assertEqual(a.events[0]['residual'], b.events[0]['residual'])
        self.assertEqual(len(a.events), 2)
        self.assertEqual(a.trials[-1]['versions'], {'A5':1,'S3':1,'T2':0})
        with self.assertRaises(ValueError):
            a.observe(self.data[0])

    def test_rollback_and_restore(self):
        a = self.fresh('A5')
        for t in self.data[:10]:
            a.observe(t)
        prior = a.bank.fingerprints()
        opt = a.bank.optimizers['A5']
        previous = next(iter(opt.state.values()))['step'].item()
        original = opt.step

        def fail():
            original()
            raise FloatingPointError('deliberate test')

        with patch.object(opt, 'step', side_effect=fail):
            for t in self.data[10:20]:
                a.observe(t)
        self.assertEqual(a.events[-1]['status'], 'rolled_back')
        self.assertEqual(a.bank.fingerprints(), prior)
        self.assertEqual(next(iter(opt.state.values()))['step'].item(), previous)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'checkpoint.pt'
            a.save(path)
            with self.assertRaises(ValueError):
                self.fresh('A5').resume(path, self.data[:19])
            with self.assertRaises(ValueError):
                self.fresh('T2').resume(path, self.data[:20])

    def test_reject_unknown_action(self):
        a = self.fresh(policy=lambda state: 'invalid')
        with self.assertRaises(ValueError):
            for t in self.data[:10]:
                a.observe(t)

    def test_new_arms_and_full_tune_restore(self):
        original = digest(self.adapter)
        for method, lr in [('A4', .003),('B2', .0001)]:
            a = self.fresh(method, lr=lr)
            for item in self.data[:10]:
                a.observe(item)
            self.assertEqual(a.bank.versions, {method:1})
            self.assertEqual(digest(self.adapter), original)
            self.assertEqual(digest(a.adapter) == original, method != 'B2')
            self.assertFalse(a.adapter.training)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / 'state.pt'
                a.save(path)
                for item in self.data[10:]:
                    a.observe(item)
                b = self.fresh(method, lr=lr)
                b.resume(path, self.data[:10])
                for item in self.data[10:]:
                    b.observe(item)
            self.assertEqual(a.errors, b.errors)
            self.assertEqual(a.bank.versions, b.bank.versions)
            for v,w in zip(a.bank.parameters(), b.bank.parameters()):
                torch.testing.assert_close(v, w, atol=1e-5, rtol=1e-5)


if __name__ == '__main__':
    unittest.main()
