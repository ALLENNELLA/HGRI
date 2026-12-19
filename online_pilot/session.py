"""Persistent online, test-then-train calibration. A policy sees only past observations."""
import copy
import hashlib
import random
import time
from collections import Counter

import torch
from rapidfuzz.distance import Levenshtein
from torch import nn

from experiment1_base import KERNEL, run_epoch
from registry import Registry
from toolbox import describe


ORDER = ('T2', 'A5', 'S3')
METHODS = ('A0', 'B2', 'A4', 'A5', 'S3', 'T2', 'cycle')
VERSIONS = ('B2', 'A4', 'A5', 'S3', 'T2')
WINDOW = 10


def schedule(name, round_number):
    if name == 'cycle':
        return ('A5', 'S3', 'T2')[(round_number - 1) % 3]
    if name == 'A0':
        return None
    if name not in METHODS:
        raise ValueError(name)
    return name


def sample_past(seed, count):
    # Keyed by decision time, independent of any policy RNG or prior action.
    size = count - WINDOW
    return random.Random(f'{seed}/{count}').sample(range(size), min(WINDOW, size))


def digest(module):
    h = hashlib.sha256()
    for name, value in module.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


class Bank(nn.Module):
    def __init__(self, adapter, seed, lr, order=ORDER):
        super().__init__()
        registry = Registry(adapter)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.layers = nn.ModuleDict({
                name: registry.build(dict(tool=name, position='input', strategy='freeze_backbone',
                                          learning_rate=lr)) for name in order if name != 'B2'})
        if order == ('B2',):
            self.layers['B2'] = adapter
        self.to(next(adapter.parameters()).device).eval().requires_grad_(False)
        self.optimizers = {k: torch.optim.AdamW(v.parameters(), lr=lr, weight_decay=0)
                           for k, v in self.layers.items()}
        self.versions = dict.fromkeys(order, 0)
        self.training_tool = None

    def forward(self, x, lengths):
        for name, layer in self.layers.items():
            # Bypass untouched identity transforms, including roundoff in temporal resampling.
            if name != 'B2' and (self.versions[name] or self.training_tool == name):
                x, lengths = layer(x, lengths)
        return x, lengths

    def fingerprints(self):
        return {k: digest(v) for k, v in self.layers.items()}

    def snapshot(self):
        return copy.deepcopy(dict(weights=self.state_dict(), versions=self.versions,
                                  optimizers={k: o.state_dict() for k, o in self.optimizers.items()}))

    def restore(self, snapshot):
        self.load_state_dict(snapshot['weights'])
        self.versions = snapshot['versions'].copy()
        for name, opt in self.optimizers.items():
            opt.load_state_dict(copy.deepcopy(snapshot['optimizers'][name]))

    def update(self, name, adapter, examples, steps):
        if name not in self.layers:
            raise ValueError('Unsupported online action')
        saved = self.snapshot()
        layer, optimizer = self.layers[name], self.optimizers[name]
        device = next(layer.parameters()).device
        self.training_tool = name
        layer.requires_grad_(True)
        layer.train(name == 'B2')
        losses = []
        try:
            for _ in range(steps):
                # A single batch per step. Only already-scored trials can be reordered.
                metrics, _ = run_epoch(adapter, examples, device, len(examples), optimizer, self)
                if not metrics['optimizer_steps']:
                    raise FloatingPointError('No feasible CTC targets')
                if not all(torch.isfinite(p).all() for p in layer.parameters()):
                    raise FloatingPointError('Non-finite parameters')
                losses.append(metrics['ctc'])
            self.versions[name] += 1
            return dict(status='updated', steps=steps, losses=losses,
                        ctc_infeasible=metrics['ctc_infeasible'])
        except (FloatingPointError, RuntimeError) as exc:
            self.restore(saved)
            if isinstance(exc, RuntimeError) and 'non-finite' not in str(exc).lower():
                raise
            return dict(status='rolled_back', steps=0, reason=str(exc))
        finally:
            optimizer.zero_grad(set_to_none=True)
            layer.eval().requires_grad_(False)
            self.training_tool = None


class Session:
    def __init__(self, adapter, reference, context, method, steps=3, lr=0.003, policy=None):
        if type(steps) is not int or not 1 <= steps <= 100:
            raise ValueError('Invalid number of gradient steps')
        self.adapter = (copy.deepcopy(adapter) if method == 'B2' else adapter).eval().requires_grad_(False)
        self.device = next(adapter.parameters()).device
        self.reference = reference
        order = (method,) if method in ('A4', 'B2') else ORDER
        self.config = dict(context=context, method=method, steps=steps, lr=lr, order=list(order))
        self.bank = Bank(self.adapter, context['seed'], lr, order)
        self.raw_cache = None
        self.policy = policy
        self.seen, self.trials, self.events = [], [], []
        self.ids = set()
        self.errors = self.tokens = 0

    def clock(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    @torch.no_grad()
    def predict(self, signal):
        x = signal[None].to(self.device)
        if len(signal) < KERNEL:
            x = nn.functional.pad(x, (0, 0, 0, KERNEL - len(signal)))
        x, sizes = self.bank(x, torch.tensor([len(signal)]))
        logits, lengths = self.adapter(x, sizes)
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Invalid prediction')
        frames = logits[0, :int(lengths[0])].argmax(-1).cpu()
        return [v for v in frames.unique_consecutive().tolist() if v]

    def observe(self, example):
        signal, label, uid = example
        if uid in self.ids:
            raise ValueError('Repeated trial')
        start = self.clock()
        hypothesis = self.predict(signal)
        elapsed = self.clock() - start
        reference = label.tolist()
        ops = Counter(e.tag for e in Levenshtein.editops(reference, hypothesis))
        self.errors += sum(ops.values())
        self.tokens += len(reference)
        self.trials.append(dict(index=len(self.trials)+1, trial=uid, versions=self.bank.versions.copy(),
                                hypothesis=hypothesis, tokens=len(reference), insert=ops['insert'],
                                delete=ops['delete'], replace=ops['replace'], errors=sum(ops.values()),
                                cumulative_errors=self.errors, cumulative_tokens=self.tokens,
                                cumulative_per=100*self.errors/self.tokens, inference_s=elapsed))
        self.ids.add(uid)
        self.seen.append(example)
        if len(self.seen) % WINDOW == 0:
            self.decide()

    def decide(self):
        count = len(self.seen)
        recent = self.seen[-WINDOW:]
        replay = sample_past(self.config['context']['seed'], count)
        start = self.clock()
        if self.raw_cache is not None and count in self.raw_cache:
            raw = self.raw_cache[count]
        else:
            raw = self.reference.measure(describe(recent))
            if self.raw_cache is not None:
                self.raw_cache[count] = raw
        unchanged = self.config['method'] == 'B2' or not any(self.bank.versions.values())
        state = dict(after=count, raw=raw,
                     residual=raw if unchanged else self.reference.measure(describe(recent, self.bank, self.device)),
                     versions=self.bank.versions.copy(),
                     recent_errors=sum(t['errors'] for t in self.trials[-WINDOW:]),
                     recent_tokens=sum(t['tokens'] for t in self.trials[-WINDOW:]))
        measured = self.clock()
        action = (self.policy(copy.deepcopy(state)) if self.policy is not None
                  else schedule(self.config['method'], count // WINDOW))
        chosen = self.clock()
        before = self.bank.fingerprints()
        begin = self.clock()
        result = dict(status='held', steps=0)
        if action is not None:
            result = self.bank.update(action, self.adapter, recent + [self.seen[i] for i in replay],
                                      self.config['steps'])
        end = self.clock()
        after = self.bank.fingerprints()
        changed = {k for k in before if before[k] != after[k]}
        if changed - ({action} if result['status'] == 'updated' else set()):
            raise AssertionError('Frozen parameters changed')
        self.events.append(dict(**state, action=action, **result, versions_after=self.bank.versions.copy(),
                                replay_indices=[i+1 for i in replay] if action else [],
                                hashes_before=before, hashes_after=after,
                                detection_s=measured-start, decision_s=chosen-measured,
                                training_s=end-begin if action else 0.0))

    def save(self, path):
        torch.save(dict(config=self.config, bank=self.bank.snapshot(),
                        torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.type=='cuda' else None,
                        trials=self.trials, events=self.events), path)

    def resume(self, path, prefix):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint['config'] != self.config:
            raise ValueError('Scenario, model or policy mismatch')
        trials = checkpoint['trials']
        if [s[2] for s in prefix] != [t['trial'] for t in trials]:
            raise ValueError('Replay prefix differs')
        self.bank.restore(checkpoint['bank'])
        if 'torch_rng' in checkpoint:
            torch.set_rng_state(checkpoint['torch_rng'])
            if self.device.type == 'cuda' and checkpoint['cuda_rng'] is not None:
                torch.cuda.set_rng_state(checkpoint['cuda_rng'], self.device)
        self.seen = list(prefix)
        self.ids = {s[2] for s in prefix}
        self.trials, self.events = trials, checkpoint['events']
        self.errors = sum(t['errors'] for t in trials)
        self.tokens = sum(t['tokens'] for t in trials)
