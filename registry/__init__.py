"""Only static, trusted factories are callable through the instruction interface."""

import math
from pathlib import Path

import yaml

from toolbox import DETECTORS
from toolbox.amplitude import interventions as amplitude
from toolbox.spatial import interventions as spatial
from toolbox.temporal import interventions as temporal


FACTORIES = {'amplitude': amplitude.build, 'spatial': spatial.build, 'temporal': temporal.build}
FREEZE = 'freeze_backbone'
JOINT = 'joint_training'
VERSION = 1
EPOCH_LIMIT = 100


class Registry:
    def __init__(self, adapter):
        self.model = adapter.capabilities()
        channels = adapter.channels
        counts = {'channels': channels, 'twice_channels': 2 * channels, 'rank8': 16 * channels,
                  'three_logits': 3, 'statistical': 0, 'grid': 0}
        self.tools = {}
        self.detectors = {}
        for family in DETECTORS:
            path = Path(__file__).resolve().parents[1] / 'toolbox' / family / 'config.yaml'
            config = yaml.safe_load(path.read_text(encoding='utf-8'))
            self.detectors.update(config['detectors'])
            for name, meta in config['tools'].items():
                if name in self.tools:
                    raise ValueError(f'Duplicate tool: {name}')
                if name == 'I03-center' and channels < 16:
                    continue
                if name == 'S3' and channels < 8:
                    continue
                kind = meta['parameters']
                gradient = counts[kind] > 0
                strategies = [FREEZE, JOINT] if gradient else [FREEZE]
                self.tools[name] = dict(
                    **meta, family=family, position='input', learned_parameters=counts[kind],
                    fit_labels='phoneme_sequence' if kind != 'statistical' else None,
                    validation_labels='phoneme_sequence',
                    strategies=[s for s in strategies if s in self.model['strategies']],
                    configurable=(['learning_rate', 'max_epochs'] if gradient else [])
                                 + (['max_scale'] if name in ('A4', 'A5') else []),
                    validation=['per', 'ctc', *meta['targets']], rollback='discard_candidate_restore_base')
        if any(set(tool['targets']) - self.detectors.keys() for tool in self.tools.values()):
            raise ValueError('Unknown detector in tool metadata')

    def catalog(self):
        return {'version': VERSION, **self.model, 'detectors': self.detectors, 'tools': self.tools,
                'options': {'learning_rate': {'default': 0.003, 'exclusive_min': 0, 'max': 0.1},
                            'max_epochs': {'default': 16, 'min': 1, 'max': EPOCH_LIMIT},
                            'max_scale': {'exclusive_min': 1, 'max': 100, 'default': None}}}

    def get(self, name):
        if not isinstance(name, str) or name not in self.tools:
            raise ValueError(f'Unknown or incompatible tool: {name}')
        return self.tools[name]

    def validate(self, request):
        if not isinstance(request, dict):
            raise ValueError('Expected a JSON object')
        tool = self.get(request.get('tool'))
        required = {'tool', 'position', 'strategy'}
        allowed = required | {'fallback'} | set(tool['configurable'])
        if not required <= request.keys() or request.keys() - allowed:
            raise ValueError(f'Invalid fields for {request["tool"]}: required {sorted(required)}, allowed {sorted(allowed)}')
        position = request['position']
        if position != tool['position'] or 'transform' not in self.model['positions'].get(position, []):
            raise ValueError('Incompatible model position')
        if request['strategy'] not in tool['strategies']:
            raise ValueError('Unsupported training strategy')
        options = dict(request)
        if tool['learned_parameters']:
            epochs = options.setdefault('max_epochs', 16)
            if type(epochs) is not int or not 1 <= epochs <= EPOCH_LIMIT:
                raise ValueError('Invalid epoch count')
            options.setdefault('learning_rate', 0.003)
        for key, lower, upper in [('learning_rate', 0, 0.1), ('max_scale', 1, 100)]:
            if key in options:
                value = options[key]
                if type(value) not in (int, float) or not lower < value <= upper or not math.isfinite(value):
                    raise ValueError(f'Invalid {key}')
        if 'fallback' in options:
            if options['fallback'] == options['tool']:
                raise ValueError('Fallback must be a different tool')
            self.fallback(options)
        return options

    def fallback(self, plan):
        target = self.get(plan['fallback'])
        keys = ['position', 'strategy', *target['configurable']]
        return self.validate({'tool': plan['fallback'], **{k: plan[k] for k in keys if k in plan}})

    def build(self, instruction):
        plan = self.validate(instruction)
        meta = self.get(plan['tool'])
        return FACTORIES[meta['family']](plan['tool'], self.model['channels'], plan)
