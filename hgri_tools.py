"""Command-line entry for the HGRI calibration toolkit. No target test inputs are loaded."""

import argparse
import json
from pathlib import Path
import random
import tempfile
import time

import torch

from agent import rule_policy
from candidate_experiment import digest, load_history
from executor import Executor, restore
from evaluation import evaluate
from experiment1_base import normalize, setup
from experiment1_extension import OUT, SEEDS, build_decoder, eligible_fogg, load_subject, make_plan
from models import adapt
from registry import Registry
from toolbox import Reference, describe


def prepare(scenario, subject, day, seed, device):
    setup(seed)
    days, protocol = make_plan()
    if protocol != json.loads((OUT / 'protocol.json').read_text()):
        raise ValueError('Experiment split checksums differ from the registered protocol')
    spec = protocol['scenarios'][scenario]
    if day not in spec['targets'].get(subject, []):
        raise ValueError('Target is outside this subject and scenario')
    path, weights, stats = load_history(scenario, spec, seed)
    joint = spec['architecture'] == 'Fogg MU5'
    decoder = build_decoder(joint, stats, subject, device)
    decoder.load_state_dict(weights['model'])
    adapter = adapt(spec['architecture'], decoder.eval(), len(stats[subject][0]))
    context = {'scenario': scenario, 'subject': subject, 'day': day, 'seed': seed,
               'history_sha256': digest(path), 'split_sha256': protocol['split_hashes'][day]}
    return adapter, days[subject], spec['history'][subject], stats[subject], context


def build_reference(subject, history, records, stats, joint):
    descriptions = {}
    sample = []
    rng = random.Random(42)
    for day in history:
        trials = load_subject(subject, records[day]['train'])
        if joint:
            trials = [item for item in trials if eligible_fogg(item)]
        normalize(trials, *stats)
        descriptions[day] = describe(trials)
        sample.extend(rng.sample(trials, min(len(trials), max(1, 512 // len(history)))))
    return Reference(descriptions), sample


def run(args):
    device = torch.device('cuda')
    adapter, records, history, stats, context = prepare(args.scenario, args.subject, args.day, args.seed, device)
    registry = Registry(adapter)
    if args.action == 'catalog':
        return registry.catalog()
    policy = rule_policy
    if args.instruction is not None:
        plan = registry.validate(json.loads(args.instruction))

        def policy(observations, catalog):
            return plan

    started = time.perf_counter()
    reference, sample = build_reference(args.subject, history, records, stats, adapter.name == 'Fogg MU5')
    context['reference_seconds'] = time.perf_counter() - started
    executor = Executor(adapter, reference, sample, args.seed)
    train = load_subject(args.subject, records[args.day]['train'])
    normalize(train, *stats)
    if args.action == 'inspect':
        return {'context': context, 'observations': executor.inspect(train)}
    val = load_subject(args.subject, records[args.day]['val'])
    normalize(val, *stats)
    result = executor.run(train, val, policy)
    checkpoint = result.checkpoint()
    checkpoint['context'] = context
    with tempfile.TemporaryDirectory(dir=args.output.parent) as folder:
        temporary = Path(folder) / 'result'
        temporary.mkdir()
        torch.save(checkpoint, temporary / 'solution.pt')
        reloaded = restore(adapter, torch.load(temporary / 'solution.pt', map_location='cpu', weights_only=True))
        replay = evaluate(reloaded.adapter, reloaded.intervention, val)
        if replay != result.report['final_val']:
            raise ValueError('Reconstructed validation scores differ')
        result.report.update(context=context, version=registry.catalog()['version'], validation_replayed=True)
        (temporary / 'report.json').write_text(json.dumps(result.report, indent=2, allow_nan=False) + '\n')
        if args.output.exists():
            raise FileExistsError(args.output)
        temporary.rename(args.output)
    return result.report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('catalog', 'inspect', 'run'))
    parser.add_argument('--scenario', required=True)
    parser.add_argument('--subject', required=True)
    parser.add_argument('--day', required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--instruction', help='JSON object. Omit to use the built-in rule policy.')
    parser.add_argument('--output', type=Path, help='New directory for the validated solution and report')
    args = parser.parse_args()
    if args.action == 'run':
        if not args.output or args.output.exists():
            parser.error('Run requires a new output directory')
        args.output.parent.mkdir(parents=True, exist_ok=True)
    elif args.instruction is not None or args.output is not None:
        parser.error('Only run accepts --instruction or --output')
    print(json.dumps(run(args), allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
