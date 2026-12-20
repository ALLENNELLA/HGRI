import argparse
import json

import torch
from rapidfuzz.distance import Levenshtein

from candidate_experiment import OUTPUT, baseline_file, digest, load_history
from experiment1_base import normalize, run_epoch, setup, write_json
from experiment1_extension import LEGACY, OUT, SEEDS, build_decoder, load_subject, make_plan


def audit_controls(scenario_key=None, seed_filter=None):
    days, protocol = make_plan()
    if protocol != json.loads((OUT / 'protocol.json').read_text()):
        raise ValueError('Split checksums differ from the experiment protocol')
    device = torch.device('cuda')
    verified, waiting, failed = 0, [], []
    scenarios = {scenario_key: protocol['scenarios'][scenario_key]} if scenario_key else protocol['scenarios']
    for key, scenario in scenarios.items():
        for seed in (seed_filter,) if seed_filter is not None else SEEDS:
            try:
                checkpoint_path, checkpoint, stats = load_history(key, scenario, seed)
            except FileNotFoundError:
                waiting.append([key, seed])
                continue
            checkpoint_hash = digest(checkpoint_path)
            setup(seed)
            joint = scenario['architecture'] == 'Fogg MU5'
            for subject, targets in scenario['targets'].items():
                model = build_decoder(joint, stats, subject, device).eval()
                for day in targets:
                    data = None
                    for method in ('A0', 'B2', 'B2-matched'):
                        path = baseline_file(key, subject, seed, day, method)
                        if not path.exists():
                            waiting.append([key, subject, day, seed, method])
                            continue
                        output = OUTPUT / 'control_audits' / key / subject / str(seed) / day / f'{method}.json'
                        generated = path.parent / 'independent_audit.json'
                        metrics_hash = digest(path)
                        if output.exists():
                            prior = json.loads(output.read_text())
                            if prior['metrics_sha256'] == metrics_hash and prior['history_sha256'] == checkpoint_hash:
                                if prior['weights_sha256'] is None or digest(path.with_name(prior['weights_file'])) == prior['weights_sha256']:
                                    verified += 1
                                    continue
                        expected = json.loads(path.read_text())['test']
                        weights_path = None
                        try:
                            if generated.exists():
                                replay = json.loads(generated.read_text())
                                weights_path = path.with_name('weights.pt')
                                if (replay['history_sha256'] != checkpoint_hash or replay['delta_sha256'] != digest(weights_path)
                                        or replay['per'] != expected['per']):
                                    raise ValueError('Candidate control replay does not match its saved artifacts')
                                tokens, edits = replay['reference_tokens'], replay['errors']
                            else:
                                model.load_state_dict(checkpoint['model'])
                                if method != 'A0':
                                    weights_path = path.with_name('parameters.pt')
                                    weights = torch.load(weights_path, map_location='cpu', weights_only=True)
                                    model.load_state_dict(weights if key in LEGACY and method == 'B2' else weights['model'])
                                if data is None:
                                    data = load_subject(subject, days[subject][day]['test'])
                                    normalize(data, *stats[subject])
                                metrics, predictions = run_epoch(model, data, device, 1, save_output=True)
                                previous = json.loads(path.with_name('test_predictions.json').read_text())
                                if predictions != previous or metrics != expected:
                                    raise ValueError('Held-out predictions or metrics differ')
                                tokens = sum(len(item['reference']) for item in predictions)
                                edits = sum(Levenshtein.distance(item['reference'], item['hypothesis']) for item in predictions)
                            if 100 * edits / tokens != expected['per']:
                                raise ValueError('The independent edit-distance PER differs')
                            output.parent.mkdir(parents=True, exist_ok=True)
                            write_json(output, dict(per=expected['per'], reference_tokens=tokens, errors=edits,
                                                    history_sha256=checkpoint_hash, metrics_sha256=metrics_hash,
                                                    weights_file=weights_path.name if weights_path else None,
                                                    weights_sha256=digest(weights_path) if weights_path else None,
                                                    metrics_file=str(path)))
                            verified += 1
                        except (OSError, RuntimeError, ValueError, KeyError) as error:
                            failed.append([key, subject, day, seed, method, str(error)])
    print(json.dumps(dict(verified=verified, waiting=len(waiting), failed=failed), ensure_ascii=False), flush=True)
    return bool(failed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario')
    parser.add_argument('--seed', type=int, choices=SEEDS)
    args = parser.parse_args()
    raise SystemExit(audit_controls(args.scenario, args.seed))
