"""Run from HGRI with HGRI and the v1 dependencies in PYTHONPATH."""
import argparse
import csv
import json
from pathlib import Path

import torch

from hgri_tools import prepare
from session import Session, digest, schedule, WINDOW, METHODS, VERSIONS
from stream import day_stream, history_reference


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def counts(rows):
    result = {k: sum(r[k] for r in rows) for k in ('tokens', 'insert', 'delete', 'replace', 'errors')}
    result['per'] = 100 * result['errors'] / result['tokens']
    return result


def verify(session, stream):
    n = len(stream)
    if [t['trial'] for t in session.trials] != [x[2] for x in stream] or len(session.events) != n//WINDOW:
        raise ValueError('Lost or reordered trial')
    versions = dict.fromkeys(session.bank.versions, 0)
    for i, row in enumerate(session.trials, 1):
        assert row['versions'] == versions and row['index'] == i
        if i % WINDOW:
            continue
        event = session.events[i//WINDOW-1]
        assert event['after'] == i and event['versions'] == versions
        name = schedule(session.config['method'], i//WINDOW)
        assert event['action'] == name
        if name:
            assert event['status'] == 'updated' and event['steps'] == session.config['steps']
            assert event['hashes_before'][name] != event['hashes_after'][name]
            assert all(1 <= j <= i-WINDOW for j in event['replay_indices'])
            versions[name] += 1
        assert event['versions_after'] == versions
    assert versions == session.bank.versions


def run(args, references=None):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    device = torch.device('cuda')
    adapter, days, history, stats, context = prepare(args.scenario, args.subject, args.day, args.seed, device)
    if adapter.name != 'Conformer' or any(day >= args.day for day in history):
        raise ValueError('Pilot requires an earlier Conformer history')
    stream, metadata = day_stream(args.subject, days[args.day], stats)
    print('target', context, len(stream), flush=True)
    if references is None:
        references = {}
    key = (context['history_sha256'], args.subject, tuple(history))
    if key not in references:
        references[key] = history_reference(args.subject, days, history, stats)
    ref = references[key]
    raw_cache = {}
    context.update(channels=adapter.channels, model=adapter.name)
    report = dict(context=context, reference=ref.report(), steps=args.steps, lr=args.lr,
                  b2_lr=args.b2_lr, cached_raw_by_window=True,
                  window=WINDOW, methods={}, checks={})
    frozen = digest(adapter)
    # Warm the inference path before timing.
    Session(adapter, ref, context, 'A0').predict(stream[0][0])
    trials, windows, decisions, totals = [], [], {}, []
    first, replays = None, None
    for method in args.methods:
        rate = args.b2_lr if method == 'B2' else args.lr
        torch.manual_seed(args.seed)
        def fresh():
            s = Session(adapter, ref, context, method, args.steps, rate)
            s.raw_cache = raw_cache
            return s

        session = fresh()
        for i, example in enumerate(stream, 1):
            session.observe(example)
            if method == 'cycle' and i in set([40,10,10*((len(stream)//10)//2),10*(len(stream)//10-1)]):
                session.save(out / f'cycle_{i}.pt')
        session.save(out / f'{method}_final.pt')
        verify(session, stream)
        assert frozen == digest(adapter)
        prefix = [t['hypothesis'] for t in session.trials[:WINDOW]]
        if first is None:
            first = prefix
        assert first == prefix
        if method != 'A0':
            replay = [e['replay_indices'] for e in session.events]
            if replays is None:
                replays = replay
            assert replays == replay
        if method == 'cycle' and len(stream) > 40 and not args.skip_resume_test:
            restored = fresh()
            restored.resume(out / 'cycle_40.pt', stream[:40])
            for example in stream[40:]:
                restored.observe(example)
            verify(restored, stream)
            for a, b in zip(session.trials, restored.trials):
                assert all(a[k] == b[k] for k in a if k != 'inference_s')
            for a, b in zip(session.events, restored.events):
                assert all(a[k] == b[k] for k in ('action', 'replay_indices', 'versions_after'))
            report['checks']['resume'] = dict(from_trial=40, identical_predictions=len(stream)-40,
                                              max_parameter_delta=max(float((p-q).abs().max()) for p, q in
                                                                      zip(session.bank.parameters(), restored.bank.parameters())))
            assert report['checks']['resume']['max_parameter_delta'] < 1e-5
        rows = session.trials
        decisions[method] = session.events
        for t, meta in zip(rows, metadata):
            trials.append(dict(method=method, **meta, **{k: v for k, v in t.items()
                               if k not in ('trial', 'versions', 'hypothesis')},
                               **{k:t['versions'].get(k,0) for k in VERSIONS}))
        for j in range(0, len(rows), WINDOW):
            block = rows[j:j+WINDOW]
            windows.append(dict(method=method, start=j+1, end=j+len(block), **counts(block),
                                cumulative_errors=block[-1]['cumulative_errors'],
                                cumulative_per=block[-1]['cumulative_per'],
                                previous_action=(session.events[j//WINDOW-1]['action'] if j else None)))
        result = dict(method=method, trials=len(rows), **counts(rows), decisions=len(session.events),
                      updates=sum(session.bank.versions.values()), lr=rate if method!='A0' else 0,
                      **{k:session.bank.versions.get(k,0) for k in VERSIONS},
                      inference_s=sum(t['inference_s'] for t in rows),
                      **{k: sum(e[k] for e in session.events)
                         for k in ('detection_s','decision_s','training_s','steps')})
        totals.append(result)
        report['methods'][method] = result
        print(result, flush=True)
    report['checks'].update(frozen_history_copy=True, matching_prefix=True, matched_replay=True,
                            chronological=True, verified_versions=True)
    write_csv(out / 'trials.csv', trials)
    write_csv(out / 'windows.csv', windows)
    write_csv(out / 'summary.csv', totals)
    for name, value in [('events', decisions), ('report', report)]:
        (out / f'{name}.json').write_text(json.dumps(value, indent=2, allow_nan=False))
    print('passed', report['checks'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', default='t15_h42')
    parser.add_argument('--subject', default='t15')
    parser.add_argument('--day', required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, default=3)
    parser.add_argument('--lr', type=float, default=.003)
    parser.add_argument('--b2-lr', type=float, default=.0001)
    parser.add_argument('--skip-resume-test', action='store_true')
    parser.add_argument('--methods', nargs='+', choices=METHODS,
                        default=['A0','A5','cycle'])
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
