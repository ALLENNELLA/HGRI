"""Recompute the pilot tables and compare the no-update arm with its offline counterpart."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def audit(root, offline):
    report = json.loads((root / 'report.json').read_text())
    events = json.loads((root / 'events.json').read_text())
    context = report['context']
    trials = defaultdict(list)
    windows = defaultdict(list)
    for row in read(root / 'trials.csv'):
        trials[row['method']].append(row)
    for row in read(root / 'windows.csv'):
        windows[row['method']].append(row)
    assert set(trials) == set(windows) == set(events) == set(report['methods'])
    order = [(int(t['block']), int(t['within_block_key'])) for t in trials['A0']]
    assert order == sorted(set(order))
    n = len(order)
    for method, records in trials.items():
        assert len(records) == n and len(windows[method]) == (n+9)//10
        assert len(events[method]) == n//10
        errors = tokens = 0
        for i, (row, base) in enumerate(zip(records, trials['A0']), 1):
            assert all(row[k] == base[k] for k in ('block','within_block_key','partition','tokens'))
            assert int(row['index']) == i
            errors += sum(int(row[k]) for k in ('insert','delete','replace'))
            tokens += int(row['tokens'])
            assert (errors,tokens) == (int(row['cumulative_errors']),int(row['cumulative_tokens']))
            assert abs(100*errors/tokens-float(row['cumulative_per'])) < 1e-8
            if i <= 10:
                assert row['errors'] == base['errors']
            if i > 10:
                state = events[method][(i-1)//10-1]['versions_after']
                assert all(int(row[k]) == state[k] for k in state)
        for j, w in enumerate(windows[method]):
            batch = records[10*j:10*j+10]
            for k in ('tokens','insert','delete','replace','errors'):
                assert sum(int(t[k]) for t in batch) == int(w[k])
            assert int(w['cumulative_errors']) == int(batch[-1]['cumulative_errors'])
            assert abs(100*int(w['errors'])/int(w['tokens'])-float(w['per'])) < 1e-8
        for j, e in enumerate(events[method]):
            assert e['after'] == 10*(j+1) and e['raw'] == events['A0'][j]['raw']
            if e['action']:
                assert e['status']=='updated' and e['steps']==report['steps']
                assert e['replay_indices']==events['A5'][j]['replay_indices']
                assert len(set(e['replay_indices'])) == (10 if j else 0)
                assert all(0 < k <= j*10 for k in e['replay_indices'])
            if j:
                assert e['hashes_before']==events[method][j-1]['hashes_after']
            assert {k for k,v in e['hashes_after'].items() if v!=e['hashes_before'][k]} == (
                {e['action']} if e['action'] else set())
        assert (errors,tokens) == tuple(report['methods'][method][k] for k in ('errors','tokens'))
    old = [r for r in read(offline) if r['batch']=='input_hidden_output' and r['method']=='A0'
           and all(r[k] == str(context[k]) for k in ('seed','scenario','day','subject'))]
    assert len(old)==3 and {r['split'] for r in old}=={'train','val','test'}
    comparisons = {}
    for r in old:
        subset = [t for t in trials['A0'] if t['partition']==r['split']]
        assert len(subset)==int(r['trials'])
        comparisons[r['split']] = dict(trials=len(subset))
        for a,b in [('insert','insertion'),('replace','substitution'),('delete','deletion'),('tokens','reference_tokens')]:
            v = sum(int(t[a]) for t in subset)
            assert v == int(r[b]), (r['split'], a, v, r[b])
            comparisons[r['split']][a] = v
    print('Verified historical A0, chronological replay, counts, schedule and module hashes', comparisons)
    (root/'audit.json').write_text(json.dumps(dict(matched_offline_A0=comparisons,
        trajectories=len(trials), trials_per_method=n, history_checks=report['checks']),indent=2))


if __name__ == '__main__':
    audit(Path(sys.argv[1]), next(Path(__file__).resolve().parents[1].glob('*/reproduced_by_seed.csv')))
