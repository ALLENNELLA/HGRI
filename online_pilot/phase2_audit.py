"""Independent recomputation of the complete phase 2 tables, without model dependencies."""
import os
import csv
import json
import math
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

from audit import read, audit

METHODS = ('A0', 'B2', 'A4', 'A5', 'S3', 'T2', 'cycle')
HIST = {'t12':21,'t15':42,'t17':7}
ROOT = Path(__file__).resolve().parents[1]
OFFLINE = Path(os.environ.get('HGRI_OFFLINE_TABLE', ROOT/'results'/'candidates'/'by_seed.csv'))
EXPECTED = {row['day']:row['scenario'] for row in read(OFFLINE)
            if row['scenario'] in ('t12_h21','t15_h42','t17_h7') and row['seed']=='42'
            and row['batch']=='input_hidden_output' and row['method']=='A0'}


def write(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def unpack(root):
    with tarfile.open(root/'tables.tgz') as tar:
        for item in tar:
            parts = item.name.split('/')
            assert len(parts)==2 and parts[0] in EXPECTED and item.isfile()
            assert parts[1] in ('events.json','summary.csv','windows.csv','trials.csv','report.json')
            folder = root/parts[0]
            folder.mkdir(exist_ok=True)
            dest = folder/parts[1]
            data = tar.extractfile(item).read()
            if dest.exists():
                assert data == dest.read_bytes(), dest
            else:
                dest.write_bytes(data)


def check_day(root, day):
    d = root/day
    audit(d, OFFLINE)
    report = json.loads((d/'report.json').read_text())
    ctx = report['context']
    assert ctx['day']==day and ctx['scenario']==EXPECTED[day] and ctx['seed']==42
    hist = report['reference']['history_dates']
    assert len(hist)==len(set(hist))==HIST[ctx['subject']] and max(hist)<day
    assert set(report['reference']['history_trials'])=={10}
    assert all(report['checks'][k] for k in ('matching_prefix','verified_versions','matched_replay','chronological'))
    assert report['steps']==3 and report['window']==10
    events = json.loads((d/'events.json').read_text())
    totals = {m['method']:m for m in read(d/'summary.csv')}
    assert tuple(totals)==METHODS and totals.keys()==events.keys()
    context = {k:ctx[k] for k in ('scenario','subject','day','seed','model','channels')}
    trialdata = read(d/'trials.csv')
    win = read(d/'windows.csv')
    output, shifts = [], []
    for method in METHODS:
        summary = totals[method]
        rows = [r for r in trialdata if r['method']==method]
        blocks = [r for r in win if r['method']==method]
        n = len(rows)
        assert n==int(summary['trials'])
        for k in ('tokens','insert','delete','replace','errors'):
            assert sum(int(t[k]) for t in rows)==int(summary[k])
        assert abs(float(summary['per'])-100*int(summary['errors'])/int(summary['tokens']))<1e-8
        assert int(summary['updates'])==(0 if method=='A0' else n//10)
        assert int(summary['steps'])==int(summary['updates'])*3
        assert float(summary['lr'])=={'A0':0,'B2':.0001}.get(method,.003)
        counts = dict.fromkeys(METHODS[1:-1],0)
        for i,e in enumerate(events[method]):
            expected = ('A5','S3','T2')[i%3] if method=='cycle' else None if method=='A0' else method
            assert e['action']==expected and e['after']==10*(i+1)
            assert e['recent_errors']==int(blocks[i]['errors']) and e['recent_tokens']==int(blocks[i]['tokens'])
            assert all(counts[k]==v for k,v in e['versions'].items())
            if expected:
                counts[expected]+=1
                assert len(e['losses'])==3 and all(math.isfinite(v) for v in e['losses'])
            assert all(counts[k]==v for k,v in e['versions_after'].items())
            if method in ('A0','B2'):
                assert e['raw']==e['residual']
            row = dict(**context,method=method,after=e['after'],action=expected or 'hold',
                       prior_errors=e['recent_errors'],prior_tokens=e['recent_tokens'],
                       steps=e['steps'],status=e['status'],training_s=e['training_s'],
                       detection_s=e['detection_s'],decision_s=e['decision_s'],
                       replay=' '.join(map(str,e['replay_indices'])),
                       ctc_infeasible=e.get('ctc_infeasible',''),
                       following_sentences=min(10,n-e['after']))
            for k in counts:
                row['prior_updates_'+k] = e['versions'].get(k,0)
            for source in ('raw','residual'):
                assert len(e[source])==4
                for name,metric in e[source].items():
                    for k,v in metric.items():
                        assert math.isfinite(v)
                        row[f'{source}_{name}_{k}'] = v
            shifts.append(row)
        assert all(counts[k]==int(summary[k]) for k in counts)
        extra = {}
        for control in ('A0','B2','A5'):
            extra['fewer_errors_vs_'+control] = int(totals[control]['errors'])-int(summary['errors'])
            extra['gain_pp_vs_'+control] = float(totals[control]['per'])-float(summary['per'])
        output.append(dict(**context,**summary,**extra,training_ms_per_round=1000*float(summary['training_s'])/(n//10),
                           infeasible_trial_appearances=sum(e.get('ctc_infeasible',0) for e in events[method])))
    return output,shifts,[dict(**context,**w) for w in win],[dict(**context,**t) for t in trialdata]


def collect(root):
    unpack(root)
    all_rows = [[],[],[],[]]
    for day in sorted(EXPECTED):
        for batch,records in zip(all_rows, check_day(root,day)):
            batch.extend(records)
    totals,events,windows,trials=all_rows
    assert [len(a) for a in all_rows]==[56,1799,1827,18144]
    assert sum(int(r['updates']) for r in totals)==1542 and sum(int(r['steps']) for r in totals)==4626
    pilot = read(Path(os.environ['HGRI_PILOT_TRIALS']))
    lookup={(t['method'],t['index']):t for t in trials if t['day']==os.environ.get('HGRI_AUDIT_DAY')}
    matched=sum(all(t[k]==lookup[t['method'],t['index']][k] for k in ('tokens','insert','delete','replace'))
                for t in pilot)
    print('Pilot matching trial scores',matched,len(pilot))
    for name,rows in zip(('summary','shifts','windows','trials'),all_rows):
        write(root/(name+'.csv'),rows)
    (root/'audit.json').write_text(json.dumps(dict(days=sorted(EXPECTED), trajectories=len(totals),
        decisions=len(events), windows=len(windows),trials=len(trials),updates=1542,steps=4626,
        matched_pilot_scores=matched, pilot_scores=len(pilot),matched_offline_partitions=24),indent=2))
    for day in sorted(EXPECTED):
        print(day,[(r['method'],int(r['errors']),round(float(r['per']),2)) for r in totals if r['day']==day])


if __name__=='__main__':
    collect(Path(sys.argv[1]))
