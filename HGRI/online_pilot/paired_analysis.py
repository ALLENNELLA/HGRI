"""Audit all rollout steps. This code never trains the decoder."""
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

from audit import read
from phase2_audit import write

P=Path(__file__).resolve().parents[1]/'online_results'
OLD=P/'phase2_s42'
ROOT=P/'paired_s42'
A=('hold','B2','A4','A5','S3','T2')
FIELDS=('tokens','insert','delete','replace','output','frames','blank','length_ratio','output_per_frame','errors','per')
SHIFTS=('baseline_shift','amplitude_shift','subspace_shift','temporal_shift')


def count(rows):
    for n,i,d,r,h,f,b in rows:
        assert h==n+i-d and min(n,i,d,r,h,f,b)>=0 and b<=f+1e-5
    n,i,d,r,h,f,b=map(sum,zip(*rows))
    return dict(tokens=n,insert=i,delete=d,replace=r,output=h,frames=f,blank=b/max(f,1),
                length_ratio=h/n,output_per_frame=h/max(f,1),errors=i+d+r,per=100*(i+d+r)/n)


def phase3():
    rows=read(OLD/'shifts.csv')
    alltrials=read(OLD/'windows.csv')
    lookup={(w['day'],w['method'],int(w['end'])):w for w in alltrials}
    totals=read(OLD/'summary.csv')
    audit=[]
    for s in totals:
        day,m=s['day'],s['method']
        events=[x for x in rows if x['day']==day and x['method']==m]
        assert len(events)==int(s['trials'])//10
        row=dict(day=day,scenario=s['scenario'],seed=s['seed'],method=m,windows=len(events))
        for name in SHIFTS:
            for source in ('raw','residual'):
                k=f'{source}_{name}'
                v=[float(x[k+'_value']) for x in events]
                assert all(math.isfinite(y) for y in v)
                imax=max(range(1,len(v)),key=lambda j:abs(v[j]-v[j-1]))
                row.update({k+'_min':min(v),k+'_max':max(v),k+'_jump_end':events[imax]['after'],
                            k+'_signed_jump':v[imax]-v[imax-1]})
        for r in events:
            w=lookup[day,m,int(r['after'])]
            assert r['prior_errors']==w['errors']
            r['D07_output_ratio']=(int(w['tokens'])+int(w['insert'])-int(w['delete']))/int(w['tokens'])
            r['delete_fraction']=int(w['delete'])/int(w['tokens'])
            r['insert_fraction']=int(w['insert'])/int(w['tokens'])
            r['per']=w['per']
        audit.append(row)
    assert len(rows)==1799 and len({(r['day'],r['after']) for r in rows})==257
    write(ROOT/'shift_summary.csv',audit)
    write(ROOT/'shift_windows.csv',rows)
    probe=[]
    for file in sorted(ROOT.glob('probe_*.json')):
        day=file.stem[6:]
        data=json.loads(file.read_text())
        base=[t for t in read(OLD/day/'trials.csv') if t['method']=='A0']
        for j,r in enumerate(data):
            assert r['masked']==([] if not j or data[j-1]['largest_abs_mean']<=10 else [data[j-1]['largest_idx']])
            assert len(r['masked'])==len(r['placebo'])
            for i,trial in enumerate(r['raw']):
                assert trial[:4]==[int(base[j*10+i][k]) for k in ('tokens','insert','delete','replace')]
        for arm in ['raw','suppress','control']:
            for r in data:
                probe.append(dict(day=day,arm=arm,start=r['start'],end=r['end'],
                                  mask=r['masked'] if arm=='suppress' else r['placebo'] if arm=='control' else [],
                                  **count(r[arm])))
            print(day,arm,count([t for r in data for t in r[arm]])['errors'])
    write(ROOT/'probe.csv',probe)


def daily(day):
    d=ROOT/day
    done=json.loads((d/'done.json').read_text())
    ctx=done['context']
    assert day==ctx['day'] and ctx['seed']==42
    base=[t for t in read(OLD/day/'trials.csv') if t['method']=='B2']
    n=len(base)
    context=dict(day=day,scenario=ctx['scenario'],subject=ctx['subject'],seed=42)
    total=dict(**context,trials=n,old_B2=sum(int(t['errors']) for t in base))
    matrix,detail,curves=[],[],[]
    for mode in ['anchor','greedy']:
        records=list(map(json.loads,(d/(mode+'.jsonl')).read_text().splitlines()))
        assert [r['after'] for r in records]==list(range(10,n,10))
        stream=records[0]['first'].copy()
        assert all(t[:4]==[int(b[k]) for k in ('tokens','insert','delete','replace')] for t,b in zip(stream,base))
        versions=dict.fromkeys(A[1:],0)
        lag=None
        for row in records:
            j=row['after']
            assert versions==row['versions'] and len(stream)==j
            assert row['replay']==[v+1 for v in random.Random(f'42/{j}').sample(range(j-10),min(10,j-10))]
            prior=count(stream[-10:])
            assert all(prior[k]==row['prior'][k] for k in prior)
            assert tuple(row['results'])==A
            results=row['results']
            m={a:count(results[a]) for a in A}
            assert row['metrics']==m
            winners=[a for a in A if m[a]['errors']==min(z['errors'] for z in m.values())]
            choice='B2' if mode=='anchor' else winners[0]
            assert row['action']==choice and row['winners']==winners
            if choice!='hold':
                versions[choice]+=1
            gains={a:m['hold']['errors']-m[a]['errors'] for a in A}
            key=dict(**context,path=mode,after=j,end=min(n,j+10))
            for a in A:
                assert [t[0] for t in results[a]]==[int(t['tokens']) for t in base[j:j+10]]
                train=row['training'][a]
                if a!='hold':
                    assert train['status']=='updated' and train['steps']==3 and all(math.isfinite(x) for x in train['losses'])
                detail.append(dict(**key,action=a,chosen=a==choice,**m[a],gain_vs_hold=gains[a],
                                   gain_vs_B2=gains[a]-gains['B2'],steps=3 if train else 0,
                                   replay=' '.join(map(str,row['replay'])) if train else ''))
            matrix.append(dict(**key,**{'current_'+k:v for k,v in row['prior'].items()},
                               **{'updates_'+a:v for a,v in row['versions'].items()},
                               D10_last_excess_errors=lag,**{'gain_'+a:g for a,g in gains.items()},
                               following_tokens=m['hold']['tokens'],best_actions=' '.join(winners),chosen=choice,
                               best_gain_vs_B2=max(gains.values())-gains['B2']))
            lag=-gains[choice]
            stream.extend(results[choice])
        assert len(stream)==n
        final=count(stream)
        assert all(done[mode][k]==v for k,v in final.items())
        if mode=='anchor':
            anchor=stream
            total.update(tokens=final['tokens'],matched_trials=done[mode]['matched_B2'],
                         local_potential=sum(t['best_gain_vs_B2'] for t in matrix))
        total.update({mode+'_'+k:v for k,v in final.items() if k in ('errors','per','insert','delete','replace')})
    gain=total['anchor_errors']-total['greedy_errors']
    total.update(fewer_vs_B2=gain,gain_pp=gain*100/total['tokens'],fewer_vs_old=total['old_B2']-total['greedy_errors'])
    for j in range(0,n,10):
        end=min(j+10,n)
        a,b=count(anchor[:end]),count(stream[:end])
        curves.append(dict(**context,end=end,B2=a['errors'],greedy=b['errors'],B2_per=a['per'],greedy_per=b['per'],
                           fewer=a['errors']-b['errors'],tokens=b['tokens']))
    print(day,n,total['old_B2'],total['anchor_errors'],total['greedy_errors'],gain,total['local_potential'])
    return [total],matrix,detail,curves


def main():
    phase3()
    data=[[],[],[],[]]
    for day in sorted(set(t['day'] for t in read(OLD/'summary.csv'))):
        if (ROOT/day/'done.json').exists():
            for group,items in zip(data,daily(day)):
                group.extend(items)
    if not data[0]:
        return
    for name,group in zip(('daily','matrix','branches','curves'),data):
        write(ROOT/(name+'.csv'),group)
    print('rows',list(map(len,data)))
    if len(data[0])==8:
        assert list(map(len,data))==[8,506,3036,261]
        print({k:sum(x[k] for x in data[0]) for k in ['tokens','anchor_errors','greedy_errors','fewer_vs_B2','local_potential']})
        print(Counter(r['chosen'] for r in data[1] if r['path']=='greedy'))


if __name__=='__main__':
    main()
