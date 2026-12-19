"""Offline checks and day-paired reports for joint_s42_01. No training."""
import csv,json,random,statistics
from pathlib import Path
from collections import defaultdict
from joint_rule import PRIMARY, SWITCH, matrix, propose, confirm, label
from factor_analysis import metrics
P=Path(__file__).resolve().parents[1]/'online_results'/'joint_s42_01'
R=P/'results'
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def obj(path):return json.loads(path.read_text(encoding='utf8'))
def write(name,rows):
    with (P/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def verify(meta,samples):
    z=metrics(samples)
    assert all(abs(float(meta[k])-v)<1e-8 for k,v in z.items())
    return z
assert obj(R/'pass.json')=={'rows':780,'days':39} and not obj(R/'status.json')['failed']
allrows=read(R/'daily.csv')
assert len(allrows)==780
design=matrix()
fixed=[m for m in design if m!='RULE']
three=[m for m in fixed if m!='B2x6']
windows=[];decisions=[];checks=[];daily=[];view=[];agg=[];switches=[];potential=[]
for sc,day in obj(R/'queue.json'):
    folder=R/sc/day
    rows=read(folder/'daily.csv')
    assert rows==[r for r in allrows if r['scenario']==sc and r['day']==day]
    assert len(rows)==20 and set(r['method'] for r in rows)==set(design)
    src=obj(folder/'source.json')
    ids=src['ids'];n=len(ids)
    assert len(set(ids))==n and max(src['history'])<day
    w=read(folder/'windows.csv'); d=read(folder/'decisions.csv')
    assert len(w)==20*((n+9)//10) and len(d)==(n-1)//10
    for r in d:
        t=int(r['after'])
        k=SWITCH[(t//10-1)%4]
        r['toggle']=('+' if k in r['trial'].split('+') else '-')+k
        r['fewer_vs_incumbent']=int(r['incumbent_errors'])-int(r['trial_errors'])
    decisions.extend(d)
    windows.extend(w)
    curves={};baseline=None
    key=dict(scenario=sc,day=day,seed=42)
    for row in rows:
        name=row['method']; doc=obj(folder/name/'done.json')
        tab=[r for r in w if r['method']==name]
        samples=doc['first'][:];verify(tab[0],samples)
        if baseline is not None:assert samples==baseline[:10]
        assert len(doc['events'])==len(d)
        prev=None; steps=0; excluded=0; elapsed=0.
        for j,e in enumerate(doc['events']):
            t=len(samples)
            assert t==e['after']==10*(j+1)
            assert e['train_ids']==list(range(t-9,t+1))+random.Random(f'42/{t}').sample(range(1,t-9),min(10,t-10))
            if prev:assert prev['after_hash']==e['before_hash'] and prev['action']==e['active_before']
            a=e['trial'];pred=a['predictions']
            verify(a,pred);verify(tab[j+1],pred)
            samples.extend(pred)
            assert len(samples)==e['end']==int(tab[j+1]['end'])
            assert e['cumulative_errors']==int(tab[j+1]['cumulative_errors'])
            for arm in (a,e.get('shadow')):
                if not arm:continue
                steps+=arm['steps'];elapsed+=arm['train_s'];excluded+=sum(arm['excluded'])
                assert arm['steps']==(0 if arm['action']=='A0' else design[name][1])
                assert set(arm['rates'])=={k for k,h in arm['after_hash'].items() if e['before_hash'][k]!=h}
            prev=a
            if name=='RULE':
                b=e['shadow'];rec=d[j]
                assert b['action']==rec['incumbent']==('B2' if j==0 else d[j-1]['next_action'])
                assert label(propose(b['action'].split('+'),t))==rec['trial']==a['action']
                assert [x['ref'] for x in pred]==[x['ref'] for x in b['predictions']]
                verify(b,b['predictions'])
                assert a['errors']==int(rec['trial_errors']) and b['errors']==int(rec['incumbent_errors'])
                assert confirm(a['errors'],b['errors'])==rec['decision']==e['decision']
                if e['decision']=='rollback':prev=b
                assert prev['action']==rec['next_action']
            else:assert a['action']==label(design[name][0])
        assert len(samples)==n and steps==int(row['steps']) and abs(elapsed-float(row['train_s']))<1e-6
        verify(row,samples)
        assert int(tab[-1]['cumulative_errors'])==int(row['errors'])
        if name=='B2':baseline=samples
        assert [x['ref'] for x in samples]==[x['ref'] for x in baseline]
        assert int(rows[0]['errors'])-int(row['errors'])==int(row['fewer_vs_B2'])
        assert len(read(folder/name/'shifts.csv'))==8*len(d)*(2 if name=='RULE' else 1)
        checks.append(dict(**key,method=name,trials=n,steps=steps,infeasible_presentations=excluded))
        curves[name]=[[int(x['end']),int(x['cumulative_errors']),round(float(x['cumulative_per']),4),int(x['errors'])] for x in tab]
    er={r['method']:int(r['errors']) for r in rows}
    daily.append(dict(**key,trials=n,tokens=int(rows[0]['tokens']),**er,
                      best3=min(three,key=er.get),best_fixed=min(fixed,key=er.get),
                      A5_added_to_S3_B2=er['S3+B2']-er['A5+S3+B2'],
                      T2_added_to_A5_S3_B2=er['A5+S3+B2']-er['T2+A5+S3+B2'],
                      interaction=er['A5+B2']+er['S3+B2']-er['B2']-er['A5+S3+B2']))
    view.append([sc,day,curves,[[r[k] for k in ('after','end','trial','incumbent','trial_errors','incumbent_errors','decision')] for r in d]])
for sc in PRIMARY:
    days=[x for x in daily if x['scenario']==sc]
    total=lambda m:sum(x[m] for x in days)
    for m in design:
        subset=[x for x in allrows if x['method']==m and x['scenario']==sc]
        e=total(m);t=total('tokens')
        rec=dict(scenario=sc,method=m,days=len(days),tokens=t,errors=e,PER=100*e/t,
                 mean_day_PER=statistics.mean(float(r['per']) for r in subset),
                 mean_day_gain_pp=statistics.mean(float(r['gain_pp']) for r in subset),
                 train_seconds=sum(float(r['train_s']) for r in subset),steps=sum(int(r['steps']) for r in subset))
        for base in ['B2','B2x6','S3+B2','A5+S3+B2']:
            diffs=[x[base]-x[m] for x in days]
            for k,v in [('fewer',sum(diffs)),('gain_pp',100*sum(diffs)/t),('wins',sum(y>0 for y in diffs)),('ties',diffs.count(0)),('losses',sum(y<0 for y in diffs))]:rec[k+'_vs_'+base]=v
        agg.append(rec)
    for pool,ls in [('three_or_hold',three),('include_six',fixed)]:
        best=min(ls,key=total);opt=sum(min(x[m] for m in ls) for x in days)
        potential.append(dict(scenario=sc,pool=pool,best_fixed=best,fixed_errors=total(best),oracle_errors=opt,extra=total(best)-opt,extra_pp=100*(total(best)-opt)/total('tokens')))
    for op in ['all']+[s+k for k in SWITCH for s in '+-']:
        dif=[r['fewer_vs_incumbent'] for r in decisions if r['scenario']==sc and (op=='all' or r['toggle']==op)]
        switches.append(dict(scenario=sc,toggle=op,trials=len(dif),keeps=sum(x>0 for x in dif),ties=dif.count(0),
                          worse=sum(x<0 for x in dif),saved=sum(max(0,x) for x in dif),cost=sum(max(0,-x) for x in dif),net=sum(dif)))
for name,items in [('verified',checks),('summary',agg),('days',daily),('switches',switches),('decisions',decisions),('windows',windows),('oracle',potential)]:write(name,items)
print(len(checks),sum(r['trials'] for r in checks),len(windows),len(decisions),sum(x['infeasible_presentations'] for x in checks))
print(potential)
template=Path(__file__).with_name('joint_plot.html')
if template.exists():
    (P/'index.html').write_text(template.read_text(encoding='utf8').replace('__DATA__',json.dumps(view,separators=(',',':'))),encoding='utf8')
