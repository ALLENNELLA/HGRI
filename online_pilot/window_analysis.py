"""3.3b. Predict the next disjoint ten-trial shift, with no updating or lookahead."""
import json
import csv
from collections import Counter,defaultdict
from statistics import median
from math import comb
import numpy as np
from stability_analysis import ROOT, read, KEYS, gram

OUT=ROOT.parent/'window_s42'
POLICIES=('first10','cumulative','last10','last20','last40','last80','exp20')
METRICS=('rel_error','cosine','magnitude_error','distance')
DIFF=('gain_cumulative','gain_last10','cos_gain_cumulative','mag_gain_cumulative')
GROUP=['scenario','subject','model','seed','history']
DAY=GROUP+['day','trials']
SPLITS=('all','same','boundary','mixed')


def save(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def groups(rows,columns):
    bags=defaultdict(list)
    for r in rows:
        bags[tuple(r[c] for c in columns)].append(r)
    for k,b in bags.items():
        yield dict(zip(columns,k)),b


def policies(b):
    p={'first10':(0,1,0),'cumulative':(0,b,0)}
    for q in (1,2,4,8):
        if b>=q:
            p['last'+str(10*q)]=(b-q,b,0)
    p['exp20']=(0,b,int(b>1))
    return p


def calc(r,results,checks,counts):
    tag={k:r[k] for k in DAY}
    sc,subject,day=r['scenario'],r['subject'],r['day']
    gname=sc+'__'+subject
    base=ROOT/'vectors'/gname
    folder=base/day
    doc=json.loads((folder/'done.json').read_text())
    n=int(r['groups'])
    blocks=[m['block'] for m in doc['metadata']]
    assert len(blocks)==int(r['trials'])
    with np.load(OUT/'pooled'/gname/(day+'.npz')) as z:
        inputs={k:v.astype(float) for k,v in z.items() if k!='windows'}
        windows=[tuple(map(int,w)) for w in z['windows']]
    index={k:i for i,k in enumerate(windows)}
    assert len(index)==len(windows)
    targets=[index[(i,i+1,0)] for i in range(n)]
    with np.load(folder/'vectors.npz') as z, np.load(base/'history.npz') as h:
        for f,key in KEYS.items():
            old=z[key].astype(float)
            hist=h[key].astype(float)
            if key in inputs:
                arr=inputs[key]
            else:
                vec=[]
                for a,b,d in windows:
                    assert 0<=a<b<=n
                    w=np.exp2(-np.arange(b-a-1,-1,-1)/2) if d else None
                    vec.append(np.average(old[a:b],axis=0,weights=w))
                arr=np.stack(vec)
            # Independent verification against every overlapping old prefix and window.
            refs=[(i,index[(a//10,b//10,0)]) for i,(kind,a,b) in enumerate(doc['windows'])
                  if kind in ('prefix','window') and (a//10,b//10,0) in index]
            i,j=map(list,zip(*refs))
            if f=='D04':
                # Orthonormal basis orientation is arbitrary. Check subspace residual.
                diff=old[i]-arr[j]@(arr[j].transpose(0,2,1)@old[i])
            else:
                diff=old[i]-arr[j]
            err=float(np.max(abs(diff)/(1+abs(old[i]))))
            assert err<1e-4,(r['day'],f,err)
            checks.append(dict(**tag,feature=f,records=len(i),max_scaled_delta=err))
            g=gram(np.concatenate([hist,arr]),f,len(hist))
            norm=np.sqrt(g.diagonal())
            assert np.isfinite(g).all() and norm.min()>0
            for b in range(1,n):
                t=b*10
                event=('boundary' if blocks[t-1]!=blocks[t] else
                       'mixed' if blocks[t-10]!=blocks[t+9] else 'same')
                if f=='D01':
                    counts[sc,day,b>=8,event]+=1
                row=dict(**tag,feature=f,after=t,test_start=t+1,test_end=t+10,
                         block_last=blocks[t-1],block_next=blocks[t],block_end=blocks[t+9],
                         event=event,matched=int(b>=8))
                y=targets[b]
                bundle={}
                for p,w in policies(b).items():
                    assert w[1]<=b and w[0]<w[1]
                    x=index[w]
                    dist=float(np.sqrt(max(0,g[x,x]+g[y,y]-2*g[x,y])))
                    bundle[p]=dict(**row,policy=p,obs_start=10*w[0]+1,obs_end=10*w[1],
                       obs_blocks=len(set(blocks[10*w[0]:10*w[1]])),pred_norm=norm[x],
                       actual_norm=norm[y],distance=dist,rel_error=dist/norm[y],
                       cosine=float(np.clip(g[x,y]/(norm[x]*norm[y]),-1,1)),
                       magnitude_error=abs(norm[x]/norm[y]-1))
                for p,v in bundle.items():
                    ref=bundle['cumulative']
                    v.update(gain_cumulative=ref['rel_error']-v['rel_error'],
                             gain_last10=bundle['last10']['rel_error']-v['rel_error'],
                             cos_gain_cumulative=v['cosine']-ref['cosine'],
                             mag_gain_cumulative=ref['magnitude_error']-v['magnitude_error'])
                    results.append(v)


def daily_table(results):
    daily=[]
    for scope in ('matched','available'):
        keep=[r for r in results if scope=='available' or r['matched']]
        for event in SPLITS:
            rows=keep if event=='all' else (r for r in keep if r['event']==event)
            for key,items in groups(rows,DAY+['feature','policy']):
                nums={c:float(np.mean([r[c] for r in items])) for c in METRICS+DIFF}
                daily.append(dict(**key,scope=scope,event=event,events=len(items),**nums,
                    median_error=median(r['rel_error'] for r in items),
                    wins_cum=sum(r['gain_cumulative']>1e-9 for r in items),
                    losses_cum=sum(r['gain_cumulative']< -1e-9 for r in items)))
    return daily


def summarize(daily):
    summary=[]
    for key,items in groups(daily,GROUP+['scope','event','feature','policy']):
        values={c:median([r[c] for r in items]) for c in METRICS+DIFF}
        summary.append(dict(**key,days=len(items),events=sum(r['events'] for r in items),**values,
                    wins_cum=sum(r['gain_cumulative']>1e-9 for r in items),
                    losses_cum=sum(r['gain_cumulative']< -1e-9 for r in items),
                    wins_last10=sum(r['gain_last10']>1e-9 for r in items)))
    return summary


def sign_tests(summary):
    # Exploratory date-level comparison, never count overlapping windows as replicates.
    tests=[]
    for r in summary:
        if (r['scope'],r['event'],r['policy'])!=('matched','all','exp20'):
            continue
        w,l=r['wins_cum'],r['losses_cum']
        n=w+l
        p=min(1.,2*sum(comb(n,j) for j in range(min(w,l)+1))/2**n)
        tests.append(dict(**r,p=p))
    assert len(tests)==88
    adjusted=0
    for j,r in enumerate(sorted(tests,key=lambda v:v['p'])):
        adjusted=max(adjusted,min(1.,r['p']*(len(tests)-j)))
        r['holm_p']=adjusted
    return tests


def main():
    results=[];checks=[];counts=Counter()
    coverage=read(ROOT/'coverage.csv')
    for row in coverage:
        calc(row,results,checks,counts)
        for s in SPLITS[1:]:
            row['matched_'+s]=counts[row['scenario'],row['day'],True,s]
        row['full_events']=int(row['groups'])-8
        row['all_events']=int(row['groups'])-1
    assert len(checks)==544
    assert sum(c['matched'] for c in results)==1381*7*8
    assert len(results)==sum(8*len(policies(b)) for r in coverage for b in range(1,int(r['groups'])))
    # Verify all one-step forecasts against independently calculated 3.3 lag pairs.
    old={(r['scenario'],r['day'],r['feature'],int(r['other_start'])):r
          for r in read(ROOT/'lag_pairs.csv') if r['lag']=='10'}
    errors=[]
    for r in results:
        if r['policy']=='last10':
            a=old.pop((r['scenario'],r['day'],r['feature'],r['test_start']))
            errors.append(abs(float(a['cosine'])-r['cosine']))
            errors.append(abs(float(a['distance'])-r['distance'])/(1+r['distance']))
    assert not old and max(errors)<1e-4,max(errors)
    print('checks',len(errors)//2,'max error',max(errors),'records',len(results))
    daily=daily_table(results)
    save('coverage',coverage)
    save('checks',checks)
    save('events',results)
    save('daily',daily)
    summary=summarize(daily)
    save('summary',summary)
    save('paired_exp20',sign_tests(summary))


if __name__=='__main__':
    main()
