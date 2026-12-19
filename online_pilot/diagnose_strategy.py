"""Retrospective and forward-only readout of the archived M0 vectors. No model updates."""
from pathlib import Path
from datetime import date
from collections import Counter,defaultdict
import csv,json,itertools
import numpy as np
from stability_analysis import ROOT,KEYS,load,gram,read
from joint_rule import PRIMARY,matrix,label
BASE=ROOT.parent
J=BASE/'joint_s42_01'
A=BASE/'day_random_s42'
OUT=BASE/'diagnose_strategy_s42'
OUT.mkdir(exist_ok=True)
def put(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def obj(f):return json.loads(f.read_text(encoding='utf8'))
def gap(a,b):return (date.fromisoformat(a[4:].replace('.','-'))-date.fromisoformat(b[4:].replace('.','-'))).days
def cos(g):
    n=g.diagonal()**.5
    return np.clip(g/np.outer(n,n),-1,1)
def grade(q05,old,sim,limit=.3,cut=.8):
    if q05<limit:return 'I'
    if old is None or old<limit:return 'U'
    return 'III' if sim>=cut else 'II'
def ratio(c,w,t):
    return c/max(.0001,w*t)**.5
def alert(k,score,stable,threshold=.75):
    return any(stable[q] and score[q]>=threshold for q in mapping[k])
def recommend(score,stable,threshold=.75):
    return label(['B2']+[k for k in ['A5','S3','T2'] if alert(k,score,stable,threshold)])
mapping={'A5':['D01','D02'],'S3':['D04'],'T2':['D06']}
module=['A5','S3','T2','B2']
full='T2+A5+S3+B2'
pools={'fixed3':[m for m in matrix() if m not in ('B2x6','RULE')]}
pools['budget']=pools['fixed3']+['B2x6']
def remove(m,k):return label(set(m.split('+'))-{k})
def ridge(ks,train,i,y):
    avg=y[train].mean(0)
    m=np.zeros((i+1,i+1))
    for x in ks:
        if isinstance(x,tuple):
            g=x[0][:i+1,:i+1]
            m+=g-g[train].mean(0)-g[:,train].mean(1)[:,None]+g[np.ix_(train,train)].mean()
        else:
            z=np.array(x)[:i+1];mu=z[train].mean(0);sd=z[train].std(0)
            z=np.clip((z-mu)/np.where(sd<1e-7,1,sd),-4,4)
            m+=z@z.T/z.shape[1]
    return avg+m[i,train]@np.linalg.solve(m[np.ix_(train,train)]+np.eye(i)*3,y[train]-avg)
def main():
    daily=read(J/'days.csv')
    window=defaultdict(list)
    for r in read(J/'windows.csv'):window[r['scenario'],r['day'],r['method']].append(r)
    rand={(r['scenario'],r['day'],r['feature']):r for r in read(A/'daily.csv') if r['sentences']=='10'}
    pair={(r['scenario'],r['day'],r['other_day'],r['feature']):float(r['cosine']) for r in read(A/'date_pairs.csv') if r['sentences']=='10'}
    norms=defaultdict(list)
    for r in read(A/'pairs.csv'):
        if r['sentences']=='10':norms[r['scenario'],r['day'],r['feature']].extend([float(r['norm_A']),float(r['norm_B'])])
    diag=[];match=[];proposals=[];pred=[];scores=[];summary=[];signals=[];sensitivity=[];tiers=[];checks=[]
    for sc in PRIMARY:
        path=ROOT/'vectors'/(sc+'__'+sc[:3])
        meta=obj(path/'group.json');daylist=meta['targets'];hist=load(path/'history.npz')
        rows=sorted([r for r in daily if r['scenario']==sc],key=lambda r:r['day'])
        assert [r['day'] for r in rows]==sorted(daylist) and max(meta['history'])<daylist[0]
        n=len(rows);xs=[];anchor=[];info=[];m0=[]
        for i,row in enumerate(rows):
            day=row['day']
            src=obj(J/'results'/sc/day/'source.json')
            st=obj(path/day/'done.json')
            assert src['context']['history_sha256']==meta['history_sha256'] and src['metadata']==st['metadata']
            assert st['windows'][:4]==[['window',j,j+10] for j in range(0,40,10)]
            xs.append(load(path/day/'vectors.npz'))
            h=meta['history'][-1];prev=daylist[i-1] if i else None
            info.append(dict(scenario=sc,day=day,seed=42,previous=prev or '',gap=gap(day,prev) if prev else '',history_gap=gap(day,h)))
            w=window[sc,day,'A0']
            assert all(window[sc,day,m][0]['errors']==w[0]['errors'] for m in pools['budget'])
            anchor.append([np.log1p(gap(day,h)),np.log1p(gap(day,prev or h))])
            m0.append([float(w[0]['per']),float(w[3]['cumulative_per'])])
        stats=defaultdict(dict); similarity={}
        for k in KEYS:
            h=hist[k];nh=len(h)
            x=np.concatenate([h]+[a[k][:4] for a in xs])
            g=gram(np.concatenate([h,x]),k,nh)
            rad=np.maximum(0,g.diagonal())**.5
            ref=rad[:nh]*nh/(nh-1)
            z=rad[nh:].reshape(n,4)
            c=cos(g[nh:,nh:])
            similarity[k]=c[::4,::4]
            for i,day in enumerate(daylist):
                rr=rand[sc,day,k]
                w=float(rr['within_cos']);q=float(rr['cos_p05'])
                prior=stats[i-1][k] if i else None
                between=pair[sc,daylist[i-1],day,k] if i else None
                cc=ratio(between,w,prior['within']) if i else None
                wc=c[4*i:4*i+4,4*i:4*i+4][np.triu_indices(4,1)]
                w40=wc.mean();q40=np.quantile(wc,.05)
                c40=ratio(c[4*i:4*i+4,4*i-4:4*i].mean(),w40,prior['within40']) if i else None
                prevq=prior['q05'] if i else None
                v=grade(q,prevq,cc);v40=grade(q40,prior['q40'] if i else None,c40)
                nn=norms[sc,day,k]
                assert len(nn)==100
                pct=lambda a:float(np.mean(ref<=a))
                rec=dict(**info[i],feature=k,within=w,q05=q,prev_within=prior['within'] if i else None,
                   prev_q05=prevq,between=between,cross_ratio=cc,tier=v,median_norm=np.median(nn),
                   ref_p75=np.quantile(ref,.75),pct=pct(np.median(nn)),strong=q>=.3 and pct(np.median(nn))>=.75,
                   norm10=z[i,0],pct10=pct(z[i,0]),cos10_prev=c[i*4,(i-1)*4] if i else None,
                   within40=w40,q40=q40,cross_ratio40=c40,tier40=v40,pct40=pct(np.median(z[i])))
                diag.append(rec);stats[i][k]=rec
        for k in KEYS:
            for a,b in [(.3,.8),(.2,.8),(.4,.8),(.3,.7),(.3,.9)]:
                cnt=Counter(grade(t['q05'],t['prev_q05'],t['cross_ratio'],a,b) for t in [stats[i][k] for i in range(n)])
                tiers.append(dict(scenario=sc,feature=k,within_threshold=a,cross_threshold=b,**{l:cnt[l] for l in ['I','II','III','U']}))
        for i,row in enumerate(rows):
            e={m:int(row[m]) for m in pools['budget']}
            winner=min(pools['fixed3'],key=e.get)
            assert e[winner]==int(row[row['best3']])
            d=stats[i];z={k:v['pct'] for k,v in d.items()};ok={k:v['tier']!='I' for k,v in d.items()}
            sel=recommend(z,ok)
            early=recommend({k:v['pct10'] for k,v in d.items()},dict.fromkeys(KEYS,True))
            for th in [.5,.75,.9]:
                for q in [.2,.3,.4]:
                    s=recommend(z,{k:v['q05']>=q for k,v in d.items()},th)
                    sensitivity.append(dict(**info[i],strength=th,stability=q,pick=s,errors=e[s],regret=e[s]-e[winner],hit=e[s]==e[winner]))
            cases=dict(**info[i],tokens=row['tokens'],best3=winner,best_errors=e[winner],B2=e['B2'],full=e[full],
                       early_pick=early,early_errors=e[early],daily_pick=sel,daily_errors=e[sel],daily_regret=e[sel]-e[winner])
            reachable=[k for k in pools['fixed3'] if 'B2' in k and 'A4' not in k]
            cases.update(best_all=' / '.join(m for m in pools['fixed3'] if e[m]==e[winner]),rank8=1+sum(e[k]<e[sel] for k in reachable),
                  rank18=1+sum(e[k]<e[sel] for k in pools['fixed3']),regret8=e[sel]-min(e[k] for k in reachable))
            for k in KEYS:
                cases[k]=d[k]['tier'];cases[k+'_rank']=d[k]['pct']
            for m in module:
                other=remove(full,m)
                cases['drop_'+m]=e[other]-e[full]
                for base in pools['fixed3']:
                    if 'A4' in base or m not in base.split('+'):continue
                    lo=remove(base,m)
                    match.append(dict(**info[i],module=m,with_method=base,without_method=lo,with_errors=e[base],
                                without_errors=e[lo],gain=e[lo]-e[base],gain_pp=100*(e[lo]-e[base])/int(row['tokens']),
                                winner=e[base]==e[winner],full=base==full))
                if m=='B2':continue
                flag=alert(m,z,ok)
                cases['flag_'+m]=int(flag)
                signals.append(dict(**info[i],module=m,flag=flag,best_has=m in winner.split('+'),
                  single_gain=e['B2']-e[label([m,'B2'])],full_gain=e[other]-e[full],rank=max(z[k] for k in mapping[m])))
            proposals.append(cases)
        # Only strictly earlier target dates from the same history are eligible.
        for obs in [10,40]:
            prefix=lambda row,m:window[sc,row['day'],m][obs//10-1]
            counts=np.array([int(row['tokens'])-sum(int(w['tokens']) for w in window[sc,row['day'],'A0'][:obs//10]) for row in rows])
            base=[v+[m0[i][int(obs==40)]] for i,v in enumerate(anchor)]
            mag=[[np.log(t['norm10']) if obs==10 else t['pct40'] for t in stats[i].values()] for i in range(n)]
            rel=[[float(t['tier40']==l) for t in stats[i].values() for l in ('I','II','III','U')] for i in range(n)]
            sim=(sum(similarity.values())/len(KEYS),)
            variants={'meta':[base],'strength':[base,mag]}
            if obs==10:variants['direction']=[base,mag,sim]
            else:variants['tiers']=[base,mag,rel]
            for pool,actions in pools.items():
                err=np.array([[int(row[m])-int(prefix(row,m)['cumulative_errors']) for m in actions] for row in rows])
                y=100*(err[:,actions.index('B2'),None]-err)/counts[:,None]
                for i in range(3,n):
                    train=np.arange(i)
                    assert all(daylist[j]<daylist[i] for j in train)
                    model={'past_mean':y[:i].mean(0)}
                    model.update({nm:ridge(features,train,i,y) for nm,features in variants.items()})
                    rule=proposals[-n+i]['early_pick'] if obs==10 else recommend({k:v['pct40'] for k,v in stats[i].items()},{k:v['tier40']!='I' for k,v in stats[i].items()})
                    pick={'B2':'B2','rule':rule,**{nm:actions[int(vals.argmax())] for nm,vals in model.items()}}
                    for m in actions:pick['fixed_'+m]=m
                    pick['oracle']=actions[int(np.argmin(err[i]))]
                    for j,m in enumerate(actions):
                        scores.append(dict(**info[i],observed=obs,pool=pool,method=m,errors=err[i,j],tokens=counts[i],
                                   **{nm+'_gain_pp':v[j] for nm,v in model.items()}))
                    for nm,m in pick.items():
                        j=actions.index(m);e=int(err[i,j]);v=err[i]
                        pred.append(dict(**info[i],observed=obs,pool=pool,train_days=i,selector=nm,pick=m,
                            score_start=obs+1,errors=e,tokens=counts[i],per=100*e/counts[i],rank=1+int(sum(v<e)),
                            regret=e-v.min(),best=pick['oracle'],fewer_vs_meta=v[actions.index(pick['meta'])]-e,
                            fewer_vs_past=v[actions.index(pick['past_mean'])]-e))
    groups=defaultdict(list)
    for r in pred:groups[r['scenario'],r['observed'],r['pool'],r['selector']].append(r)
    for (sc,o,pool,sel),g in groups.items():
        total=lambda k:sum(r[k] for r in g)
        summary.append(dict(scenario=sc,observed=o,pool=pool,selector=sel,days=len(g),errors=total('errors'),tokens=total('tokens'),
          per=100*total('errors')/total('tokens'),daily_per=np.mean([r['per'] for r in g]),hits=sum(r['rank']==1 for r in g),
          top3=sum(r['rank']<=3 for r in g),regret=total('regret'),vs_meta=total('fewer_vs_meta'),vs_past=total('fewer_vs_past')))
    assert len(diag)==312 and len(match)==1248
    for sc in PRIMARY:
        a=[x for x in proposals if x['scenario']==sc]
        for k,m in [('D01','A5'),('D02','A5'),('D04','S3'),('D06','T2'),('late','B2')]:
            for l in ('I','II','III','U'):
                group=[x for x in a if x[k]==l]
                gains=[x['drop_'+m] for x in group]
                checks.append(dict(scenario=sc,feature=k,module=m,tier=l,days=len(group),
                    wins=sum(x>0 for x in gains),ties=gains.count(0),losses=sum(x<0 for x in gains),
                    fewer=sum(gains),gain_pp=100*sum(gains)/sum(int(x['tokens']) for x in group) if group else ''))
    put('tier_gains',checks)
    page=Path(__file__).with_name('diagnose_strategy.html')
    if page.exists():
        data=dict(cases=proposals,diag=diag,days=daily,picks=[x for x in pred if x['pool']=='fixed3' and not x['selector'].startswith('fixed_')])
        (OUT/'index.html').write_text(page.read_text(encoding='utf8').replace('__DATA__',json.dumps(data,allow_nan=False,default=lambda x:x.item())),encoding='utf8')
    for nm,lst in [('diagnostics',diag),('tier_counts',tiers),('cases',proposals),('ablation',match),('signal',signals),
        ('sensitivity',sensitivity),('forward',pred),('scores',scores),('summary',summary)]:put(nm,lst)
if __name__=='__main__':main()
