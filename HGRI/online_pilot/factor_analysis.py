"""Audit the fixed parent experiment, reconstruct signed shifts and compute paired contrasts."""
import csv, json, sys, random
from datetime import date
from collections import defaultdict,Counter
from functools import lru_cache
from statistics import median,mean
import numpy as np
from stability_analysis import ROOT as STABLE,KEYS,gram,load,read

OUT=STABLE.parent/'factor_s42'
OLD=OUT.parent/'paired_s42'
GROUP=('scenario','subject','seed','after')
BASE=('scenario','subject','seed','day','after')
LEGACY=['P_B2','P_hold','P_A4','P_A5','P_S3','P_T2']
CORE=['P_hold','P_new','P_all','Z_hold','Z_new','Z_all']
REPEAT=['P_B2_B2','P_S3_S3','P_T2_T2']
MIX=['P_S3_T2','P_T2_S3']
EXT=LEGACY+['P_new','P_all','Z_new','Z_all','Z_hold','R_B2','R_hold','F_new','F_all']
POOLS=dict(legacy=LEGACY,core=CORE,extended3=EXT,repeat6=REPEAT,plus_mix6=REPEAT+MIX,expanded=EXT+REPEAT+MIX+['Z_new6','Z_all6','P_new6','P_all6','Z_dup','P_dup'])
CONTRASTS={'start_new':('P_new','Z_new'),'start_all':('P_all','Z_all'),
    'start_hold':('P_hold','Z_hold'),'reset_mom_new':('P_new','F_new'),'reset_mom_all':('P_all','F_all'),
    'weights_new':('F_new','Z_new'),'weights_all':('F_all','Z_all'),
    'undo_last':('P_B2','R_B2'),'undo_hold':('P_hold','R_hold'),'undo_all':('P_B2','Z_hold'),
    'replay_to_all':('P_B2','P_all'),'replay_to_new':('P_B2','P_new'),
    'order':('P_S3_T2','P_T2_S3')}
for s in ('P','Z'):
    CONTRASTS[s+'_data']=(s+'_new',s+'_all')
    CONTRASTS[s+'_matched_data']=(s+'_dup',s+'_all')
    for k in ('new','all'):
        CONTRASTS[s+'_steps_'+k]=(s+'_'+k,s+'_'+k+'6')
        CONTRASTS[s+'_fit_'+k]=(s+'_hold',s+'_'+k)
for a in ('B2','T2','S3'):
    CONTRASTS['repeat_'+a]=('P_'+a,'P_'+a+'_'+a)
    for b in MIX:
        CONTRASTS[a+'_double_to_'+b]=('P_'+a+'_'+a,b)
for b in LEGACY[2:]:
    CONTRASTS['method_'+b]=('P_B2',b)


def write(name,rows):
    if not rows:return
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def group(rows,cols):
    bags=defaultdict(list)
    for r in rows:
        bags[tuple(r[k] for k in cols)].append(r)
    for k,v in bags.items():
        yield dict(zip(cols,k)),v


@lru_cache(maxsize=30000)
def lev(a,b):
    # Myers bit-vector edit distance for arbitrary length integer strings.
    eq=defaultdict(int)
    for j,k in enumerate(a):
        eq[k]|=1<<j
    score=len(a)
    if not score:return len(b)
    top=1<<(score-1)
    pos,neg=-1,0
    for k in b:
        e=eq[k]
        v=e|neg
        h=(((e&pos)+pos)^pos)|e
        p=neg|~(h|pos)
        m=pos&h
        score+=bool(p&top)-bool(m&top)
        p=(p<<1)|1
        pos=(m<<1)|~(v|p)
        neg=p&v
    return score


def metrics(rows):
    for x in rows:
        assert x['tokens']==len(x['ref'])
        assert len(x['hyp'])==x['tokens']+x['insert']-x['delete']
        assert lev(tuple(x['ref']),tuple(x['hyp']))==x['insert']+x['delete']+x['replace']
    d={k:sum(x[k] for x in rows) for k in ('tokens','insert','delete','replace')}
    err=d['insert']+d['delete']+d['replace']
    return dict(**d,errors=err,per=100*err/d['tokens'])


def vector_matrices(path,sc,sub,day,ticks):
    name=sc+'__'+sub
    base=STABLE/'vectors'/name
    hist=load(base/'history.npz')
    frozen=load(base/day/'vectors.npz')
    rows=load(path.parent/'vectors.npz')
    g={}
    # Additional M0 features are label-free, exact prefixes, never the independent tail.
    with np.load(OUT.parent/'window_s42'/'pooled'/name/(day+'.npz')) as f:
        keys=[tuple(k) for k in f['windows']]
        for k in KEYS:
            extra=[]
            for n in ticks:
                for a,b in [(0,1),(0,n//10),(0,n//10-1),(n//10-1,n//10)]:
                    extra.append(f[KEYS[k]][keys.index((a,b,0))] if k.startswith('D')
                                 else frozen[k][a:b].mean(0))
            arr=np.concatenate([hist[k],rows[k],extra])
            g[k]=gram(arr,k,len(hist[k]))
            assert np.isfinite(g[k]).all()
    return g,len(rows['D01'])


def pair(m,a,b):
    u,v=np.sqrt(m[a,a]),np.sqrt(m[b,b])
    assert min(u,v)>0
    return dict(pre_norm=u,post_norm=v,shrink=u-v,cosine=np.clip(m[a,b]/u/v,-1,1),
        displacement=np.sqrt(max(0.,u*u+v*v-2*m[a,b])) if a!=b else 0.)


def gap(day,h):
    def parse(s):return date.fromisoformat(s[4:].replace('.','-'))
    return (parse(day)-parse(h)).days


def process(path,tables,old):
    doc=json.loads(path.read_text())
    ctx=doc['context']
    sc,sub,day=map(ctx.get,('scenario','subject','day'))
    ticks=[w['after'] for w in doc['states']]
    g,offset=vector_matrices(path,sc,sub,day,ticks)
    traj=doc['trajectory']
    prefix=doc['prefix']
    meta=json.loads((STABLE/'vectors'/(sc+'__'+sub)/'group.json').read_text())
    assert meta['history_sha256']==ctx['history_sha256'] and max(doc['history_days'])<day
    assert len(set(doc['ids']))==len(traj)
    for j,w in enumerate(doc['states']):
        n=w['after']
        key=dict(scenario=sc,subject=sub,seed=ctx['seed'],day=day,after=n)
        arms=w['arms']
        assert set(arms)==set(POOLS['expanded'])
        seen=prefix[:n//10-1]
        recent=metrics(traj[n-10:n])
        prior=dict(**key,history=len(meta['history']),gap_days=gap(day,max(doc['history_days'])),
             recent_per=recent['per'],cumulative_per=metrics(traj[:n])['per'])
        p,z=arms['P_hold']['pre'],arms['Z_hold']['pre']
        u=offset+4*j
        for k,m in g.items():
            prior['initial_'+k]=np.sqrt(m[u,u])
            prior['cum_'+k]=np.sqrt(m[u+1,u+1])
            prior['agreement_'+k]=pair(m,u+2,z)['cosine']
            prior['now_'+k]=np.sqrt(m[p,p])
            prior['change_'+k]=pair(m,z,p)['displacement']
            prior['modelcos_'+k]=pair(m,z,p)['cosine']
            assert pair(m,z,u+3)['displacement']/(1+np.sqrt(m[z,z]))<0.002,(sc,day,n,k)
        tables['decision'].append(prior)
        assert arms['P_B2']['eval']==traj[n:n+10]
        ref=[x['ref'] for x in traj[n:n+10]]
        scores={}
        for name,r in arms.items():
            src=r['parent']
            retained={'P':len(seen),'Z':0,'R':len(seen)-1}[src]
            assert r['prior_steps']==len(seen)*3 and r['retained_steps']==retained*3
            if retained:assert r['start_hash']==seen[retained-1]['hash']
            else:assert r['start_hash']==meta['model_digest']
            assert r['pre']==arms[src+'_hold']['pre'] and r['labels_available']
            ids=r['indices']
            new=list(range(n-9,n+1))
            replay=random.Random('42/'+str(n)).sample(range(1,n-9),10)
            assert ids==dict(new=new,dup=new*(n//10),legacy=new+replay,all=list(range(1,n+1)),none=[])[r['source']]
            assert r['prior_uses']==sum(3*len(h['indices']) for h in seen)
            assert r['added_uses']==len(ids)*r['added_steps']
            assert all(max(h['indices'])<=h['after']<=n-10 for h in seen)
            assert [x['ref'] for x in r['eval']]==ref and len(ref)==10
            met=metrics(r['eval'])
            scores[name]=met
            stages=r['steps']
            if not stages:
                assert r['pre']==r['post'] and r['start_hash']==r['end_hash']
            if len(stages)==2:
                base=name[:-1] if name.endswith('6') else name[:4]
                same_hash=stages[0]['hash']==arms[base]['steps'][0]['hash']
                tables['restart_check'].append(dict(**key,arm=name,first=base,same_hash=int(same_hash)))
            if (sc,day,n,name) in old:
                prev=old[sc,day,n,name]
                tables['legacy_check'].append(dict(**key,arm=name,errors=met['errors'],old_errors=prev['errors'],
                  exact=int(all(met[x]==int(prev[x]) for x in ('tokens','insert','delete','replace')))))
            cost=sum(v['train_s'] for v in stages)
            entry={k:v for k,v in r.items() if k not in ('indices','steps','eval','name')}
            tables['branches'].append(dict(**key,arm=name,**met,**entry,train_s=cost,total_train_s=cost+r['prior_seconds'],
               parameters=sum(dict((v['method'],v['parameters']) for v in stages).values()),
               ctc_excluded=sum(v['ctc_infeasible']*3 for v in stages),
               train_ids=' '.join(map(str,ids)),test_start=n+1,test_end=n+10,
               diagnosis_s=sum(v['diagnosis_s'] for v in stages),test_index=' '.join(map(str,range(n+1,n+11)))))
            for k,m in g.items():
                d=pair(m,r['pre'],r['post'])
                tables['diagnostics'].append(dict(**key,arm=name,feature=k,**d,
                  relative_shrink=d['shrink']/d['pre_norm'],errors=met['errors'],
                  gain_hold=metrics(arms[src+'_hold']['eval'])['errors']-met['errors']))
        for contrast,(base,alt) in CONTRASTS.items():
            a,b=scores[base],scores[alt]
            tables['contrasts'].append(dict(**key,contrast=contrast,base=base,alt=alt,tokens=a['tokens'],
                base_errors=a['errors'],alt_errors=b['errors'],base_per=a['per'],alt_per=b['per'],
                saved=a['errors']-b['errors'],gain_pp=a['per']-b['per']))
        pools=dict(POOLS,only_P=['P_hold','P_new','P_all'],only_new=['P_hold','Z_hold','P_new','Z_new'],
            no_rollback=[k for k in EXT if not k.startswith('R_')],with_restart=LEGACY+['Z_hold','Z_new','Z_all'],
            P_data=LEGACY+['P_new','P_all'],undo=LEGACY+['R_hold','R_B2'])
        pools.update(P_train=['P_new','P_all'],both_train=['P_new','P_all','Z_new','Z_all'],
            plus_Z_hold=['P_hold','P_new','P_all','Z_hold'],B2only=['P_B2'],B2plus=['P_B2','P_B2_B2'],
            P_retrain=['P_hold','P_new','P_all','Z_new','Z_all'])
        for pool,actions in pools.items():
            chosen=min(actions,key=lambda a:scores[a]['errors'])
            val=scores[chosen]
            tables['oracle'].append(dict(**key,pool=pool,winner=chosen,**val,
                saved_B2=scores['P_B2']['errors']-val['errors'],gain_pp=scores['P_B2']['per']-val['per']))

def main():
    original=read(OLD/'branches.csv')
    assert len(original)==3036 and len(read(OLD/'matrix.csv'))==506
    old={(r['scenario'],r['day'],int(r['after']),'P_'+r['action']):r for r in original if r['path']=='anchor'}
    tables=defaultdict(list)
    for path in sorted((OUT/'full').glob('*/*/done.json')):
        process(path,tables,old)
    assert tables['branches']
    for name,rows in tables.items():
        write(name,rows)
        print(name,len(rows))
    print('first hashes',Counter(r['same_hash'] for r in tables['restart_check']))
    print('legacy',Counter(r['exact'] for r in tables['legacy_check']))


if __name__=='__main__':
    main()
