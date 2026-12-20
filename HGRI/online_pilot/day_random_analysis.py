"""Evaluate two disjoint random samples from a day. Never pool histories or resamples as dates."""
import csv
import itertools
import json
from collections import defaultdict
import numpy as np
from stability_analysis import ROOT, KEYS, read

OUT=ROOT.parent/'day_random_s42'
SIZES=(10,20,40,80,160)
R=50


def write(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def kernel(x,h,space):
    # x: repeat x (A1...Ad,B1...Bd) x feature dimensions
    r,n=x.shape[:2]
    if not space:
        a=(x-h.mean(0)).reshape(r,n,-1)
        return a@a.transpose(0,2,1)
    assert np.allclose(x.transpose(0,1,3,2)@x,np.eye(8),atol=2.e-6)
    a=x.transpose(0,1,3,2).reshape(r,n*8,-1)
    b=h.transpose(0,2,1).reshape(len(h)*8,-1)
    dot=np.square(a@a.transpose(0,2,1)).reshape(r,n,8,n,8).sum((2,4))/16
    center=np.square(a@b.T).reshape(r,n,8,-1).sum((2,3))/(16*len(h))
    ref=np.square(b@b.T).sum()/(16*len(h)**2)
    return dot-center[:,:,None]-center[:,None,:]+ref


def icc(g):
    # Within and between variance components for two samples per date.
    n=g.shape[1]//2
    if n<2:
        return dict(within=None,between=None,icc=None)
    i=np.arange(n)
    diag=g.diagonal(axis1=1,axis2=2).sum(1)
    fitted=(diag+2*g[:,i,i+n].sum(1))/2
    w=((diag-fitted)/n).mean()
    b=(((fitted-g.sum((1,2))/(2*n))/(n-1)).mean()-w)/2
    return dict(within=w,between=b,icc=b/(w+b) if w+b>0 else None)


def summarize(tag,dates,g,tables,cohort):
    d=len(dates)
    assert g.shape==(R,d*2,d*2)
    norm=np.sqrt(g.diagonal(axis1=1,axis2=2))
    assert np.isfinite(g).all() and (norm>0).all()
    a,b=norm[:,:d,None],norm[:,None,d:]
    ab=g[:,:d,d:]
    cos=np.clip(ab/(a*b),-1,1)
    dist=np.sqrt(np.maximum(0,a*a+b*b-2*ab))
    mag=2*abs(a-b)/(a+b)
    self_i=np.arange(d)
    wc=cos[:,self_i,self_i]; wd=dist[:,self_i,self_i]; wm=mag[:,self_i,self_i]
    def other(z):
        if d<2:
            return None
        return ((z.sum(1)+z.sum(2))/2-z[:,self_i,self_i])/(d-1)
    bc,bd,bm=map(other,[cos,dist,mag])
    agg=dict(**tag,cohort=cohort,days=d,within_cos=wc.mean(),within_norm_gap=wm.mean(),
             within_distance=wd.mean(),between_cos=None,cos_gap=None,between_distance=None,
             between_norm_gap=None,days_positive_gap=None)
    if d>1:
        agg.update(between_cos=bc.mean(),cos_gap=(wc-bc).mean(),between_distance=bd.mean(),
                   between_norm_gap=bm.mean(),days_positive_gap=int(((wc-bc).mean(0)>0).sum()))
    for name,matrix in [('vector',g),('magnitude',norm[:,:,None]*norm[:,None,:])]:
        for k,v in icc(matrix).items():
            agg[name+'_'+k]=v
    tables['summary'].append(agg)
    if cohort!='available':
        return
    if tag['sentences']==10:
        # Only split 1 for permutation: sentences can recur in other draws.
        exact=d<=7
        perm=(np.array(list(itertools.permutations(range(d)))) if exact else
              np.random.default_rng(42).random((19999,d)).argsort(axis=1))
        scores=cos[0][self_i,perm].mean(1)
        p=(int(np.sum(scores>=wc[0].mean()-1.e-12))+int(not exact))/(len(perm)+int(not exact))
        tables['permutation'].append(dict(**tag,days=d,repeat=1,within_cos=wc[0].mean(),between_cos=bc[0].mean(),
                gap=(wc[0]-bc[0]).mean(),permutations=len(perm),exact=exact,p=p))
    for i,day in enumerate(dates):
        key=dict(**tag,day=day)
        tables['daily'].append(dict(**key,repeats=R,within_cos=wc[:,i].mean(),
             cos_p05=np.quantile(wc[:,i],.05),cos_p95=np.quantile(wc[:,i],.95),
             between_cos=bc[:,i].mean() if d>1 else None,
             cos_gap=(wc[:,i]-bc[:,i]).mean() if d>1 else None,
             within_distance=wd[:,i].mean(),between_distance=bd[:,i].mean() if d>1 else None,
             within_norm_gap=wm[:,i].mean(),between_norm_gap=bm[:,i].mean() if d>1 else None,
             vector_variance=(wd[:,i]**2).mean()/2,
             magnitude_variance=((norm[:,i]-norm[:,d+i])**2).mean()/2))
        for j in range(R):
            tables['pairs'].append(dict(**key,repeat=j+1,cosine=wc[j,i],distance=wd[j,i],
                norm_A=norm[j,i],norm_B=norm[j,d+i],norm_gap=wm[j,i],
                other_cos=bc[j,i] if d>1 else None,other_distance=bd[j,i] if d>1 else None))
        for k in range(i+1,d):
            tables['date_pairs'].append(dict(**key,other_day=dates[k],
                    cosine=(cos[:,i,k]+cos[:,k,i]).mean()/2,
                    distance=(dist[:,i,k]+dist[:,k,i]).mean()/2,
                    norm_gap=(mag[:,i,k]+mag[:,k,i]).mean()/2))


def run():
    groups=defaultdict(list)
    for r in read(ROOT/'coverage.csv'):
        groups[(r['scenario'],r['subject'])].append(r)
    tables=defaultdict(list)
    orders={}
    for (sc,sub),rows in groups.items():
        print(sc,sub,flush=True)
        name=sc+'__'+sub
        base=ROOT/'vectors'/name
        header={k:rows[0][k] for k in ['scenario','subject','model','seed','history']}
        by_size=defaultdict(dict)
        for row in rows:
            day=row['day'];total=int(row['trials'])
            source=OUT/'random'/name/(day+'.npz')
            meta=json.loads((base/day/'done.json').read_text())['metadata']
            with np.load(source) as z:
                sizes=list(z['sizes']);idx=z['orders']
                assert sizes==[n for n in SIZES if n*2<=total]
                assert idx.shape==(R,2,sizes[-1]) and idx.min()>=0 and idx.max()<total
                assert (np.diff(np.sort(idx.reshape(R,-1),axis=1),axis=1)>0).all()
                if day in orders:
                    assert np.array_equal(orders[day],idx)
                else:
                    orders[day]=idx
                    for rep,ab in enumerate(idx):
                        for label,ids in zip(['A','B'],ab):
                            tables['draws'].append(dict(day=day,repeat=rep+1,group=label,
                                trials_1based=' '.join(map(str,ids+1)),
                                blocks=' '.join(str(meta[i]['block']) for i in ids)))
                tables['coverage'].append(dict(**header,day=day,trials=total,sizes=' '.join(map(str,sizes)),
                       repeats=R,hidden_max_error=z['errors'][0],input_max_error=z['errors'][1],
                       file=str(source.relative_to(OUT))))
                for key in KEYS.values():
                    x=z[key].astype(float)
                    x=x.reshape(R,2,len(sizes),*x.shape[1:])
                    for i,n in enumerate(sizes):
                        by_size[n].setdefault(day,{})[key]=x[:,:,i]
        with np.load(base/'history.npz') as hist:
            for n,mapping in by_size.items():
                dates=list(mapping)
                for code,key in KEYS.items():
                    tag=dict(**header,feature=code,sentences=n)
                    x=np.concatenate([mapping[d][key] for d in dates],axis=1)
                    order=list(range(0,2*len(dates),2))+list(range(1,2*len(dates),2))
                    h=hist[key].astype(float)
                    g=kernel(x[:,order],h,code=='D04')
                    # Independent check against direct signed vectors for first pair.
                    left,right=x[0,:2]
                    if code=='D04':
                        left=left@left.T/4
                        right=right@right.T/4
                        h=np.einsum('ncr,ndr->cd',h,h)[None,:,:]/(4*len(h))
                    assert np.isclose(g[0,0,len(dates)],np.sum((left-h.mean(0))*(right-h.mean(0))),atol=1e-7)
                    summarize(tag,dates,g,tables,'available')
                    for cap in (80,160):
                        ids=[i for i,day in enumerate(dates) if day in by_size.get(cap,{})]
                        if n<=cap and len(ids)>=2:
                            jj=ids+[i+len(dates) for i in ids]
                            summarize(tag,[dates[i] for i in ids],g[:,jj][:,:,jj],tables,'fixed'+str(cap))
                    if n==10 and len(dates)>2:
                        for omit in range(len(dates)):
                            ids=[i for i in range(len(dates)*2) if i%len(dates)!=omit]
                            tables['sensitivity'].append(dict(**tag,omitted=dates[omit],**icc(g[:,ids][:,:,ids])))
    assert len(orders)==48 and len(tables['coverage'])==68
    assert len(tables['pairs'])==sum([68,68,68,51,28])*8*R
    tests=tables['permutation']
    assert len(tests)==88
    adj=0
    for i,row in enumerate(sorted(tests,key=lambda x:x['p'])):
        adj=max(adj,min(1.,row['p']*(len(tests)-i)))
        row['holm_p']=adj
    for name,rows in tables.items():
        print(name,len(rows))
        write(name,rows)


if __name__=='__main__':
    run()
