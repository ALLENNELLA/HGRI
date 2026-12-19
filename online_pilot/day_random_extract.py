"""Sentence-level paired resampling, using the same permutations for all models of a date."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from hgri_tools import prepare
from stream import day_stream
from stability_extract import forward, pack
from window_extract import stats
from toolbox import describe

SOURCE=Path('../stability_s42_01/vectors')
ROOT=Path('random')
SIZES=(10,20,40,80,160)
REPS=50


def sample(parts,hidden,idx,sizes):
    n=0
    start=0
    values=[]
    for k in sizes:
        for i in idx[start:k]:
            size,mu,cov,ac=parts[i]
            if n==0:
                m=mu
                c=cov.clone()
                t=ac.clone()
            else:
                dist=m-mu
                c.add_(cov).addr_(dist,dist,alpha=n*size/(n+size))
                t.add_(ac)
                m=m-dist*(size/(n+size))
            n+=size
        start=k
        C=c/(n-1)
        eig,U=torch.linalg.eigh(C)
        assert eig[-8]>1e-10
        values.append(dict(baseline_shift=m,amplitude_shift=C.diagonal().clamp_min(1e-8).sqrt().log(),
            temporal_shift=t[:,0]/(t[:,1]*t[:,2]).sqrt().clamp_min(1e-12),basis=U[:,-8:].contiguous(),
            **{name:x[idx[:k]].mean(0) for name,x in hidden.items()}))
    return values


def run(day,base,model,records,norm,subject):
    dest=ROOT/base.name
    dest.mkdir(exist_ok=True,parents=True)
    outfile=dest/(day+'.npz')
    if outfile.exists():
        return
    doc=json.loads((base/day/'done.json').read_text())
    xs,meta=day_stream(subject,records[day],norm)
    assert meta==doc['metadata']
    sizes=[k for k in SIZES if 2*k<=len(xs)]
    hidden=forward(model,xs)
    err=0
    with np.load(base/day/'vectors.npz') as old:
        for key,x in hidden.items():
            n=len(xs)//10
            a=x[:10*n].reshape(n,10,-1).mean(1).numpy()
            b=old[key][:n].reshape(n,-1)
            err=max(err,float(np.max(abs(a-b)/(1+abs(b)))))
    assert err<1e-4,err
    parts=[stats([x]) for x in xs]
    rng=np.random.default_rng([42,int(subject[1:]),int(day[4:].replace('.',''))])
    idx=np.stack([rng.permutation(len(xs)) for _ in range(REPS)])
    orders=np.stack((idx[:,::2][:,:max(sizes)],idx[:,1::2][:,:max(sizes)]),axis=1)
    rows=[]
    check=0
    for rep,ab in enumerate(orders):
        assert len(np.unique(ab))==2*max(sizes)
        for order in ab:
            out=sample(parts,hidden,order,sizes)
            if rep==0:
                for k,r in zip(sizes,out):
                    direct=describe([xs[i] for i in order[:k]])
                    for key,v in direct.features.items():
                        got=r['basis']@r['basis'].T/4 if key=='subspace_shift' else r[key]
                        check=max(check,float(((v-got).abs()/(1+v.abs())).max()))
            rows.extend(out)
    assert check<1e-5,check
    np.savez_compressed(outfile,orders=orders,sizes=sizes,errors=[err,check],**pack(rows))
    print('done',day,sizes,err,check,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    sc,subject,first,stride=sys.argv[1:5]
    base=SOURCE/(sc+'__'+subject)
    doc=json.loads((base/'group.json').read_text())
    model,records,history,norm,ctx=prepare(sc,subject,doc['targets'][0],42,sys.argv[5] if len(sys.argv)>5 else 'cpu')
    model.eval().requires_grad_(False)
    assert history==doc['history'] and ctx['history_sha256']==doc['history_sha256']
    for day in doc['targets'][int(first)::int(stride)]:
        run(day,base,model,records,norm,subject)
    print('complete',flush=True)
