"""Frozen M0 reference and window vectors. Preserve PCA projectors via their rank-8 bases."""
import argparse
import json
from pathlib import Path
import traceback
import numpy as np
import torch
from hgri_tools import prepare
from experiment1_extension import make_plan
from stream import ordered, materialize, day_stream
from session import Session,digest
from toolbox import describe

ROOT=Path('vectors')
SHORT={'t12_h21','t15_h42','t17_h7'}
PREFIX=(10,20,40,80,160)
POSITIONS=['encoder.early','encoder.middle','encoder.late']
INPUT=['baseline_shift','amplitude_shift','temporal_shift','subspace_shift']


@torch.no_grad()
def forward(model,examples):
    device=next(model.parameters()).device
    model.eval()
    features={}
    def extract(k):
        def hook(module,args,out):
            x=out[0] if isinstance(out,(tuple,list)) else out
            features[k]=x.reshape(-1,x.shape[-1]).mean(0)
        return hook
    hooks=[model.resolve(k).register_forward_hook(extract(k)) for k in POSITIONS]
    values={k:[] for k in POSITIONS+['output']}
    try:
        for x,_,_ in examples:
            features.clear()
            z,n=model(x[None].to(device),torch.tensor([len(x)]))
            if int(n[0])<1:
                raise ValueError('No valid frames')
            features['output']=z[0,:int(n[0])].float().softmax(-1).mean(0)
            for k in values:
                values[k].append(features[k])
    finally:
        for h in hooks:
            h.remove()
    return {k:torch.stack(v).detach().double().cpu() for k,v in values.items()}


def summarize(samples,network,start,end):
    desc=describe(samples[start:end])
    v=desc.features
    # Recover a basis from the symmetric scaled projector without storing O(C^2) per window.
    _,u=torch.linalg.eigh(desc.covariance)
    basis=u[:,-8:]
    assert torch.allclose(v['subspace_shift'],basis@basis.T/4,atol=1e-7)
    return {**v,'basis':basis,**{k:x[start:end].mean(0) for k,x in network.items()}}


def pack(rows):
    obj={k:torch.stack([r[k] for r in rows]).float().numpy() for k in rows[0] if k!='subspace_shift'}
    assert all(np.isfinite(a).all() for a in obj.values())
    return obj


def checkpoint_test(model,stream,out,ctx,rows0):
    torch.manual_seed(42)
    # The same samples and optimizer as the continuous B2 arm, with a fixed untouched tail.
    cal=Session(model,None,ctx,'B2',steps=3,lr=.0001)
    from session import sample_past
    tail=stream[-30:]
    limit=max(x for x in (10,50,100) if x<=len(stream)-30)
    meta=[]; windows=[]
    for n in range(0,limit+1,10):
        if n:
            replay=sample_past(42,n)
            fit=stream[n-10:n]+[stream[i] for i in replay]
            assert not set(x[2] for x in fit)&set(x[2] for x in tail)
            result=cal.bank.update('B2',cal.adapter,fit,3)
            assert result['status']=='updated'
        if n not in (0,10,50,100):
            continue
        cal.adapter.eval()
        h=digest(cal.adapter)
        meta.append(dict(n=n,hash=h,steps=3*(n//10)))
        # Re-extract every checkpoint on the identical 3 probes.
        net=forward(cal.adapter,tail)
        for j in range(3):
            s=summarize(tail,net,10*j,10*j+10)
            for k in INPUT:
                assert torch.equal(s[k],rows0[j][k])
            if not n:
                for k in net:
                    assert torch.allclose(s[k],rows0[j][k],atol=1e-6)
            windows.append(s)
    assert len(set(r['hash'] for r in meta))==len(meta)
    np.savez_compressed(out/'checkpoints.npz',**pack(windows))
    (out/'checkpoints.json').write_text(json.dumps(meta))


def group(sc,subject,targets,device):
    base=ROOT/(sc+'__'+subject)
    base.mkdir(exist_ok=True,parents=True)
    print('starting',sc,subject,len(targets),flush=True)
    model,days,history,stats,ctx=prepare(sc,subject,targets[0],42,device)
    model.eval().requires_grad_(False)
    original=digest(model)
    assert max(history)<min(targets)
    hist=[]
    for day in history:
        pairs=ordered(subject,days[day]['train'])[:10]
        assert len(pairs)==10
        x=materialize(subject,pairs,stats)
        hist.append(summarize(x,forward(model,x),0,10))
    np.savez_compressed(base/'history.npz',**pack(hist))
    (base/'group.json').write_text(json.dumps(dict(scenario=sc,subject=subject,seed=42,model=model.name,
         history=history,targets=targets,history_sha256=ctx['history_sha256'],model_digest=original)))
    print('reference ready',sc,subject,flush=True)
    for day in targets:
        out=base/day
        out.mkdir(exist_ok=True)
        if (out/'done.json').exists():
            continue
        samples,metadata=day_stream(subject,days[day],stats)
        n=len(samples)
        net=forward(model,samples)
        windows=[('window',i,i+10) for i in range(0,n-9,10)]
        windows+=[('prefix',0,j) for j in PREFIX if j<=n-30]
        windows+=[('reference',n-30,n)]
        windows+=[('probe',n-30+j,n-20+j) for j in (0,10,20)]
        vectors=[summarize(samples,net,i,j) for _,i,j in windows]
        np.savez_compressed(out/'vectors.npz',**pack(vectors))
        if sc in SHORT:
            checkpoint_test(model,samples,out,dict(scenario=sc,day=day,seed=42),vectors[-3:])
        assert digest(model)==original
        (out/'done.json').write_text(json.dumps(dict(trials=n,metadata=metadata,windows=windows)))
        print('done',sc,day,n,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('scenarios',nargs='+')
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    _,plan=make_plan()
    failures=[]
    for sc in args.scenarios:
        for subject,targets in plan['scenarios'][sc]['targets'].items():
            try:
                group(sc,subject,targets,torch.device(args.device))
            except Exception:
                traceback.print_exc()
                failures.append((sc,subject))
    print('failures',failures,flush=True)
    if failures:
        raise SystemExit(1)
