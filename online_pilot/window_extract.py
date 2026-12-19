"""Pool input frame and within-trial pair statistics, without re-running the decoder."""
import sys, json
from pathlib import Path
import numpy as np
import torch
from candidate_experiment import load_history, digest
from experiment1_extension import OUT, make_plan
from stream import day_stream

SOURCE = Path('../stability_s42_01/vectors')
DEST = Path('pooled')


def stats(batch):
    xs = [x.double() for x, _, _ in batch]
    x = torch.cat(xs)
    mean = x.mean(0)
    cov = (x - mean).T @ (x - mean)
    ac = mean.new_zeros(3, 3, len(mean))
    for z in xs:
        z = z - z.mean(0)
        for j, lag in enumerate((1, 5, 10)):
            a, b = z[:-lag], z[lag:]
            ac[j, 0] += (a*b).sum(0)
            ac[j, 1] += (a*a).sum(0)
            ac[j, 2] += (b*b).sum(0)
    return len(x), mean, cov, ac


def pool(parts, decay):
    # Group weights are constant across frames in a group. Center around
    # the weighted mean before summing to avoid cancellation on extreme days.
    w = [2.**(-i/2) if decay else 1. for i in reversed(range(len(parts)))]
    den = sum(u*n for u,(n,*_) in zip(w,parts))
    df = den - sum(u*u*n for u,(n,*_) in zip(w,parts))/den
    m = sum(u*n*a for u,(n,a,_,_) in zip(w,parts))/den
    c = sum(u*(b+n*torch.outer(a-m,a-m)) for u,(n,a,b,_) in zip(w,parts))/df
    t = sum(u*d for u,(_,_,_,d) in zip(w,parts))
    eig, U = torch.linalg.eigh(c)
    assert eig[-8] > 1e-10
    return dict(baseline_shift=m, amplitude_shift=c.diagonal().clamp_min(1e-8).sqrt().log(),
                basis=U[:, -8:], temporal_shift=t[:,0]/(t[:,1]*t[:,2]).sqrt().clamp_min(1e-12))


def run(folder, days, norm):
    data = json.loads((folder/'done.json').read_text())
    samples, meta = day_stream(folder.name[:3], days[folder.name], norm)
    assert meta == data['metadata']
    n = len(samples)//10
    parts = [stats(samples[j*10:j*10+10]) for j in range(n)]
    # Key (a,b,d) covers groups [a,b), with d denoting exponential decay.
    keys = {(i, i+1, 0) for i in range(n)}
    for b in range(1,n):
        keys.add((0,b,0))
        if b>1:
            keys.add((0,b,1))
        keys.update((b-q,b,0) for q in (2,4,8) if q<=b)
    keys = sorted(keys)
    rows = [pool(parts[a:b],d) for a,b,d in keys]
    arr = {k:torch.stack([r[k] for r in rows]).float().numpy() for k in rows[0]}
    assert all(np.isfinite(x).all() for x in arr.values())
    out = DEST/folder.parent.name
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/(folder.name+'.npz'), windows=keys, **arr)
    print('done',folder.name,len(keys),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    records,plan=make_plan()
    assert plan==json.loads((OUT/'protocol.json').read_text())
    for sc in sys.argv[1:]:
        spec=plan['scenarios'][sc]
        path,_,norm=load_history(sc,spec,42)
        for subject,targets in spec['targets'].items():
            base=SOURCE/(sc+'__'+subject)
            meta=json.loads((base/'group.json').read_text())
            assert digest(path)==meta['history_sha256'] and meta['targets']==targets
            for day in targets:
                run(base/day,records[subject],norm[subject])
    print('complete',flush=True)
