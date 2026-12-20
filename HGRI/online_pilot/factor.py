"""Causal branch generation and offline scoring at fixed B2 parents."""
import copy, json, time, random, sys, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from rapidfuzz.distance import Levenshtein
from paired import init,prepare,day_stream,sample_past
from session import digest
from stability_extract import forward,pack
from toolbox import describe

SRC=Path('../stability_s42_01/vectors')
DEST=Path('records')
TICKS=(20,40,80)


def plan():
    yield from [(s+'_hold',s,'none','',False) for s in 'ZPR']
    for s in 'ZP':
        for data in ('new','all','dup'):
            yield s+'_'+data,s,data,'B2',False
            if data!='dup':
                yield s+'_'+data+'6',s,data,'B2 B2',False
    for data in ('new','all'):
        yield 'F_'+data,'P',data,'B2',True
    for action in ('B2','A4','A5','S3','T2','B2 B2','S3 S3','T2 T2','S3 T2','T2 S3'):
        yield 'P_'+action.replace(' ','_'),'P','legacy',action,False
    yield 'R_B2','R','legacy','B2',False


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def rng():
    return torch.get_rng_state(),torch.cuda.get_rng_state(),random.getstate(),np.random.get_state()


def rewind(r):
    torch.set_rng_state(r[0])
    torch.cuda.set_rng_state(r[1])
    random.setstate(r[2])
    np.random.set_state(r[3])


@torch.no_grad()
def evaluate(bank,items):
    rows=[]
    for x,y,_ in items:
        z,n=bank(x[None].cuda(),torch.tensor([len(x)]))
        logits,lens=bank.layers['B2'](z,n)
        a=logits[0,:int(lens[0])]
        assert torch.isfinite(a).all()
        hyp=[i for i in a.argmax(-1).cpu().unique_consecutive().tolist() if i]
        ref=y.tolist()
        c=Counter(i.tag for i in Levenshtein.editops(ref,hyp))
        rows.append(dict(ref=ref,hyp=hyp,tokens=len(ref),insert=c['insert'],delete=c['delete'],replace=c['replace']))
    return rows


@torch.no_grad()
def diagnose(bank,probe,base=None):
    start=clock()
    if base is None:
        batch=[]
        for x,y,i in probe:
            u,n=bank(x[None].cuda(),torch.tensor([len(x)]))
            batch.append((u[0,:int(n[0])].cpu(),y,i))
        desc=describe(batch)
        row=dict(desc.features)
        row.pop('subspace_shift')
        row['basis']=torch.linalg.eigh(desc.covariance)[1][:,-8:].contiguous()
    else:
        batch=probe
        row={k:base[k] for k in ('baseline_shift','amplitude_shift','basis','temporal_shift')}
    row.update({k:v.mean(0) for k,v in forward(bank.layers['B2'],batch).items()})
    return row,clock()-start


def update(bank,act,batch):
    ts=clock()
    outcome=bank.update(act,bank.layers['B2'],batch,3)
    elapsed=clock()-ts
    assert outcome['status']=='updated' and outcome['steps']==3,outcome
    return dict(**outcome,train_s=elapsed,method=act,lr=bank.optimizers[act].param_groups[0]['lr'],
                parameters=sum(v.numel() for v in bank.layers[act].parameters()))


def indices(t):
    recent=list(range(t-10,t))
    return dict(new=recent,all=list(range(t)),legacy=recent+sample_past(42,t),
                dup=recent*(t//10),none=[])


def fork(t,parents,xs,out,history,trained,vectors):
    assert len(xs)==t
    pool=indices(t)
    recent=xs[-10:]
    states={k:digest(v.layers['B2']) for k,v in parents.items()}
    state=rng()
    initvec={}
    for k,v in parents.items():
        row,sec=diagnose(v,recent,vectors[initvec['Z'][0]] if k!='Z' else None)
        initvec[k]=(len(vectors),sec)
        vectors.append(row)
    # M0 is recoverable from original checkpoint. Store current and previous states incl. optimizer.
    snap=Path('snapshots')/out.parent.name/out.name
    snap.mkdir(parents=True,exist_ok=True)
    torch.save(dict(states={k:parents[k].snapshot() for k in ('P','R')},rng=state),snap/(str(t)+'.pt'))
    branches={}
    for name,k,kind,ops,fresh in plan():
        rewind(state)
        child=copy.deepcopy(parents[k]) if ops else parents[k]
        if fresh:
            child.optimizers['B2'].state.clear()
        ids=pool[kind]
        assert not ids or max(ids)<t
        batch=[xs[i] for i in ids]
        steps=[]
        pre,secs=initvec[k]
        post=pre
        for act in ops.split():
            layer=child.layers[act]
            assert all(a is b and a.data_ptr()!=c.data_ptr() for a,b,c in zip(
                layer.parameters(),child.optimizers[act].param_groups[0]['params'],parents[k].layers[act].parameters()))
            entry=update(child,act,batch)
            row,sec=diagnose(child,recent,vectors[pre] if act=='B2' else None)
            post=len(vectors)
            vectors.append(row)
            steps.append(dict(**entry,after_vector=post,diagnosis_s=sec,hash=digest(layer)))
        retained={'Z':0,'P':len(history),'R':len(history)-1}[k]
        meta=dict(name=name,parent=k,fresh=fresh,source=kind,indices=[i+1 for i in ids],labels_available=True,
            prior_steps=3*len(history),prior_uses=sum(len(z['indices'])*3 for z in history),
            prior_seconds=sum(z['train_s'] for z in history),retained_steps=3*retained,
            retained_uses=sum(len(z['indices'])*3 for z in history[:retained]),
            added_steps=3*len(steps),added_uses=len(ids)*3*len(steps),pre=pre,post=post,pre_s=secs,
            start_hash=states[k],end_hash=digest(child.layers['B2']),steps=steps)
        branches[name]=(child,meta)
        if name=='P_B2':
            next_rng=rng()
    assert len(branches)==26 and sum(z['added_steps'] for _,z in branches.values())==96
    assert all(states[k]==digest(v.layers['B2']) for k,v in parents.items())
    rewind(next_rng)
    return branches


def run(sc,day,limit):
    subj=sc[:3]
    out=DEST/sc/day
    if (out/'done.json').exists():
        return
    out.mkdir(exist_ok=True,parents=True)
    source=SRC/(sc+'__'+subj)
    model,records,hist,norm,ctx=prepare(sc,subj,day,42,torch.device('cuda'))
    doc=json.loads((source/'group.json').read_text())
    assert ctx['history_sha256']==doc['history_sha256'] and hist==doc['history']
    assert max(hist)<day and digest(model)==doc['model_digest']
    stream,metadata=day_stream(subj,records[day],norm)
    assert metadata==json.loads((source/day/'done.json').read_text())['metadata']
    assert min(len(z[0]) for z in stream[:limit+10])>=32
    ticks=[t for t in TICKS if t<=limit and t+10<=len(stream)]
    torch.manual_seed(42)
    zero=init(model)
    current=zero
    trajectory=evaluate(zero,stream[:10])
    history=[]
    vectors=[]
    rows=[]
    for t in range(10,max(ticks)+1,10):
        assert len(trajectory)==t
        ids=indices(t)['legacy']
        if t in ticks:
            forks=fork(t,dict(Z=zero,P=current,R=previous),stream[:t],out,history,trajectory,vectors)
            # Future is opened only after every candidate has been trained and diagnosed.
            for candidate,info in forks.values():
                start=clock()
                info['eval']=evaluate(candidate,stream[t:t+10])
                info['eval_s']=clock()-start
                assert len(info['eval'])==10
            arm={name:rec for name,(_,rec) in forks.items()}
            assert arm['P_hold']['eval']==evaluate(current,stream[t:t+10])
            previous=current
            current=forks['P_B2'][0]
            inf=arm['P_B2']
            update_info=inf['steps'][0]
            trajectory.extend(inf['eval'])
            rows.append(dict(after=t,arms=arm))
            del forks
            print(sc,day,t,'verified',len(arm),flush=True)
        else:
            previous=current
            current=copy.deepcopy(current)
            pre,sec=diagnose(current,stream[t-10:t])
            i=len(vectors)
            vectors.append(pre)
            update_info=update(current,'B2',[stream[k] for k in ids])
            post,sec2=diagnose(current,stream[t-10:t],pre)
            vectors.append(post)
            update_info.update(pre=i,after_vector=i+1,pre_s=sec,diagnosis_s=sec2,hash=digest(current.layers['B2']))
            trajectory.extend(evaluate(current,stream[t:t+10]))
        history.append(dict(**update_info,after=t,indices=[i+1 for i in ids]))
    data=dict(context=ctx,history_days=hist,metadata=metadata[:len(trajectory)],
        ids=[str(x[2]) for x in stream[:len(trajectory)]],trajectory=trajectory,
        prefix=history,states=rows,labels='available after scoring each prompted group')
    np.savez_compressed(out/'vectors.npz',**pack(vectors))
    (out/'done.json').write_text(json.dumps(data,allow_nan=False))
    print('finished',sc,day,flush=True)


if __name__=='__main__':
    for item in sys.argv[1:]:
        sc,day,limit=item.split('/')
        run(sc,day,int(limit))
