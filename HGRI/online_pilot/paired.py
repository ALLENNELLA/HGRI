"""One-window lookahead vs forced B2. Every branch is fitted before the evaluator sees future signals."""
import copy
import csv
import json
import os
import sys
import traceback
from collections import Counter
from pathlib import Path

import torch
from rapidfuzz.distance import Levenshtein

from hgri_tools import prepare
from stream import day_stream, history_reference
from session import Bank, sample_past
from toolbox import describe

ACTIONS = ('hold','B2','A4','A5','S3','T2')
GROUPS = json.loads(os.environ.get("HGRI_PILOT_GROUPS", "[]"))


def init(adapter):
    bank = Bank(adapter,42,.003,('T2','A4','A5','S3'))
    bank.layers['B2'] = copy.deepcopy(adapter).eval().requires_grad_(False)
    bank.optimizers['B2'] = torch.optim.AdamW(bank.layers['B2'].parameters(),lr=.0001,weight_decay=0)
    bank.versions['B2'] = 0
    return bank


@torch.no_grad()
def score(bank, data):
    out=[]
    for signal,label,_ in data:
        x=signal[None].cuda()
        if len(signal)<32:
            x=torch.nn.functional.pad(x,(0,0,0,32-len(signal)))
        x,n=bank(x,torch.tensor([len(signal)]))
        logits,lens=bank.layers['B2'](x,n)
        z=logits[0,:int(lens[0])]
        if not torch.isfinite(z).all():
            raise FloatingPointError('nonfinite logits')
        hyp=[p for p in z.argmax(-1).cpu().unique_consecutive().tolist() if p]
        ops=Counter(o.tag for o in Levenshtein.editops(label.tolist(),hyp))
        out.append([len(label),ops['insert'],ops['delete'],ops['replace'],len(hyp),len(z),
                    float(z.float().softmax(-1)[:,0].sum())])
    return out


def stats(rows):
    n,i,d,r,h,f,b=map(sum,zip(*rows))
    return dict(tokens=n,insert=i,delete=d,replace=r,errors=i+d+r,per=100*(i+d+r)/n,
                output=h,frames=f,blank=b/max(f,1),length_ratio=h/n,output_per_frame=h/max(f,1))


def observation(parent,recent,current,reference):
    desc=describe(recent,parent,'cuda')
    sig=desc.covariance.diag().sqrt()
    state={k:v['value'] for k,v in reference.measure(desc).items()}
    return dict(**state,near_flat=float((sig<1e-4).double().mean()),
                extreme_sd=float(((sig>5)|(sig<.2)).double().mean()),**stats(current))


def branches(parent,train):
    # No access to the evaluation window. Optimizer moments, parameters, buffers
    # and generator state start from the same parent in each arm.
    rng=(torch.get_rng_state(),torch.cuda.get_rng_state())
    arms={'hold':(parent,rng,None)}
    for action in ACTIONS[1:]:
        torch.set_rng_state(rng[0])
        torch.cuda.set_rng_state(rng[1])
        child=copy.deepcopy(parent)
        layer=child.layers[action]
        opt=child.optimizers[action]
        assert all(a is b and a.data_ptr()!=c.data_ptr() for a,b,c in
                   zip(layer.parameters(),opt.param_groups[0]['params'],parent.layers[action].parameters()))
        result=child.update(action,child.layers['B2'],train,3)
        assert result['status']=='updated' and result['steps']==3
        arms[action]=(child,(torch.get_rng_state(),torch.cuda.get_rng_state()),result)
    return arms


def replay(mode,adapter,stream,reference,path,baseline):
    torch.manual_seed(42)
    parent=init(adapter)
    current=score(parent,stream[:10])
    trajectory=list(current)
    with path.open('x') as out:
        for n in range(10,len(stream),10):
            recent=stream[n-10:n]
            state=observation(parent,recent,current,reference)
            indices=sample_past(42,n)
            assert all(i<n-10 for i in indices)
            versions=parent.versions.copy()
            arms=branches(parent,recent+[stream[i] for i in indices])
            future=stream[n:n+10]
            results={k:score(v[0],future) for k,v in arms.items()}
            metrics={k:stats(rows) for k,rows in results.items()}
            best=min(v['errors'] for v in metrics.values())
            winners=[a for a in ACTIONS if metrics[a]['errors']==best]
            choice=winners[0] if mode=='greedy' else 'B2'
            current=results[choice]
            trajectory.extend(current)
            parent,rng,_=arms[choice]
            torch.set_rng_state(rng[0])
            torch.cuda.set_rng_state(rng[1])
            item=dict(after=n,prior=state,versions=versions,replay=[i+1 for i in indices],action=choice,
                      winners=winners,metrics=metrics,results=results,training={a:v[2] for a,v in arms.items()})
            if n==10:
                item['first']=trajectory[:10]
            print(json.dumps(item,allow_nan=False),file=out,flush=True)
            del arms
            if n%100==0 or n==10:
                print(path, n, choice,stats(trajectory)['errors'],flush=True)
    assert len(trajectory)==len(stream)
    match=sum(r[:4]==t for r,t in zip(trajectory,baseline))
    print(path,'finished',stats(trajectory),'phase2 B2 matched',match,flush=True)
    return dict(**stats(trajectory),matched_B2=match)


def dayrun(sc,date,refs):
    subject=sc[:3]
    day=subject+'.'+date
    root=Path('results')/day
    root.mkdir(exist_ok=False,parents=True)
    adapter,days,hist,s,ctx=prepare(sc,subject,day,42,torch.device('cuda'))
    stream,_=day_stream(subject,days[day],s)
    print(day,len(stream),flush=True)
    old=Path('../prompt_phase2_s42_v1/results')/day
    assert all(json.loads((old/'report.json').read_text())['context'][k]==v for k,v in ctx.items())
    with (old/'trials.csv').open(encoding='utf-8-sig') as f:
        baseline=[[int(r[k]) for k in ('tokens','insert','delete','replace')] for r in csv.DictReader(f) if r['method']=='B2']
    if sc not in refs:
        refs[sc]=history_reference(subject,days,hist,s)
    info={'context':ctx}
    for mode in ['greedy','anchor']:
        info[mode]=replay(mode,adapter,stream,refs[sc],root/(mode+'.jsonl'),baseline)
    (root/'done.json').write_text(json.dumps(info))


if __name__=='__main__':
    failures=[]
    refs={}
    for sc,date in GROUPS[int(sys.argv[1])]:
        if len(sys.argv)>2 and date not in sys.argv[2:]:
            continue
        try:
            dayrun(sc,date,refs)
        except Exception:
            traceback.print_exc()
            failures.append(date)
    print('Failed',failures)
    sys.exit(int(bool(failures)))
