"""Frozen policy, sequential test-then-train, independent daily trajectories."""
import copy
import csv
import json
from pathlib import Path
import sys
import traceback
import numpy as np
import torch
from experiment1_base import run_epoch
from session import digest
from paired import init, prepare, day_stream, sample_past
from factor import rng, rewind, clock, evaluate, diagnose, pack, SRC
from stability_analysis import gram, KEYS, load
from joint_rule import matrix, PRIMARY, confirm, propose, label, check

ROOT = Path('results')
PLANS = matrix()


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, allow_nan=False))
    tmp.replace(path)


def table(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def metrics(rows):
    x = {k:sum(r[k] for r in rows) for k in ('tokens','insert','delete','replace')}
    e = x['insert']+x['delete']+x['replace']
    return dict(**x, errors=e, per=100*e/x['tokens'])


class State:
    def __init__(self, model):
        self.layers = init(model).layers
        self.actions = ()
        self.opt = torch.optim.AdamW([
            dict(params=m.parameters(), lr=.0001 if k=='B2' else .003, name=k)
            for k,m in self.layers.items()], weight_decay=0)
        self.layers.eval().requires_grad_(False)

    def __call__(self, x, lengths):
        for k in self.actions:
            if k != 'B2':
                x,lengths = self.layers[k](x,lengths)
        return x,lengths

    def hashes(self):
        return {k:digest(m) for k,m in self.layers.items()}

    def update(self, actions, batch, steps):
        self.actions = actions
        decoder = self.layers['B2']
        losses, excluded = [], []
        for group in self.opt.param_groups:
            m = self.layers[group['name']]
            assert all(a is b for a,b in zip(m.parameters(),group['params']))
            m.requires_grad_(group['name'] in actions)
        decoder.train('B2' in actions)
        count = sum(p.numel() for p in self.layers.parameters() if p.requires_grad)
        start = clock()
        for _ in range(steps if actions else 0):
            r,_ = run_epoch(decoder,batch,torch.device('cuda'),len(batch),self.opt,self)
            assert r['optimizer_steps'] == 1 and np.isfinite(r['ctc'])
            losses.append(r['ctc'])
            excluded.append(r['ctc_infeasible'])
        self.opt.zero_grad(set_to_none=True)
        self.layers.eval().requires_grad_(False)
        elapsed = clock()-start
        return dict(steps=len(losses),train_s=elapsed,losses=losses,excluded=excluded,
                    parameters=count,uses=len(batch)*len(losses),
                    rates={g['name']:g['lr'] for g in self.opt.param_groups if g['name'] in actions})


def fit(state, actions, steps, batch, recent, vectors, before):
    details = state.update(actions, batch, steps)
    hashes = state.hashes()
    changed = {k for k in before if hashes[k]!=before[k]}
    assert changed <= set(actions)
    if actions:
        assert changed == set(actions), (changed,actions)
    vector,seconds = diagnose(state,recent)
    vectors.append(vector)
    return dict(**details,action=label(actions),after_hash=hashes,post=len(vectors)-1,post_s=seconds)


def score(state, info, new):
    start = clock()
    rows = evaluate(state,new)
    info.update(metrics(rows),eval_s=clock()-start,predictions=rows)
    return rows


def run_plan(model, stream, method, path, hist, context, start_rng, pilot):
    rewind(start_rng)
    state = State(model)
    current,steps = PLANS[method]
    live = evaluate(state,stream[:10])
    events,vectors = [],[]
    before = state.hashes()
    for t in range(10,len(stream),10):
        assert len(live)==t
        ids = list(range(t-10,t))+sample_past(42,t)
        assert max(ids)<t and len(set(ids))==len(ids)
        batch = [stream[i] for i in ids]
        recent = stream[t-10:t]
        pre,seconds = diagnose(state,recent)
        vectors.append(pre)
        event = dict(after=t,train_ids=[i+1 for i in ids],labels_available=True,
                     pre=len(vectors)-1,pre_s=seconds,before_hash=before,
                     active_before=label(state.actions),incumbent=label(current))
        dynamic = method=='RULE'
        trial = propose(current,t) if dynamic else current
        if dynamic:
            incumbent = copy.deepcopy(state)
            seed = rng()
            shadow = fit(incumbent,current,steps,batch,recent,vectors,before)
            saved = rng()
            rewind(seed)
        attempt = fit(state,trial,steps,batch,recent,vectors,before)
        if pilot and t==10:
            assert all(attempt['after_hash'][k]!=before[k] for k in trial)
        # Only here do the two fitted paths first see the next signals.
        new = stream[t:t+10]
        actual = score(state,attempt,new)
        live.extend(actual)
        event.update(trial=attempt,end=t+len(actual),decision='fixed')
        if dynamic:
            other = score(incumbent,shadow,new)
            assert [r['ref'] for r in actual]==[r['ref'] for r in other]
            decision = confirm(attempt['errors'],shadow['errors'])
            event.update(shadow=shadow,decision=decision)
            if decision=='rollback':
                state = incumbent
                rewind(saved)
            else:
                current = trial
            del incumbent
        chosen = event['shadow'] if event['decision']=='rollback' else attempt
        before = chosen['after_hash']
        assert label(state.actions)==chosen['action']
        event.update(next_action=chosen['action'],cumulative_errors=metrics(live)['errors'])
        events.append(event)
    assert len(live)==len(stream) and before==state.hashes()
    path.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path/'vectors.npz',**pack(vectors))
    features = load(path/'vectors.npz')
    shifts=[]
    for k in KEYS:
        g = gram(np.concatenate([hist[k],features[k]]),k,len(hist[k]))
        for e in events:
            for name in ('trial','shadow'):
                if name not in e:
                    continue
                i,j = e['pre'],e[name]['post']
                u,v = (float(np.sqrt(max(g[a,a],0))) for a in (i,j))
                shifts.append(dict(after=e['after'],arm=name,component=k,pre=u,post=v,shrink=u-v,
                    cosine=float(np.clip(g[i,j]/(u*v),-1,1)) if u*v else '',
                    displacement=float(np.sqrt(max(g[i,i]+g[j,j]-2*g[i,j],0)))))
    table(path/'shifts.csv',shifts)
    arms=[e[key] for e in events for key in ('trial','shadow') if key in e]
    row = dict(**context,method=method,trials=len(live),**metrics(live),
               keeps=sum(e['decision']=='keep' for e in events),
               rollbacks=sum(e['decision']=='rollback' for e in events),
               **{k:sum(a[k] for a in arms) for k in ('steps','uses','train_s','eval_s')})
    save(path/'done.json',dict(summary=row,first=live[:10],events=events))
    return row


def dayrun(sc,day,pilot):
    base = SRC/(sc+'__'+sc[:3])
    meta = json.loads((base/'group.json').read_text())
    model,days,history,norm,ctx = prepare(sc,sc[:3],day,42,torch.device('cuda'))
    assert digest(model)==meta['model_digest'] and history==meta['history'] and max(history)<day
    assert ctx['history_sha256']==meta['history_sha256']
    stream,order = day_stream(sc[:3],days[day],norm)
    assert order==json.loads((base/day/'done.json').read_text())['metadata']
    if pilot:
        stream,order = stream[:30],order[:30]
    assert min(len(x) for x,_,_ in stream)>=32
    out = (Path('pilot') if pilot else ROOT)/sc/day
    out.mkdir(exist_ok=True,parents=True)
    save(out/'source.json',dict(context=ctx,history=history,metadata=order,ids=[str(x[2]) for x in stream]))
    torch.manual_seed(42)
    start_rng = rng()
    hist = load(base/'history.npz')
    choices = ['B2','A5','T2+A5+S3+B2','RULE'] if pilot else ['B2','RULE']+[m for m in PLANS if m not in ('B2','RULE')]
    rows=[]
    first=None
    for name in choices:
        path=out/name
        if not (path/'done.json').exists():
            run_plan(model,stream,name,path,hist,ctx,start_rng,pilot)
        data=json.loads((path/'done.json').read_text())
        r=data['summary']
        if first is None:
            first=data['first']
        assert data['first']==first and r['trials']==len(stream) and r['method']==name
        if pilot and name=='B2':
            ref=json.loads((Path('../factor_s42_v1/full')/sc/day/'done.json').read_text())
            baseline=ref['trajectory'][:len(stream)]
            assert baseline==first+sum([e['trial']['predictions'] for e in data['events']],[])
        r.update(fewer_vs_B2=rows[0]['errors']-r['errors'] if rows else 0,
                 gain_pp=rows[0]['per']-r['per'] if rows else 0.)
        rows.append(r)
        print('verified',sc,day,name,r['errors'],r['keeps'],r['rollbacks'],flush=True)
    assert len(set(r['tokens'] for r in rows))==1
    export_day(out,ctx,choices)
    table(out/'daily.csv',rows)
    return rows


def export_day(out,ctx,choices):
    curves=[]
    baseline={}
    audit=[]
    for name in choices:
        data=json.loads((out/name/'done.json').read_text())
        live=[]
        previous=None
        for e in [None]+data['events']:
            after=len(live)
            rows=data['first'] if e is None else e['trial']['predictions']
            if e is not None:
                assert after==e['after'] and max(e['train_ids'])<=after
                if previous is not None:
                    assert e['before_hash']==previous['after_hash']
                previous=e['trial']
                if name=='RULE':
                    a,b=e['trial'],e['shadow']
                    assert e['decision']==confirm(a['errors'],b['errors'])
                    if e['decision']=='rollback':
                        previous=b
                    assert e['next_action']==previous['action']
                    audit.append(dict(**ctx,after=after,end=e['end'],trial=a['action'],
                        incumbent=b['action'],trial_errors=a['errors'],incumbent_errors=b['errors'],
                        decision=e['decision'],next_action=e['next_action'],steps=a['steps']+b['steps']))
            live.extend(rows)
            if name=='B2':
                baseline[after]=rows
            assert [r['ref'] for r in rows]==[r['ref'] for r in baseline[after]]
            total=metrics(live)
            curves.append(dict(**ctx,method=name,after=after,end=len(live),**metrics(rows),
                fewer_vs_B2=metrics(baseline[after])['errors']-metrics(rows)['errors'],
                cumulative_errors=total['errors'],cumulative_per=total['per']))
        assert len(live)==data['summary']['trials'] and total['errors']==data['summary']['errors']
    table(out/'windows.csv',curves)
    table(out/'decisions.csv',audit)


def main():
    check()
    pilot=sys.argv[1]=='pilot'
    assert pilot or sys.argv[1]=='full'
    tasks=[]
    for sc in PRIMARY:
        meta=json.loads((SRC/(sc+'__'+sc[:3])/'group.json').read_text())
        tasks.append([(sc,d) for d in meta['targets']])
    assert list(map(len,tasks))==[9,17,13]
    queue=[group[0] for group in tasks[:2]] if pilot else [q[i] for i in range(17) for q in tasks if i<len(q)]
    if not pilot:
        assert Path('pilot/pass.json').exists()
    out=Path('pilot') if pilot else ROOT
    out.mkdir(exist_ok=True)
    save(out/'queue.json',queue)
    rows=[]
    failed=[]
    for sc,day in queue:
        try:
            rows.extend(dayrun(sc,day,pilot))
            table(out/'daily.csv',rows)
        except Exception:
            traceback.print_exc()
            failed.append([sc,day])
            if pilot or len(failed)>=3:
                raise
        finally:
            torch.cuda.empty_cache()
            save(out/'status.json',dict(last=[sc,day],rows=len(rows),failed=failed,total_days=len(queue)))
    if failed:
        raise RuntimeError(failed)
    assert len(rows)==(8 if pilot else 780)
    save(out/'pass.json',dict(rows=len(rows),days=len(queue)))
    print('passed',sys.argv[1],len(rows),flush=True)


if __name__=='__main__':
    main()
