"""Exact enumeration for the final two decisions, with a continuous B2 prefix."""
from paired import GROUPS,ACTIONS,branches,init,score,stats,prepare,day_stream,sample_past
from pathlib import Path
import torch,json,sys


def run(sc,day):
    model,days,_,s,ctx=prepare(sc,day[:3],day,42,torch.device('cuda'))
    data,_=day_stream(day[:3],days[day],s)
    torch.manual_seed(42)
    bank=init(model)
    last=(len(data)-1)//10*10
    def train(n):
        return data[n-10:n]+[data[i] for i in sample_past(42,n)]
    prefix=score(bank,data[:10])
    for n in range(10,last-10,10):
        assert bank.update('B2',bank.layers['B2'],train(n),3)['status']=='updated'
        prefix.extend(score(bank,data[n:n+10]))
    assert len(prefix)==last-10
    rows=[]
    first=branches(bank,train(last-10))
    for a in ACTIONS:
        child,rng,_=first[a]
        now=stats(score(child,data[last-10:last]))
        torch.set_rng_state(rng[0])
        torch.cuda.set_rng_state(rng[1])
        second=branches(child,train(last))
        for b in ACTIONS:
            end=stats(score(second[b][0],data[last:]))
            rows.append(dict(day=day,after=last-10,first=a,second=b,prefix=stats(prefix)['errors'],
                             first_errors=now['errors'],second_errors=end['errors'],
                             total=stats(prefix)['errors']+now['errors']+end['errors']))
        del second
    print(day, min(rows,key=lambda r:r['total']),next(r for r in rows if r['first']==r['second']=='B2'),flush=True)
    with Path('tail_'+day+'.json').open('x') as f:
        json.dump(rows,f)


if __name__=='__main__':
    for group in GROUPS:
        for sc,date in group:
            day=sc[:3]+'.'+date
            if not Path('tail_'+day+'.json').exists():
                run(sc,day)
