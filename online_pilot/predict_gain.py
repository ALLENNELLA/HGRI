"""Forward-date, subject-specific rank test on forced-B2 snapshots. No policy rollout claims."""
from pathlib import Path
import json
import importlib.util
import sys
import numpy as np
from paired_analysis import A, ROOT, SHIFTS, read, write

spec=importlib.util.spec_from_file_location('detectors',Path(__file__).resolve().parents[1]/'toolbox/dynamic.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def featurize(r):
    numeric={k:float(v) if v else None for k,v in r.items() if k.startswith('current_') or k.startswith('D10')}
    obs=module.inspect(numeric,labels=True)
    assert obs['D07L']['value']==numeric['current_length_ratio']
    assert not obs['D05']['available'] and not obs['D09']['available']
    assert not any(k in module.inspect(numeric) for k in ('D07L','D08','D10'))
    short=[float(r['after'])/10,numeric['current_per']]
    extended=short+[numeric['current_'+k] for k in SHIFTS]+[numeric['current_'+k] for k in
                   ['extreme_sd','near_flat','blank','output_per_frame','length_ratio']]
    return short,extended


def test():
    rows=read(ROOT/'matrix.csv')
    assert len(rows)==506
    catalog=[dict(code=c,name=m.name,labels=m.labels,inputs=' '.join(m.inputs)) for c,m in module.CATALOG.items()]
    write(ROOT/'detectors.csv',catalog)
    diagnostics=[]
    for r in rows:
        numeric={k:float(v) if v else None for k,v in r.items() if k.startswith('current_') or k.startswith('D10')}
        obs=module.inspect(numeric,labels=True)
        diagnostics.append(dict(day=r['day'],path=r['path'],after=r['after'],
                          **{k:json.dumps(v.get('value')) for k,v in obs.items()}))
    write(ROOT/'diagnostics.csv',diagnostics)
    assert module.CATALOG['D05']({'history_tuning':{'a':[1,2],'b':[3,4]},'current_tuning':{'a':[1,2],'b':[3,4]}})['value']==0
    assert module.CATALOG['D09']({'history_layers':{'m':[1,2]},'current_layers':{'m':[2,3]}})['value']=={'m':1}
    anchor=[r for r in rows if r['path']=='anchor']
    preds=[]
    details=[]
    for day in sorted(set(r['day'] for r in anchor)):
        train=[r for r in anchor if r['subject']==day[:3] and r['day']<day]
        val=[r for r in anchor if r['day']==day]
        if not train:
            continue
        y=np.array([[100*int(r['gain_'+a])/int(r['following_tokens']) for a in A] for r in train])
        for idx,name in enumerate(['time_per','time_per_drift']):
            x=np.array([featurize(r)[idx] for r in train])
            z=np.array([featurize(r)[idx] for r in val])
            mu,std=x.mean(0),x.std(0)
            std[std<1e-8]=1
            x=(x-mu)/std
            z=np.clip((z-mu)/std,-3,3)
            beta=np.linalg.solve(x.T@x+len(train)*np.eye(x.shape[1]),x.T@(y-y.mean(0)))
            yh=z@beta+y.mean(0)
            gain=hits=0
            for r,p in zip(val,yh):
                a=A[int(p.argmax())]
                diff=int(r['gain_'+a])-int(r['gain_B2'])
                gain+=diff
                hits+=int(a in r['best_actions'].split())
                details.append(dict(day=day,after=r['after'],model=name,choice=a,fewer_vs_B2=diff,
                                     **{'predicted_pp_'+k:v for k,v in zip(A,p)}))
            preds.append(dict(day=day,training_days=' '.join(sorted(set(r['day'] for r in train))),
                              model=name,n_train=len(train),n_test=len(val),best_hits=hits,local_fewer_vs_B2=gain))
    write(ROOT/'forecast.csv',preds)
    write(ROOT/'forecast_detail.csv',details)
    print([(r['day'],r['model'],r['best_hits'],r['n_test'],r['local_fewer_vs_B2']) for r in preds])


if __name__=='__main__':
    test()
