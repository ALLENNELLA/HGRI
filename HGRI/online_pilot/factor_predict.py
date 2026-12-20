"""No future features. Train with date-level holdout and strictly forward sensitivity."""
from factor_analysis import OUT,KEYS,read,write,group,POOLS,BASE,GROUP
from statistics import median
import numpy as np


def model(x,y,train,test,scale):
    u=x[train]
    mu=u.mean(0)
    sd=u.std(0)
    sd[sd<1.e-7]=1.
    z=np.clip((x-mu)/sd,-4,4)*scale
    m=y[train].mean(0)
    gram=z[train].T@z[train]+np.eye(x.shape[1])*10
    return m+z[test]@np.linalg.solve(gram,z[train].T@(y[train]-m))


def predictions():
    data=[r for r in read(OUT/'decision.csv') if r['scenario'].endswith('_h15')]
    branches=read(OUT/'branches.csv')
    bykey={(r['scenario'],r['day'],r['after'],r['arm']):r for r in branches}
    days=np.array([r['day'] for r in data])
    subjects=np.array([r['subject'] for r in data])
    base=np.array([[r['subject']=='t15',float(r['history']),np.log1p(float(r['gap_days'])),float(r['after']),
                    float(r['recent_per']),float(r['cumulative_per'])] for r in data])
    cols=['initial','cum','agreement','now','change','modelcos']
    matrices={k:np.array([[float(r[k+'_'+f]) for f in KEYS] for r in data]) for k in cols}
    for k in ('initial','cum','now','change'):
        matrices[k]=np.log1p(matrices[k])
    records=[]
    variants={'base':[],'initial':['initial'],'cumulative':['cum'],'agreement':['cum','agreement'],
              'state':['cum','agreement','now','change','modelcos']}
    trace=[]
    for pool in ('legacy','core','extended3','expanded'):
        actions=POOLS[pool]
        def outcomes(a):
            return [bykey[r['scenario'],r['day'],r['after'],a] for r in data]
        anchor=outcomes('P_B2')
        y=np.array([[float(r['per'])-float(b['per']) for r,b in zip(anchor,outcomes(a))] for a in actions]).T
        for mode in ('leave_day_out','forward'):
            for day in sorted(set(days)):
                test=np.where(days==day)[0]
                train=np.where((days!=day) if mode=='leave_day_out' else ((days<day)&(subjects==day[:3])))[0]
                if len(set(days[train]))<3:continue
                assert not set(days[test])&set(days[train])
                choices={}
                for tag,include in variants.items():
                    x=np.column_stack([base]+[matrices[k] for k in include])
                    scale=np.ones(x.shape[1])
                    # Keep the combined diagnostic group scaled to roughly the same size across ablations.
                    if include:scale[base.shape[1]:]=np.sqrt(5/(len(include)*len(KEYS)))
                    pred=model(x,y,train,test,scale)
                    choices[tag]=[]
                    for local,i in enumerate(test):
                        pick=actions[int(pred[local].argmax())]
                        choices[tag].append(pick)
                        row=data[i]
                        key={k:row[k] for k in BASE}
                        scores=[bykey[row['scenario'],day,row['after'],v] for v in (pick,choices['base'][local])]
                        a,b=scores
                        c=anchor[i]
                        initial=choices['initial'][local] if 'initial' in choices else None
                        records.append(dict(**key,pool=pool,validation=mode,features=tag,
                            training_dates=len(set(days[train])),chosen=pick,base_choice=choices['base'][local],
                            tokens=int(c['tokens']),fixed_errors=int(c['errors']),base_errors=int(b['errors']),errors=int(a['errors']),
                            fixed_per=float(c['per']),base_per=float(b['per']),per=float(a['per']),
                            saved_fixed=int(c['errors'])-int(a['errors']),saved_base=int(b['errors'])-int(a['errors']),
                            gain_fixed=float(c['per'])-float(a['per']),gain_base=float(b['per'])-float(a['per']),
                            predicted_gain=float(pred[local].max()),train_days=' '.join(sorted(set(days[train])))))
                        for j,act in enumerate(actions):
                            trace.append(dict(**key,pool=pool,validation=mode,features=tag,arm=act,
                                   predicted_gain=pred[local,j],actual_gain=y[i,j]))
    write('predictions',records)
    write('estimates',trace)
    summary=[]
    for k,z in group(records,GROUP+('pool','validation','features')):
        row=dict(**k,days=len(z))
        for col in ('fixed_errors','base_errors','errors','tokens','saved_fixed','saved_base'):
            row[col]=sum(r[col] for r in z)
        for col in ('fixed_per','base_per','per','gain_fixed','gain_base'):
            row[col]=median(r[col] for r in z)
        for tag in ('fixed','base'):
            for name,s in [('wins',1),('losses',-1)]:
                row[name+'_'+tag]=sum(r['saved_'+tag]*s>0 for r in z)
        summary.append(row)
    write('prediction_summary',summary)


if __name__=='__main__':
    predictions()
