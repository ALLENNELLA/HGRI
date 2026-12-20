"""Secondary H15 sensitivity. Add cosine Gram matrices without fitting axes on held-out dates."""
from factor_analysis import *
from factor_predict import model


def kernels(rows):
    # Unit signed shifts with separate feature spaces for each subject.
    out={v:np.zeros((len(rows),len(rows))) for v in ('first','prefix')}
    for (sub,sc) in [('t12','t12_h15'),('t15','t15_h15')]:
        indices=[i for i,r in enumerate(rows) if r['scenario']==sc]
        name=sc+'__'+sub
        base=STABLE/'vectors'/name
        h=load(base/'history.npz')
        xs=defaultdict(list)
        for i in indices:
            day=rows[i]['day']
            n=int(rows[i]['after'])//10
            m=load(base/day/'vectors.npz')
            with np.load(OUT.parent/'window_s42'/'pooled'/name/(day+'.npz')) as z:
                k=list(map(tuple,z['windows'])).index((0,n,0))
                for f in KEYS:
                    xs['first',f].append(m[f][0])
                    xs['prefix',f].append(z[KEYS[f]][k] if f.startswith('D') else m[f][:n].mean(0))
        for (mode,f),vals in xs.items():
            g=gram(np.concatenate([h[f],vals]),f,len(h[f]))
            norm=np.sqrt(np.diag(g))
            column=('initial_' if mode=='first' else 'cum_')+f
            assert np.allclose(norm,[float(rows[i][column]) for i in indices],atol=1.e-6)
            out[mode][np.ix_(indices,indices)]+=(g/np.outer(norm,norm))*(5/len(KEYS))
    return out


def run():
    records=[r for r in read(OUT/'decision.csv') if r['scenario'].endswith('_h15')]
    km=kernels(records)
    subjects=np.array([r['subject'] for r in records])
    days=np.array([r['day'] for r in records])
    x=np.array([[r['subject']=='t15',float(r['history']),np.log1p(float(r['gap_days'])),float(r['after']),
                 float(r['recent_per']),float(r['cumulative_per'])] for r in records])
    lookup={(r['day'],r['after'],r['arm']):r for r in read(OUT/'branches.csv') if r['scenario'].endswith('_h15')}
    ref={(r['day'],r['after'],r['validation']):r for r in read(OUT/'predictions.csv')
         if r['features']=='base' and r['pool']=='extended3'}
    actions=POOLS['extended3']
    def branch(i,a):return lookup[days[i],records[i]['after'],a]
    y=np.array([[float(branch(i,'P_B2')['per'])-float(branch(i,a)['per']) for a in actions] for i in range(len(x))])
    out=[]
    for mode in ('leave_day_out','forward'):
        for d in sorted(set(days)):
            test=np.where(days==d)[0]
            train=np.where((days!=d) if mode=='leave_day_out' else ((days<d)&(subjects==d[:3])))[0]
            if len(set(days[train]))<3:continue
            sd=x[train].std(0)
            sd[sd<1.e-7]=1.
            a=np.clip((x-x[train].mean(0))/sd,-4,4)
            preds={}
            for tag,mat in dict(base=0,**km).items():
                g=a@a.T+mat
                # Center the Gram matrix using training rows only, preserving ridge intercept.
                center=g[:,train].mean(1)
                g=g-center[:,None]-center[None,:]+center[train].mean()
                mu=y[train].mean(0)
                w=np.linalg.solve(g[np.ix_(train,train)]+np.eye(len(train))*10,y[train]-mu)
                preds[tag]=g[np.ix_(test,train)]@w+mu
            assert np.allclose(preds['base'],model(x,y,train,test,1.))
            for j,i in enumerate(test):
                key={k:records[i][k] for k in BASE}
                row=dict(**key,validation=mode,tokens=branch(i,'P_B2')['tokens'],
                         fixed_errors=int(branch(i,'P_B2')['errors']))
                for tag,pred in preds.items():
                    a=actions[int(pred[j].argmax())]
                    row[tag+'_arm']=a
                    row[tag+'_errors']=int(branch(i,a)['errors'])
                    row[tag+'_saved']=row['base_errors']-row[tag+'_errors']
                assert row['base_arm']==ref[d,key['after'],mode]['chosen']
                out.append(row)
    write('directions',out)
    summary=[]
    for k,rs in group(out,GROUP+('validation',)):
        line=dict(**k,days=len(rs))
        for col in ('tokens','fixed_errors','base_errors','first_errors','prefix_errors','first_saved','prefix_saved'):
            line[col]=sum(int(r[col]) for r in rs)
        line.update(wins=sum(r['prefix_saved']>0 for r in rs),losses=sum(r['prefix_saved']<0 for r in rs))
        summary.append(line)
    write('direction_summary',summary)


if __name__=='__main__':run()
