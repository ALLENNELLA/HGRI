"""Keep each model and participant separate, retaining date-level tables and matched subsets."""
from collections import defaultdict
from statistics import median
from stability_analysis import read,ROOT,write,LAGS


def groups(rows,cols):
    by=defaultdict(list)
    for r in rows:
        by[tuple(r[k] for k in cols)].append(r)
    for key,items in by.items():
        yield dict(zip(cols,key)),items


def med(rows,cols):
    return {key:median(float(r[key]) for r in rows) for key in cols.split()}


def main():
    keys=['scenario','subject','feature']
    conv=[];lag=[];chk=[];change=[];threshold=[]
    for key,rows in groups(read(ROOT/'convergence.csv'),keys):
        for full in [False,True]:
            for n in LAGS:
                subset=[r for r in rows if int(r['prefix'])==n and (not full or int(r['trials'])>=190)]
                if not subset:
                    continue
                if full and n==10:
                    for r in subset:
                        same=sorted((v for v in rows if v['day']==r['day']),key=lambda t:int(t['prefix']))
                        norms=[float(v['relative_error']) for v in same]
                        assert len(norms)==5
                        for cutoff,tol in [(.8,.2),(.7,.3),(.9,.1)]:
                            passed=[float(x['cosine'])>=cutoff and float(x['relative_magnitude_error'])<=tol for x in same]
                            stable=next((m for j,m in enumerate(LAGS) if all(passed[j:])),None)
                            threshold.append(dict(**key,day=r['day'],min_cos=cutoff,tolerance=tol,
                                                  first_sustained=stable,**{'N'+str(m):int(ok) for m,ok in zip(LAGS,passed)}))
                        change.append(dict(**key,day=r['day'],N10_error=norms[0],N160_error=norms[-1],
                          improvement=norms[0]-norms[-1],monotone=int(all(x>=y for x,y in zip(norms,norms[1:]))),
                          cos10=float(same[0]['cosine']),cos160=float(same[-1]['cosine'])))
                conv.append(dict(**key,cohort='matched' if full else 'available',prefix=n,dates=len(subset),
                       **med(subset,'cosine relative_error relative_magnitude_error other_cos distance'),
                       first_hits=sum(int(r['rank_cos'])==1 for r in subset)))
    for key,rows in groups(read(ROOT/'lags.csv'),keys):
        for full in [False,True]:
            for n in LAGS:
                subset=[r for r in rows if int(r['lag'])==n and (not full or int(r['trials'])>=170)]
                if subset:
                    lag.append(dict(**key,cohort='matched' if full else 'available',lag=n,dates=len(subset),
                         **med(subset,'cosine shuffled_cos cos_delta distance shuffled_distance'),
                         above=sum(float(r['cosine'])>float(r['null_hi']) for r in subset),
                         below=sum(float(r['cosine'])<float(r['null_lo']) for r in subset)))
    for key,rows in groups(read(ROOT/'checkpoints.csv'),keys+['day','checkpoint']):
        assert len(rows)==3
        a=med(rows,'model_distance data_distance relative_model_change model_cos data_cos')
        chk.append(dict(**key,**a,model_to_data=a['model_distance']/a['data_distance']))
    for name,data in [('thresholds',threshold),('prefix_summary',conv),('prefix_change',change),('lag_summary',lag),('probe_summary',chk)]:
        write(name,data)


if __name__=='__main__':
    main()
