"""Within-condition statistics for non-overlapping prompt windows. Requires NumPy only."""
import csv,json,itertools
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/'online_results'/'stability_s42'
KEYS={'D01':'baseline_shift','D02':'amplitude_shift','D04':'basis','D06':'temporal_shift',
      'early':'encoder.early','middle':'encoder.middle','late':'encoder.late','output':'output'}
LAGS=(10,20,40,80,160)
PERMS=1000


def read(file):
    with file.open(encoding='utf-8-sig') as fp:
        return list(csv.DictReader(fp))


def write(name,rows):
    with (ROOT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load(file):
    with np.load(file) as f:
        return {name:f[k].astype('float64') for name,k in KEYS.items()}


def gram(arr,key,nh):
    # Dot product for two normalized rank-eight projectors P=UU'/4, Q=VV'/4.
    if key=='D04':
        assert np.allclose(arr.transpose(0,2,1)@arr,np.eye(8),atol=1e-6)
        n,c,r=arr.shape
        u=arr.transpose(0,2,1).reshape(n*r,c)
        g=np.square(u@u.T).reshape(n,r,n,r).sum((1,3))/16
        center=g[:nh].mean(0)
        return (g-center[None,:]-center[:,None]+center[:nh].mean())[nh:,nh:]
    x=arr.reshape(len(arr),-1)
    x=x[nh:]-x[:nh].mean(0)
    return x@x.T


def varstats(g,groups):
    # One-way unbalanced random effects. For vectors use the covariance trace.
    k=len(groups)
    idx=np.concatenate(groups)
    n=len(idx)
    wm=sum(g[np.ix_(ii,ii)].sum()/len(ii) for ii in groups)
    msw=(g.diagonal()[idx].sum()-wm)/(n-k)
    msb=(wm-g[np.ix_(idx,idx)].sum()/n)/(k-1)
    ne=(n-sum(len(ii)**2 for ii in groups)/n)/(k-1)
    vb=(msb-msw)/ne
    return msw,vb,vb/(msw+vb) if msw+vb>0 else None


def process(base,tables,counts,unique,refcheck):
    meta=json.loads((base/'group.json').read_text())
    sc=meta['scenario'];subject=meta['subject'];nh=len(meta['history'])
    header=dict(scenario=sc,subject=subject,model=meta['model'],seed=meta['seed'],history=nh)
    hist=load(base/'history.npz')
    assert len(hist['D01'])==nh and max(meta['history'])<min(meta['targets'])
    chunks=[hist];offset=0
    windows={};refs={};probes={};pre={};cps={};block={};info={}
    for day in meta['targets']:
        key=dict(**header,day=day)
        sub=base/day
        doc=json.loads((sub/'done.json').read_text())
        n=doc['trials'];md=doc['metadata'];parts=doc['windows']
        assert n==counts[sc,day] and n==len(md)
        order=[(r['block'],r['within_block_key']) for r in md]
        assert order==sorted(set(order))
        assert unique.setdefault(day,order)==order
        info[day]=dict(**key,trials=n)
        block[day]=np.array([x[0] for x in order])
        arr=load(sub/'vectors.npz')
        chunks.append(arr)
        assert all(len(v)==len(parts) and np.isfinite(v).all() for v in arr.values())
        windows[day]=[];pre[day]={};probes[day]=[]
        for j,(kind,a,b) in enumerate(parts):
            ix=offset+j
            if kind=='window':
                assert a==10*len(windows[day]) and b==a+10
                windows[day].append(ix)
            elif kind=='reference':
                assert a==n-30 and b==n
                refs[day]=ix
            elif kind=='prefix':
                assert a==0 and b<=n-30
                pre[day][b]=ix
            else:
                probes[day].append(ix)
            tables['vector_index'].append(dict(**key,row=j,kind=kind,start=a+1,end=b,
                  blocks=' '.join(map(str,sorted(set(block[day][a:b])))),file=str((sub/'vectors.npz').relative_to(ROOT))))
        offset+=len(parts)
        windows[day]=np.array(windows[day])
        assert len(windows[day])==n//10 and len(pre[day])==sum(t<=n-30 for t in LAGS)
        stages=[]
        if (sub/'checkpoints.json').exists():
            states=json.loads((sub/'checkpoints.json').read_text())
            vals=load(sub/'checkpoints.npz')
            assert len(vals['D01'])==3*len(states)
            chunks.append(vals)
            assert len({z['hash'] for z in states})==len(states)
            cps[day]={}
            for state in states:
                t=state['n'];stages.append(t)
                assert t<=n-30 and state['steps']==t//10*3
                cps[day][t]=np.arange(offset,offset+3)
                offset+=3
        tables['coverage'].append(dict(**info[day],groups=n//10,tail=n%10,reference_start=n-29,
            prefix_sizes=' '.join(map(str,pre[day])),checkpoints=' '.join(map(str,stages))))
    perms={d:np.random.default_rng(42).random((PERMS,len(ix))).argsort(axis=1) for d,ix in windows.items()}
    nd=len(pre)
    exact=nd<=7
    shuffle=(np.array(list(itertools.permutations(range(nd)))) if exact else
             np.random.default_rng(42).random((19999,nd)).argsort(axis=1))
    for kind in KEYS:
        arr=np.concatenate([c[kind] for c in chunks])
        g=gram(arr,kind,nh)
        assert g.shape==(offset,offset) and np.all(np.diag(g)>0)
        norm=np.sqrt(np.diag(g))
        dist=np.sqrt(np.maximum(np.diag(g)[:,None]+np.diag(g)[None,:]-2*g,0))
        cos=np.clip(g/np.outer(norm,norm),-1,1)
        assert np.isfinite(cos).all()
        scalar=np.outer(norm,norm)
        mat=cos[np.ix_([v[10] for v in pre.values()],list(refs.values()))]
        same=np.trace(mat)/nd
        other=(mat.sum()-np.trace(mat))/(nd*(nd-1))
        null=mat[np.arange(nd),shuffle].mean(axis=1)
        p=((null>=same-1e-12).sum()+int(not exact))/(len(null)+int(not exact))
        tables['matching'].append(dict(**header,feature=kind,days=nd,own_cos=same,other_cos=other,
             gap=same-other,first_hits=int((np.argmax(mat,axis=1)==np.arange(nd)).sum()),
             chance=1/nd,permutations=len(null),exact=exact,p=p))
        within=[];between=[];within_d=[];between_d=[]
        for day,idx in windows.items():
            k=dict(**info[day],feature=kind)
            size=len(idx)
            left,right=np.triu_indices(size,1)
            wc=cos[idx[left],idx[right]].mean()
            wd=dist[idx[left],idx[right]].mean()
            within.append(wc);within_d.append(wd)
            bc=[];bd=[]
            for other,ix in windows.items():
                if day==other:
                    continue
                c=cos[np.ix_(idx,ix)].mean()
                dd=dist[np.ix_(idx,ix)].mean()
                bc.append(c);bd.append(dd)
                if day<other:
                    between.append(c);between_d.append(dd)
                    tables['day_pairs'].append(dict(**k,other_day=other,cosine=c,euclidean=dd,
                         norm_gap=abs(norm[idx,None]-norm[ix]).mean()))
            tables['daily'].append(dict(**k,groups=size,mean_norm=norm[idx].mean(),norm_variance=norm[idx].var(ddof=1),
               within_cos=wc,between_cos=np.mean(bc),within_distance=wd,between_distance=np.mean(bd),
               vector_variance=(np.diag(g)[idx].sum()-g[np.ix_(idx,idx)].sum()/size)/(size-1)))
            if day in refcheck and sc==refcheck[day][0] and kind.startswith('D'):
                denom=1 if kind=='D04' else np.sqrt(np.prod(arr.shape[1:]))
                expected=refcheck[day][1][kind]
                diff=max(abs(norm[idx]/denom-expected))
                assert diff<1e-5,(day,kind,diff)
                tables['check'].append(dict(**k,max_delta=diff))
            ref=refs[day]
            for n,i in pre[day].items():
                vs=[cos[i,j] for d,j in refs.items() if d!=day]
                ds=[dist[i,j] for d,j in refs.items() if d!=day]
                tables['convergence'].append(dict(**k,prefix=n,ref_start=info[day]['trials']-29,
                     cosine=cos[i,ref],distance=dist[i,ref],relative_error=dist[i,ref]/norm[ref],
                     prefix_norm=norm[i],ref_norm=norm[ref],relative_magnitude_error=abs(norm[i]/norm[ref]-1),
                     other_cos=np.mean(vs),other_distance=np.mean(ds),rank_cos=1+sum(v>=cos[i,ref] for v in vs),
                     rank_distance=1+sum(v<=dist[i,ref] for v in ds),candidates=len(vs)+1))
            # All non-overlapping 10-trial groups as possible origins.
            pp=idx[perms[day]]
            bb=block[day][:size*10].reshape(size,10)
            for lag in LAGS:
                q=lag//10
                if size<=q:
                    continue
                ii=idx[:-q];jj=idx[q:]
                c=cos[ii,jj];dd=dist[ii,jj]
                null=cos[pp[:,:-q],pp[:,q:]].mean(1)
                null_d=dist[pp[:,:-q],pp[:,q:]].mean(1)
                crossing=bb[:-q,0]!=bb[q:,-1]
                for z in range(len(ii)):
                    tables['lag_pairs'].append(dict(**k,lag=lag,start=10*z+1,other_start=10*z+lag+1,
                         cross=int(crossing[z]),cosine=c[z],distance=dd[z],norm_gap=abs(norm[ii[z]]-norm[jj[z]])))
                tables['lags'].append(dict(**k,lag=lag,pairs=len(ii),cosine=c.mean(),distance=dd.mean(),
                     shuffled_cos=wc,shuffled_distance=wd,null_lo=np.quantile(null,.025),null_hi=np.quantile(null,.975),
                     dist_lo=np.quantile(null_d,.025),dist_hi=np.quantile(null_d,.975),
                     cos_delta=c.mean()-wc,cross_pairs=int(crossing.sum()),
                     same_block_cos=c[~crossing].mean() if (~crossing).any() else None,
                     cross_block_cos=c[crossing].mean() if crossing.any() else None))
            if day in cps:
                m0=cps[day][0]
                for t,ix in cps[day].items():
                    if kind.startswith('D') or t==0:
                        assert np.allclose(dist[m0,ix],0,atol=1e-5)
                    for z,x in enumerate(ix):
                        others=np.delete(ix,z)
                        tables['checkpoints'].append(dict(**k,checkpoint=t,probe='ABC'[z],start=info[day]['trials']-29+z*10,
                           model_distance=dist[m0[z],x],model_cos=cos[m0[z],x],relative_model_change=dist[m0[z],x]/norm[m0[z]],
                           data_distance=dist[x,others].mean(),data_cos=cos[x,others].mean(),
                           norm=norm[x],initial_norm=norm[m0[z]]))
        stats=dict(**header,feature=kind,days=len(windows),groups=sum(map(len,windows.values())),
                   within_cos=np.mean(within),between_cos=np.mean(between),within_distance=np.mean(within_d),
                   between_distance=np.mean(between_d))
        for name,m in [('vector',g),('magnitude',scalar)]:
            for field,v in zip(['within','between','icc'],varstats(m,list(windows.values()))):
                stats[name+'_'+field]=v
        if nd>=3:
            for omit in windows:
                ids=[v for day,v in windows.items() if day!=omit]
                tables['leave_day_out'].append(dict(**header,feature=kind,omitted=omit,
                      vector_icc=varstats(g,ids)[2],magnitude_icc=varstats(scalar,ids)[2]))
        tables['icc'].append(stats)


def run():
    counts=Counter()
    for r in read(next(ROOT.parents[1].glob('*/reproduced_by_seed.csv'))):
        if r['method']=='A0' and r['seed']=='42' and r['batch']=='input_hidden_output':
            counts[r['scenario'],r['day']]+=int(r['trials'])
    check={}
    for r in read(ROOT.parent/'phase2_s42/shifts.csv'):
        if r['method']=='A0':
            c=check.setdefault(r['day'],(r['scenario'],defaultdict(list)))[1]
            for key,name in zip(['D01','D02','D04','D06'],['baseline','amplitude','subspace','temporal']):
                c[key].append(float(r['raw_'+name+'_shift_value']))
    unique={};tables=defaultdict(list)
    for base in sorted((ROOT/'vectors').iterdir()):
        process(base,tables,counts,unique,check)
        print(base.name,flush=True)
    assert len(unique)==48 and len(tables['coverage'])==68 and len(tables['check'])==32
    assert len(tables['daily'])==544 and len(tables['convergence'])==311*8
    assert len(tables['lag_pairs'])==sum([1857,1789,1653,1381,931])*8
    for row in tables['coverage']:
        row['real_date_multiplicity']=sum(r['day']==row['day'] for r in tables['coverage'])
    tests=sorted(tables['matching'],key=lambda r:r['p'])
    prior=0
    for j,r in enumerate(tests):
        prior=max(prior,min(1,r['p']*(len(tests)-j)))
        r['holm_p']=prior
    for name,rows in tables.items():
        print(name,len(rows))
        write(name,rows)


if __name__=='__main__':
    run()
