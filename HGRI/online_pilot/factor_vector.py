"""Read a signed shift including space projection for a branch or intermediate stage."""
from factor_analysis import OUT,STABLE,KEYS,load,json
import argparse
import numpy as np


def shift(sc,day,t,arm,feature,stage='pre'):
    base=OUT/'full'/sc/day
    data=json.loads((base/'done.json').read_text())
    branch=next(w['arms'][arm] for w in data['states'] if w['after']==t)
    if stage=='first':
        ix=branch['steps'][0]['after_vector']
    else:
        ix=branch[stage]
    v=load(base/'vectors.npz')[feature][ix]
    h=load(STABLE/'vectors'/(sc+'__'+day[:3])/'history.npz')[feature]
    if feature=='D04':
        return (v@v.T-np.einsum('ncr,ndr->cd',h,h)/len(h))/4
    return v-h.mean(0)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('scenario')
    p.add_argument('day')
    p.add_argument('after',type=int)
    p.add_argument('arm')
    p.add_argument('feature',choices=KEYS)
    p.add_argument('stage',choices=('pre','post','first'))
    p.add_argument('--save')
    a=p.parse_args()
    x=shift(a.scenario,a.day,a.after,a.arm,a.feature,a.stage)
    print(x.shape,np.linalg.norm(x))
    if a.save:np.save(a.save,x)
