"""Audit nonidentical reruns by branching at the actual third step. Never select on score."""
from factor import *


def first(name):
    return name[:-1] if name.endswith('6') else name[:4]


def check(f):
    doc=json.loads(f.read_text())
    sc,day=f.parent.parent.name,f.parent.name
    dest=Path('exact')/sc/day
    if (dest/'done.json').exists():return
    todo=[(w['after'],k,v) for w in doc['states'] for k,v in w['arms'].items()
        if len(v['steps'])==2 and v['steps'][0]['hash']!=w['arms'][first(k)]['steps'][0]['hash']]
    if not todo:return
    dest.mkdir(exist_ok=True,parents=True)
    model,records,hist,norm,ctx=prepare(sc,sc[:3],day,42,torch.device('cuda'))
    assert ctx==doc['context']
    stream,_=day_stream(sc[:3],records[day],norm)
    rows=[]
    vectors=[]
    for n,name,v in todo:
        saved=torch.load(Path('snapshots')/sc/day/(str(n)+'.pt'),map_location='cpu',weights_only=False)
        parent=init(model)
        if v['parent']=='P':parent.restore(saved['states']['P'])
        else:assert v['parent']=='Z'
        assert digest(parent.layers['B2'])==v['start_hash']
        batch=[stream[j-1] for j in v['indices']]
        assert max(v['indices'])<=n
        rewind(saved['rng'])
        stages=[]
        mid=None
        for j,op in enumerate(v['steps']):
            item=update(parent,op['method'],batch)
            if j==0:mid=copy.deepcopy(parent)
            probe,sec=diagnose(parent,stream[n-10:n])
            stages.append(dict(**item,hash=digest(parent.layers[op['method']]),vector=len(vectors),diagnosis_s=sec))
            vectors.append(probe)
        assert stages[0]['hash']==digest(mid.layers[v['steps'][0]['method']])
        rows.append(dict(after=n,arm=name,first=first(name),stages=stages,
                       three=evaluate(mid,stream[n:n+10]),six=evaluate(parent,stream[n:n+10])))
        del saved,mid,parent
    np.savez_compressed(dest/'vectors.npz',**pack(vectors))
    (dest/'done.json').write_text(json.dumps(rows,allow_nan=False))
    print('exact',sc,day,len(rows),flush=True)


if __name__=='__main__':
    for path in sorted(Path('full').glob('*/*/done.json')):
        check(path)
    print('complete',flush=True)
