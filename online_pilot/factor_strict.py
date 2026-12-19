"""Prefer actual shared midpoints for the isolated 3-vs-6 comparison."""
from factor_summary import *


def strict():
    d={(r['scenario'],r['day'],r['after'],r['arm']):r for r in read(OUT/'branches.csv')}
    fixed={}
    for f in (OUT/'exact').glob('*/*/done.json'):
        for r in json.loads(f.read_text()):
            k=(f.parent.parent.name,f.parent.name,str(r['after']),r['arm'])
            fixed[k]=r
    rows=[]
    for r in read(OUT/'restart_check.csv'):
        k=(r['scenario'],r['day'],r['after'],r['arm'])
        b,a=d[k],d[k[:3]+(r['first'],)]
        errors1,errors2=int(a['errors']),int(b['errors'])
        if not int(r['same_hash']):
            assert k in fixed,k
            x=fixed[k]
            p,q=metrics(x['three']),metrics(x['six'])
            assert p['tokens']==q['tokens']==int(a['tokens'])
            errors1,errors2=p['errors'],q['errors']
        rows.append(dict(**r,base_errors=errors1,alt_errors=errors2,
            original3=a['errors'],original6=b['errors'],tokens=a['tokens'],
            saved=errors1-errors2,gain_pp=(errors1-errors2)*100/int(a['tokens'])))
    write('strict_steps',rows)
    write('strict_summary',[totals(k,z) for k,z in group(rows,GROUP+('arm','first'))])
    print(len(rows),'rerun',sum(not int(r['same_hash']) for r in rows),
        '3 changed',sum(r['base_errors']!=int(r['original3']) for r in rows),
        '6 changed',sum(r['alt_errors']!=int(r['original6']) for r in rows))


if __name__=='__main__':strict()
