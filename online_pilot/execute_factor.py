import sys,json
from pathlib import Path
import factor
factor.DEST=Path('full')
for file in Path('records').glob('*/*/done.json'):
    rows=json.loads(file.read_text())['states'][0]['arms']
    assert len(rows)==26 and len({str([r['ref'] for r in m['eval']]) for m in rows.values()})==1
    for name in ['Z','P']:
        for data in ['new','all','hold']:
            r=rows[name+'_'+data]
            assert r['added_steps']==(0 if data=='hold' else 3)
            assert max(r['indices'] or [0])<=20
            print(file,name,data,sum(t['insert']+t['delete']+t['replace'] for t in r['eval']))
if len(sys.argv)>1:
    for item in sys.argv[1:]:
        sc,day,n=item.split('/')
        factor.run(sc,day,int(n))
