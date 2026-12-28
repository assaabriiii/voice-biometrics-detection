"""Five-speaker public proxy, not the live acceptance trial."""
import requests,os,time,pandas as pd
from .samples import OUT
from vbd.config import REPORTS
from pathlib import Path
base='http://127.0.0.1:8065'
assert requests.get(base+'/storage').status_code==403
client=requests.Session()
client.headers['x-demo-token']=os.environ['DEMO_TOKEN']
ids=(OUT/'ids').read_text().split()
def post(path,**kw):
    r=client.post(base+path,timeout=60,**kw)
    r.raise_for_status()
    return r.json()
for s in ids:
    assert post('/sample/'+s+'/enrol')['n_utts']==3
rows=[]
for s in ids:
    for case in ['test'+str(i) for i in range(5)]+[x for x in ids if x!=s]+['replay','vc_knn','tts_mms_knn']:
        t=time.perf_counter()
        r=post('/sample/'+s+'/'+case)
        dt=1000*(time.perf_counter()-t)
        assert (r['decision']=='accept')==(r['sv_score']>=r['sv_threshold'] and r['live_score']>=r['live_threshold'])
        group='impostor' if case in ids else 'genuine' if case.startswith('test') else case
        rows.append(dict(group=group,case=case,elapsed_ms=dt,**r))
    print(s,len(rows),flush=True)
df=pd.DataFrame(rows)
assert len(df)==60
print(pd.crosstab(df.group,df.decision))
print(df[['ms','elapsed_ms']].quantile(.95),(df.elapsed_ms<2000).mean())
a=client.get(base+'/storage').json()
assert len(a)==5 and all(x['encrypted'] and x['size']==796 for x in a)
df.to_csv(Path(REPORTS)/'s9_public_demo.csv',index=False)
print('PASS: decision logic, encrypted rows, 60 requests')
