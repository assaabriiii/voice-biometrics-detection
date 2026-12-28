from pathlib import Path
import tarfile, pandas as pd
from vbd.config import ROOT
D=Path(ROOT)/'data'
OUT=Path('/content/vbd_samples')
def prepare():
    OUT.mkdir(exist_ok=True)
    t=pd.read_csv(D/'protocols/fa_eval120_utts.csv')
    t=t[t.fold==0]
    ids=sorted(t.spk.unique())[:5]
    jobs={}
    def add(archive,name,dest):
        jobs.setdefault(archive,{})[Path(name).name]=OUT/dest
    for s in ids:
        rows=t[t.spk==s]
        for role,subset in [('enrol',rows[rows.role=='enrol'].head(3)),('test',rows[(rows.role!='enrol')&(rows.cond=='clean')].head(5))]:
            assert len(subset)==(3 if role=='enrol' else 5)
            for i,r in enumerate(subset.itertuples()):
                add(D/'raw/cv22_fa'/(r.rel.split('/')[0]+'.tar'),r.path,f'{s}_{role}{i}.mp3')
        for tag in ['replay','vc_knn','tts_mms_knn']:
            z=pd.read_csv(D/f'protocols/fa_spoof_{tag}.csv')
            add(D/f'spoof/{tag}.tar',z[z.spk==s].iloc[0].file,f'{s}_{tag}.flac')
    for archive,wanted in jobs.items():
        print(archive,len(wanted),flush=True)
        with tarfile.open(archive,'r|',bufsize=2**20) as tar:
            for m in tar:
                name=Path(m.name).name
                if m.isfile() and name in wanted:
                    wanted.pop(name).write_bytes(tar.extractfile(m).read())
                if not wanted: break
        assert not wanted,wanted
    (OUT/'ids').write_text(' '.join(ids))
    print(ids,flush=True)
if __name__=='__main__': prepare()
