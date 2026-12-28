"""Private Colab demo. One worker owns both inference and SQLite."""
import io, os, re, secrets, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import soundfile as sf, numpy as np, soxr, torch
from fastapi import FastAPI, HTTPException, UploadFile, Form, Request
from fastapi.responses import HTMLResponse
from vbd.system import VoiceAuth
from vbd import augment as A, config as C
from .samples import OUT

app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
pool=ThreadPoolExecutor(1)
ids=(OUT/'ids').read_text().split()
token=os.environ['DEMO_TOKEN']
store=os.environ['DEMO_STORE']
def init():
    torch.set_num_threads(1)
    if not Path(C.REPORTS,'s7_fusion_ens_lcnn_half_rawnet2x2_thresholds.csv').is_file():
        raise RuntimeError('Missing ensemble thresholds')
    return VoiceAuth(store)
engine=pool.submit(init).result()

@app.middleware('http')
async def guard(req:Request,call_next):
    from fastapi.responses import Response
    if req.url.path!='/' and not secrets.compare_digest(req.headers.get('x-demo-token','').encode(),token.encode()):
        return Response(status_code=403)
    r=await call_next(req)
    r.headers['Cache-Control']='no-store'
    return r

def job(fn,*args):
    return pool.submit(fn,*args).result()

def uid(s):
    if not re.fullmatch('[a-zA-Z0-9_-]{1,32}',s): raise HTTPException(422,'Invalid ID')
    return s

def audio(f):
    b=f.file.read(2000001)
    if len(b)>2000000: raise HTTPException(413,'Max 2 MB per clip')
    try:
        with sf.SoundFile(io.BytesIO(b)) as inp:
            sr=inp.samplerate
            if not (8000<=sr<=48000 and 1<=inp.channels<=2 and sr<inp.frames<=12*sr): raise ValueError
            w=inp.read(12*sr,dtype='float32',always_2d=True).mean(1)
        if not np.isfinite(w).all() or np.max(abs(w))<1e-4 or np.max(abs(w))>2: raise ValueError
        return soxr.resample(w,sr,16000)
    except Exception: raise HTTPException(422,'Invalid audio: expected 1–12 seconds of speech')

@app.post('/enroll')
def enroll(user_id:str=Form(),files:list[UploadFile]=None):
    if not files or not 3<=len(files)<=5: raise HTTPException(422,'Need 3–5 clips')
    def put(s,w):
        if s in engine.store.users(): raise HTTPException(409,'Already enrolled')
        return engine.enroll(s,w)
    return job(put,uid(user_id),[audio(f) for f in files])

def score(s,w):
    r=engine.verify(s,w)
    return dict(r,sv_threshold=engine.thr_sv,live_threshold=engine.thr_live)

@app.post('/verify')
def verify(file:UploadFile,user_id:str=Form()):
    return job(score,uid(user_id),audio(file))

@app.get('/storage')
def storage():
    return job(lambda:[dict(user=s,dimension=d,clips=n,encrypted=bool(e),size=b)
        for s,d,n,e,b in engine.store.db.execute('select user_id,dim,n_utts,enc,length(vec) from templates order by user_id')])

@app.get('/')
def home():
    return HTMLResponse(Path(__file__).with_name('panel.html').read_text().replace('OPTIONS',''.join(f'<option>{s}</option>' for s in ids)))

@app.post('/sample/{s}/{case}')
def sample(s:str,case:str):
    if s not in ids: raise HTTPException(404)
    def load(name): return A.load(str(OUT/name))
    if case=='enrol':
        return job(engine.enroll,s,[load(f'{s}_enrol{i}.mp3') for i in range(3)])
    if case in ['replay','vc_knn','tts_mms_knn']:
        w=load(f'{s}_{case}.flac')
    elif case in ['test'+str(i) for i in range(5)]:
        w=load(f'{s}_{case}.mp3')
        if case in ['test3','test4']: w=A.codec(w,'g711a')
    elif case in ids and case!=s:
        w=load(f'{case}_test0.mp3')
    else: raise HTTPException(404)
    return job(score,s,w)
