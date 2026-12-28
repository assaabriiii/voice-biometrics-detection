import requests,os
from .samples import OUT
s=(OUT/'ids').read_text().split()[0]
url='http://127.0.0.1:8065'
c=requests.Session()
c.headers['x-demo-token']=os.environ['DEMO_TOKEN']
def send(endpoint,files,status,user='upload_test'):
    r=c.post(url+'/'+endpoint,data={'user_id':user},files=files,timeout=60)
    print(endpoint,r.status_code,flush=True)
    assert r.status_code==status
    return r.json()
clips=[('files',(p.name,p.read_bytes())) for p in sorted(OUT.glob(s+'_enrol*.mp3'))]
send('enroll',clips[:2],422)
send('enroll',clips,422,'   ')
send('verify',{'file':('bad.wav',b'bad')},422)
test={'file':('test.mp3',(OUT/f'{s}_test0.mp3').read_bytes())}
assert send('verify',test,200,'not_enrolled')['reason']=='unknown user'
assert send('enroll',clips,200)['dim']==192
send('enroll',clips,409)
assert send('verify',test,200)['sv_score'] is not None
print('Upload PASS')
