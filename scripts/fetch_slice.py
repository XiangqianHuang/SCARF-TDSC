import requests,numpy as np,pathlib,hashlib,json,sys,os
base=os.environ.get('SCARF_HF_BASE','https://huggingface.co')
repo=base+'/datasets/anpaurehf/openwebexpertselections/resolve/c1cdc53e1e49e886d0a37183f3a48329f954d0ba/openwebtext_200m_idx.npy'
start=int(sys.argv[1]) if len(sys.argv)>1 else 100915841
n=int(sys.argv[2]) if len(sys.argv)>2 else 65536
out=pathlib.Path(__file__).resolve().parents[1]/'data'/f'idx_{start}_{n}.npy'
r=requests.get(repo,headers={'Range':'bytes=0-127'},timeout=60);r.raise_for_status();header=r.content
print('header',header)
b=start*24*4*2+128; e=b+n*24*4*2-1
with requests.get(repo,headers={'Range':f'bytes={b}-{e}'},stream=True,timeout=120) as r:
 print('range',r.status_code,r.headers.get('content-length'));r.raise_for_status()
 raw=r.content
if len(raw)!=n*24*4*2: raise RuntimeError((len(raw),n*24*4*2))
a=np.frombuffer(raw,dtype=np.uint16).reshape(n,24,4).copy()
np.save(out,a)
(out.with_suffix('.json')).write_text(json.dumps({'source':repo,'token_start':start,'tokens':n,'sha256':hashlib.sha256(raw).hexdigest(),'shape':list(a.shape)},indent=2))
print(out,a.shape,a.min(),a.max(),out.with_suffix('.json').read_text())
