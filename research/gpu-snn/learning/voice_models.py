"""Restore only the previously trained public encoders and decision tables."""
from pathlib import Path
import requests,zipfile,hashlib,numpy as np
base="https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results"
rev="eb809809bfdb39fc60123fa42eab7465ae5c399c"
path="research/gpu-snn/recall"
r=requests.get(base.replace('co/datasets','co/api/datasets')+"/tree/"+rev+"/"+path,timeout=30)
print("HF",r.status_code,flush=True)
r.raise_for_status()
info={s["path"]:s for s in r.json()}
for f in range(3):
    target=path+"/voice-models-"+str(f)+".zip"
    n=info[target]
    print("SIZES",f,n['size'],flush=True)
    archive=Path('public-'+str(f)+'.zip')
    def valid():
        return archive.is_file() and archive.stat().st_size==n['size'] and hashlib.file_digest(archive.open('rb'),'sha256').hexdigest()==n['lfs']['oid']
    if not valid():
        with requests.get(base+"/resolve/"+rev+"/"+target,timeout=60,stream=True) as z:
            print("GET",f,z.status_code,flush=True)
            if z.status_code!=200:raise RuntimeError('missing models')
            with archive.open("wb") as w:
                for b in z.iter_content(1024*1024):w.write(b)
    assert valid()
    d=Path(str(f));d.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for file in ['compact-weights.npz','compact-test.csv','compact.json']:
            key='trials/'+str(f)+'/'+file
            if key not in z.namelist():
                raise RuntimeError('missing published member')
            (d/file).write_bytes(z.read(key))
    with np.load(d/'compact-weights.npz',allow_pickle=False) as t:
        if f==0:print('ARCH',[(k,v.shape) for k,v in t.items()])
print("RESTORED_PUBLIC")
