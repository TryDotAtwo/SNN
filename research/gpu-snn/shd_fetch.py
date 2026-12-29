"""Fetch only the two published checkpoints and SHD on a study host.
Dataset hashes come from https://zenkelab.org/datasets/md5sums.txt
"""
from pathlib import Path
import gzip,shutil,time,sys
import urllib.request as U, zipfile, json, struct, sys, io, concurrent.futures
prefix='https://huggingface.co/'
ds='TryDotAtwo/snn-gpu-results'
rev='48e9e7d6e39282d03e48aaa14bdf7380d13f9c70'
def part(n,start,count):
    url=prefix+'datasets/'+ds+'/resolve/'+rev+'/'+n+'?download=true&part='+str(start)
    rq=U.Request(url,headers={'Range':'bytes=%d-%d'%(start,start+count-1)})
    with U.urlopen(rq,timeout=18) as f:
        if f.status!=206 or not f.headers['Content-Range'].startswith('bytes %d-'%start):raise RuntimeError('no range support')
        return f.read(count)
def read(n,start,count):
    for j in range(3):
        try:return part(n,start,count)
        except Exception:
            if j==2:raise
            time.sleep(1+j)

import zlib, hashlib
def contents(n,selector):
    url=prefix+'api/datasets/'+ds+'/tree/'+rev+'/'+n.split('/')[0]
    l=next(x['size'] for x in json.load(U.urlopen(url,timeout=20)) if x['path']==n)
    trailer=read(n,l-22,22)
    size,offset=struct.unpack_from('<II',trailer,12)
    cd=read(n,offset,size)
    while cd:
        assert cd[:4]==b'PK\x01\x02'
        fn,extra,comment=struct.unpack_from('<HHH',cd,28)
        name=cd[46:46+fn].decode('utf8')
        method=struct.unpack_from('<H',cd,10)[0]
        crc,comp,length=struct.unpack_from('<III',cd,16)
        pos=struct.unpack_from('<I',cd,42)[0]
        cd=cd[46+fn+extra+comment:]
        if not selector(name):continue
        data=read(n,pos,min(l-pos,30+fn+extra+comp+100))
        assert data[:4]==b'PK\x03\x04'
        start=30+sum(struct.unpack_from('<HH',data,26))
        raw=data[start:start+comp]
        if len(raw)!=comp:raw=read(n,pos+start,comp)
        raw=zlib.decompress(raw,-15) if method==8 else raw
        assert len(raw)==length and zlib.crc32(raw)==crc
        yield name,raw


base=Path(sys.argv[1]).resolve()
base.mkdir(exist_ok=True,parents=True)
expected={
    'native':'000913db6313eb9fa9d63287415376e6aacb81cb8e2733df12c4cc6c88eff347',
    'fits':'89f3fd0fc49f725de27f3d40d8f9ed4aebf573139ba9f340ad6e1c8d5e35f06e',
}
def models():
    need={sha:k for k,sha in expected.items() if not (base/(k+'.f32le')).exists()}
    def extract(archive,selector):
        for path,buf in contents(archive,selector):
            sha=hashlib.sha256(buf).hexdigest()
            if sha not in need:continue
            model=need.pop(sha)
            print('CHECKPOINT',archive,path,len(buf),sha,sep=',',flush=True)
            (base/(model+'.f32le')).write_bytes(buf)
            if not need:break
    primary="legacy/38b1d0ce917ae6bd1c04.zip"
    if need:
        extract(primary,lambda name:'paired_4090/speech/out/' in name and name.endswith('weights.f32le'))
    if need:
        folders=json.load(U.urlopen(prefix+'api/datasets/'+ds+'/tree/'+rev+'/legacy',timeout=20))
        for row in folders:
            path=row['path']
            if path==primary or not path.endswith('.zip'):continue
            extract(path,lambda name:'speech' in name and name.endswith('weights.f32le'))
            if not need:break
    for k,sha in expected.items():
        if hashlib.sha256((base/(k+'.f32le')).read_bytes()).hexdigest()!=sha:
            raise RuntimeError('checkpoint identity')
def speech(part):
    dest=base/('shd_'+part+'.h5')
    name=dest.name+'.gz'
    expected_md5={'train':'d47c9825dee33347913e8ce0f2be08b0','test':'3062a80ec0c5719404d5b02e166543b1'}[part]
    tmp=base/name
    if not tmp.exists() or hashlib.md5(tmp.read_bytes()).hexdigest()!=expected_md5:
        for prefix_url in ['https://zenkelab.org/datasets/','https://zenkelab.org/datasets/shd/']:
            try:
                with U.urlopen(prefix_url+name,timeout=90) as r,tmp.open('wb') as f:shutil.copyfileobj(r,f)
                if hashlib.md5(tmp.read_bytes()).hexdigest()==expected_md5:break
            except OSError:pass
        else:raise RuntimeError('SHD download failed '+name)
    with gzip.open(tmp) as r,dest.open('wb') as f:shutil.copyfileobj(r,f)
    print('INPUT',name,expected_md5,sep=',',flush=True)
with concurrent.futures.ThreadPoolExecutor() as pool:
    jobs=[pool.submit(models),pool.submit(speech,'test'),pool.submit(speech,'train')]
    for job in jobs:job.result()
