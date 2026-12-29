"""Retain derived study data, with an explicit list so the host is not archived."""
import argparse, sys, csv, hashlib, re, shutil, zipfile
from pathlib import Path

def inspect_bytes(buf):
    if re.search(rb'(?i)(authorization:|bearer |/home/|/Users/|api[_-]?key|PRIVATE KEY|gh[pors]_[0-9a-z]{20}|hf_[a-z0-9]{20})',buf):
        raise ValueError('unexpected field')

def emit(file):
    b=file.read_bytes()
    assert b
    inspect_bytes(b)
    print('ARTIFACT',file.name,len(b),hashlib.sha256(b).hexdigest())

def build(source,target):
    target.mkdir(exist_ok=True,parents=True)
    csvs=['async-service','clock-service','fits-service','replay','split-test','clock-test',
          'split-train','clock-train','census','split-service','remote-service','cut-29','cut-27','cut-7']
    heads=['direct','pooled','split','clock']
    files=[f+'.csv' for f in csvs+[x+'-linear' for x in heads]]
    files+=[n+'-head.f32le' for n in heads]+['census.cells']
    for name in files:
        file=source/name
        if name.endswith('.csv'):
            with file.open() as h:
                a=csv.reader(h)
                assert all(k in {'i','position','y','pred','us','self','donor_i','donor_pred','zero_pred'} for k in next(a))
                for i,row in enumerate(a):
                    assert int(row[0])==i and all(re.fullmatch(r'[0-9]+(?:\.[0-9]+)?',v) for v in row)
                assert i+1==(8156 if name.endswith('-train.csv') else 2264)
        if name.endswith('.cells'):
            assert file.stat().st_size==1059840 and max(file.read_bytes())<=2
        if name.endswith('.f32le'):
            d={'direct':14000,'pooled':1400,'split':9980,'clock':9980}[name.split('-')[0]]
            assert file.stat().st_size==4*(d+1)*20
        dest=target/name
        shutil.copyfile(file,dest)
        emit(dest)
    for model,d in [('direct',14000),('split',9980),('clock',9980)]:
        dest=target/(model+'-features.zip')
        with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for part,n in [('train',8156),('test',2264)]:
                for ext,width in [('x',4*d),('y',1)]+([('counts',4*d)] if model=='clock' and part=='test' else []):
                    file=source/(model+'-'+part+'.'+ext)
                    assert file.stat().st_size==n*width
                    inspect_bytes(file.read_bytes())
                    z.write(file,file.name)
        emit(dest)

if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]))
