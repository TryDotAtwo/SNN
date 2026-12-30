"""Create the public measurement bundles from an explicit inventory only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import zipfile
import numpy as np

BAD=re.compile(r'(?i)BEGIN [A-Z ]*PRIVATE KEY|hf_[a-z0-9]{20,}|gh[porsu]_[a-z0-9]{23,}|[a-z]:[\\/]users[\\/]|ssh-(ed25519|rsa) |apikey|api_key|password=|authorization:|X-Amz-|Bearer [^ ]+|/home/|@[^ ]+\.|\b(?:\d{1,3}\.){3}\d{1,3}\b')
SMALL=['local','spatial','mono','stereo']
DIRECT=['input','interaural']
SPLITS=['train','valid','test']
CIRC=['joint','cut']


def validate(p):
    if p.is_symlink() or not p.is_file() or not p.stat().st_size:
        raise ValueError('missing or indirect data '+str(p))
    if p.suffix=='.npz':
        with np.load(p,allow_pickle=False) as f:
            for k in f.files:
                x=f[k]
                if x.dtype.kind not in 'fui' or not np.isfinite(x).all():
                    raise ValueError('invalid tensor '+str(p))
    elif p.suffix=='.npy':
        x=np.load(p,allow_pickle=False,mmap_mode='r')
        rows=5400 if '-train' in p.name else 8000
        if '-mixed' in p.name:
            assert x.dtype==np.int32
            rows//=2
        else:
            assert x.dtype==np.float32
        assert x.shape==(rows,9980) and np.isfinite(x).all()
    elif p.suffix=='.u8':
        meta=json.loads((p.parent/'data.json').read_text())[p.stem]
        x=np.memmap(p,dtype='u1',mode='r')
        assert len(x)==meta['rows']*140*100 and hashlib.sha256(x).hexdigest()==meta['sha256']
    elif p.name=='weights.f32le':
        size=int(dict(v.split('=',1) for v in (p.parent/'summary.txt').read_text().splitlines())['parameters'])
        x=np.fromfile(p,dtype='<f4')
        assert x.size==size and np.isfinite(x).all()
    else:
        assert p.suffix in ['.csv','.log','.txt','.json','.ids']
        text=p.read_text()
        if BAD.search(text):
            raise ValueError('excluded field in '+str(p))
        if p.name.endswith('-test.csv'):
            assert len(text.splitlines())==(16001 if 'cue' in p.parts else 8001)
        if p.name.endswith('-match.csv'):
            assert len(text.splitlines())==4001


def bundle(work,folder,name,files):
    assert len(files)==len(set(files))
    folder.mkdir(exist_ok=True,parents=True)
    final=folder/(name+'.zip')
    pending=folder/(name+'.partial')
    with zipfile.ZipFile(pending,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for f in files:
            item=work/f
            if not item.resolve().is_relative_to(work.resolve()):
                raise ValueError(f)
            validate(item)
            z.write(item,f)
    pending.replace(final)
    with final.open('rb') as f:
        sha=hashlib.file_digest(f,'sha256').hexdigest()
    print('BUNDLE',final.name,final.stat().st_size,sha,len(files),flush=True)


def make(work,folder,which,folds):
    def group(name,files):
        bundle(work,folder,name,files)
    for f in folds:
        base='folds/'+str(f)+'/'
        def add(name,files):
            group(name+'-'+str(f),[base+k for k in files])
        if 'wire' in which:
            add('wire',['data.json','valid.ids']+[k+ext for k in SPLITS for ext in ('.csv','.u8')])
        if 'baseline' in which:
            files=['test.csv','train.csv','valid.csv','data.json','valid.ids']
            for k in SMALL+DIRECT:
                files.extend([k+'-test.csv',k+'-weights.npz',k+'.json'])
                if k in SMALL:
                    files.append(k+'-epochs.csv')
            add('baseline',files)
        if 'snn' in which:
            files=['test.csv','train.csv','valid.csv','data.json','valid.ids','acute-test.csv']
            for k in CIRC:
                files.extend([k+'-test.csv',k+'.log',k+'/epochs.csv',k+'/summary.txt',k+'/weights.f32le'])
            add('snn',files)
        if 'diagnostic' in which:
            files=['test.csv','symmetry-match.csv']
            for k in CIRC:
                files.extend([k+tail for tail in ('-observe.log','-match.npz','-match.csv','-match.json')])
                for m in ('-all','-driven','-indirect'):
                    files.extend([k+m+z for z in ('-test.csv','-weights.npz','.json')])
            add('diagnostic',files)
        if 'activity' in which:
            for k in CIRC:
                add(k+'-activity',[k+'-'+part+tail for part in ('train','test') for tail in ('.npy','-mixed.npy')])
    if 'report' in which:
        files=['report/'+k+'.csv' for k in ('conditions','uncertainty','paired','unique','matching','matching-pairs')]
        files+=[k+'.log' for k in SMALL+['direct','gen','net','observe']]
        if (work/'report/main-total.csv').is_file():
            files+=['report/'+s+'.csv' for s in ('main-total','pairs-total','association-total','call-times','support')]
        group('tables',files)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('work',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('--which',nargs='+',default=['wire','baseline','snn','diagnostic','activity','report'])
    p.add_argument('--folds',nargs='+',type=int,default=[0,1,2])
    a=p.parse_args()
    make(a.work,a.folder,a.which,a.folds)
