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
ARMS=('joint','blocks')
CONDITIONS=('same0','other0','same20','other20')


def validate(p):
    if p.is_symlink() or not p.is_file() or not p.stat().st_size:
        raise ValueError('missing or indirect data '+str(p))
    if p.suffix=='.npz':
        with np.load(p, allow_pickle=False) as f:
            for k in f.files:
                x=f[k]
                if not re.fullmatch('[a-zA-Z0-9_.]+',k) or x.dtype.kind not in 'fui' or not np.isfinite(x).all():
                    raise ValueError('invalid numeric array '+str(p))
    elif p.suffix=='.npy':
        # Only synthetic, unsigned regional count traces, never audio traces.
        assert 'queries' in p.parts and 'counts' in p.name
        x=np.load(p,allow_pickle=False,mmap_mode='r')
        assert x.dtype==np.uint16 and x.ndim==2 and x.shape[1]==9980
    elif p.name=='weights.f32le':
        model=p.parent.parent if p.parent.name.startswith('epoch-') else p.parent
        size=int(dict(v.split('=',1) for v in (model/'summary.txt').read_text().splitlines())['parameters'])
        x=np.fromfile(p,dtype='<f4')
        assert x.size==size and np.isfinite(x).all()
    else:
        assert p.suffix in ['.csv','.log','.txt','.json','.ids']
        text=p.read_text()
        if BAD.search(text):
            raise ValueError('excluded field in '+str(p))
        if p.name.endswith(('-test.csv','-train.csv','-valid.csv')):
            name=p.stem.split('-')[-1]+'.csv'
            with (p.parent/name).open() as f:
                count=sum(1 for _ in f)
            if len(text.splitlines())!=count:
                raise ValueError('incomplete predictions '+str(p))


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


def model_files(d,parts):
    for a in ARMS:
        yield from [d+a+'.log',d+a+'/summary.txt',d+a+'/epochs.csv',d+a+'/weights.f32le']
        for s in parts:
            yield d+a+'-'+s+'.csv'


def geometry(root,folder):
    # Preserve scientific compiler outcomes without machine paths or package logs.
    lines=[]
    for name in ['compile-first.log','build.log']:
        if not (root/name).is_file(): continue
        for line in (root/name).read_text().splitlines():
            if 'static assertion failed' in line:
                lines.append('INITIAL '+line.split('/')[-1])
            if line.startswith(('BUILD ','BUILT ')):
                lines.append(line)
    (root/'compiler.txt').write_text('\n'.join(lines)+'\n')
    bundle(root,folder,'recall-geometry',
           ['joint-shape.csv','blocks-shape.csv','native.txt','isolated.txt','partition.txt',
            'partition.log','shape.log','compiler.txt'])


def query_results(root,folder):
    d='queries/0/'
    files=[d+v for v in ('train.csv','valid.csv','test.csv','ports.txt','valid.ids','explicit-test.csv')]
    files+=list(model_files(d,['train','test']))
    for arm in ARMS:
        files+=[d+arm+'-external-test.csv']
        for k in ['-late','-boundary']:
            files.extend([d+arm+k+'-test.csv',d+arm+k+'-weights.npz'])
    files+=['logical-report/'+k+'.csv' for k in ('bounds','cases','evidence','summary','witness','loads','heldout','within')]
    files+=['logical-report/joint-oracle.json','logical-report/joint-oracle-rows.txt',
            'logic.log','logical-runs.log','query-readout.log','oracle.log']
    bundle(root,folder,'query-outcomes',files)


def query_traces(root,folder):
    d='queries/0/'
    with (root/d/'test.csv').open() as f:
        tags=np.asarray([r['condition'] for r in csv.DictReader(f)])
    assert set(tags)==set(CONDITIONS)
    for arm in ARMS:
        c=np.load(root/d/(arm+'-test-counts.npy'),mmap_mode='r')
        assert len(c)==len(tags) and c.dtype==np.uint16
        files=[d+arm+'-train-counts.npy']
        for condition in CONDITIONS:
            part=d+arm+'-'+condition+'-counts.npy'
            np.save(root/part,c[tags==condition])
            bundle(root,folder,'query-'+arm+'-'+condition,[part])
        bundle(root,folder,'query-'+arm+'-train',files)


def merge(root,folder=None):
    d=root/'queries'/'0'
    with (d/'test.csv').open() as f:
        tags=np.asarray([r['condition'] for r in csv.DictReader(f)])
    assert set(tags)==set(CONDITIONS)
    for arm in ARMS:
        target=d/(arm+'-test-counts.npy')
        if target.exists():
            raise FileExistsError(target)
        x=np.lib.format.open_memmap(target, mode='w+', dtype=np.uint16,
                                    shape=(len(tags),9980))
        for condition in CONDITIONS:
            x[tags==condition]=np.load(d/(arm+'-'+condition+'-counts.npy'),mmap_mode='r')
        x.flush()


def effects(root,folder):
    bundle(root,folder,'routing-effects',['crossover/'+key+'.csv' for key in
                                         ['topology','loads','perturbation']])


def crossover(root,folder):
    files=['crossover/'+a+'-'+b+'.npz' for a in ARMS for b in ARMS]
    files+=['queries/0/learned.txt','identified.log','logical-report/total.csv',
            'crossover/explicit-test.csv']
    bundle(root,folder,'late-crossover',files+['crossover/test.csv','crossover/summary.csv','crossover.log'])


def voices(root,folder):
    for fold in range(3):
        d='trials/'+str(fold)+'/'
        files=list(model_files(d,['train','valid','test']))
        files.append(d+'profile-test.csv')
        for name in ['compact','flatfit','input-bin','joint-bin','joint-gap','blocks-bin','blocks-gap']:
            files.extend([d+name+k for k in ['.json','-epochs.csv','-test.csv','-weights.npz']])
        bundle(root,folder,'voice-models-'+str(fold),files)
    files=['report/'+v+'.csv' for v in ('witness','evidence','panels','cases','summary','sensitivity','differences','total')]
    files+=['panels/'+str(i)+'/panel.json' for i in range(3)]
    files+=['panels.log','probe.log','voice-runs.log','voices.log']
    bundle(root,folder,'voice-outcomes',files)


def transfer(root,folder):
    files=['template-summary.csv','restored-summary.csv']
    for name in files:
        with (root/name).open() as f:
            reader=csv.DictReader(f)
            assert {'fold','arm','n','correct','both','wrong','full'}<=set(reader.fieldnames)
            count=0
            for row in reader:
                n,correct,both,wrong,full=(int(row[k]) for k in ['n','correct','both','wrong','full'])
                assert n%4==0 and n>0 and correct==n//2+both-wrong and 0<=2*full<=both
                count+=1
            if not count: raise ValueError('no summary')
    bundle(root,folder,'speech-transfer',files)


def supplement(root,folder):
    files=['receiver/receive.csv','receiver/allocations.csv','receiver.log','age.log']
    def best(arm):
        p=root/'queries'/'0'/arm/'summary.txt'
        return int(dict(v.split('=',1) for v in p.read_text().splitlines())['best_epoch'])
    choices=sorted(set(map(best,ARMS)))
    if len(choices)>1:
        files+=['age/age.csv','age/offset.csv','families.log',
                'families/synaptic-effects.csv','families/synaptic.npz','families/cellular.npz',
                'fields.log','families/local-effects.csv','families/local.npz','families/drive.npz',
                'drive.log','families/regional-effects.csv','families/regional.npz','families/input.npz',
                'families/addresses.csv','families/zero.csv',
                'ports.log','families/restore_write-effects.csv','families/levels.csv',
                'families/restore_write.npz','families/restore_question.npz','families/mean_write.npz']
        for arm in ARMS:
            d='age/'+arm+'/'
            files+=['age/'+arm+'.log',d+'epochs.csv',d+'summary.txt']
            # Keep an extra best checkpoint only when it is a distinct epoch.
            best_study=int(dict(v.split('=',1) for v in (root/d/'summary.txt').read_text().splitlines())['best_epoch'])
            if best_study not in choices:
                files.append(d+'weights.f32le')
            for e in [0]+choices:
                directory=d+'epoch-'+str(e)+'/'
                files+=[directory+'weights.f32le',directory+'answers.npz',directory+'offset.npz']
    bundle(root,folder,'checkpoint-and-receiver',files)


if __name__=='__main__':
    choices={f.__name__:f for f in (geometry,query_results,query_traces,merge,voices,crossover,effects,supplement,transfer)}
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('parts',nargs='+',choices=list(choices))
    parser.add_argument('--out',type=Path,default=Path('public'))
    a=parser.parse_args()
    for part in a.parts:
        choices[part](a.work,a.out)
