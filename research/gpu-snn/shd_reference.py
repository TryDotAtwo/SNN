"""Evaluate the two previously selected SHD checkpoints on the paired study host.

This is a separate timing and speaker-group control after the two new
training runs. Do not refit, tune or resplit. The service boundary, sample
IDs, binning, warmup and ordering are the same as in shd_learn.py.
"""
import csv
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

from shd_learn import speaker_groups
from shd_build_study import here, install_host, root


def build_fits(work):
    env=dict(os.environ)
    cap=subprocess.check_output(['nvidia-smi','--query-gpu=compute_cap','--format=csv,noheader'],
                                text=True).splitlines()[0].strip().replace('.', '')
    env.update(FITS_NEURONS='7168', FITS_FIRST_WIDTH='512', FITS_TILE_WIDTH='6656',
               FITS_ARCH=cap, SNN_OUTPUT_CLASSES='20', FITS_READOUT_LR_SCALE='1',
               EVENT_CELL_KIND='0', EVENT_INPUT_GAIN='1')
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp)
        for f in root.iterdir():
            if f.name!='training':
                (base/f.name).symlink_to(f)
        t=base/'training'/'shd'
        shutil.copytree(root/'training'/'shd',t)
        install_host(t)
        script=t/'fits_build.sh'
        script.write_text(script.read_text().split('rustc --edition')[0])
        subprocess.run(['bash',script,work/'build/fits'],env=env,cwd=work,check=True)


def read(path, y):
    with path.open() as inp:
        rows=list(csv.DictReader(inp))
    if not (len(y)==len(rows) and all(i==int(r['i']) and int(r['y'])==y[i] for i,r in enumerate(rows))):
        raise ValueError('test alignment')
    pred=np.array([int(r['pred']) for r in rows])
    if not ((0<=pred)&(pred<20)).all():
        raise ValueError('prediction')
    return pred, np.array([float(r['us']) for r in rows])


def main(work):
    if not (work/'paired.csv').is_file() or not (work/'service.csv').is_file():
        raise RuntimeError('evaluate the two trained arms first')
    start=time.monotonic()
    subprocess.run([sys.executable,'-B',here/'shd_fetch.py',work],cwd=work,check=True)
    print('REFERENCE_FETCH_SECONDS',time.monotonic()-start,flush=True)
    start=time.monotonic()
    build_fits(work)
    print('REFERENCE_BUILD_SECONDS',time.monotonic()-start,flush=True)
    env=dict(os.environ,SNN_RETAIN='31',SNN_OUTPUT_CLASSES='20')
    for var in ('STUDY_SPLIT','SAVE_COUNTS','STUDY_TRAIN_ARM','STUDY_GRAPH'):
        env.pop(var,None)
    for tag,mode,variant,w in [('archived','service','clock','native'),('compact','fits','fits','fits')]:
        subprocess.run([work/'build/service',mode,work/'build'/variant/'libshd_cuda.so',
                        w+'.f32le','shd_test.h5','TEST',tag],cwd=work,env=env,check=True)
    groups,y=speaker_groups(work,2264)
    data={tag:read(work/(tag+'.csv'),y) for tag in ['archived','compact','clock-joint','clock-acute','clock-cut']}
    with (work/'reference.csv').open('w',newline='') as f:
        o=csv.writer(f)
        o.writerow(['arm','group','n','correct','accuracy','p50_us','p95_us','mean_us'])
        for name in ('archived','compact'):
            pred,elapsed=data[name]
            for key,use in groups.items():
                a=np.sort(elapsed[use])
                n=len(a)
                k=int(np.count_nonzero(pred[use]==y[use]))
                o.writerow([name,key,n,k,k/n,a[math.ceil(n*.5)-1],a[math.ceil(n*.95)-1],a.mean()])
    with (work/'reference-paired.csv').open('w',newline='') as f:
        o=csv.writer(f)
        o.writerow(['first','second','group','n','agree','both','first_only','second_only','neither'])
        for name in ('archived','compact'):
            for alt in ['clock-joint','clock-acute','clock-cut']+(['archived'] if name=='compact' else []):
                for key,use in groups.items():
                    p,r=data[name][0][use],data[alt][0][use]
                    a,b=p==y[use],r==y[use]
                    o.writerow([name,alt,key,len(p),sum(p==r),sum(a&b),sum(a&~b),sum(~a&b),sum(~a&~b)])
    print((work/'reference.csv').read_text())
    print((work/'reference-paired.csv').read_text())


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
