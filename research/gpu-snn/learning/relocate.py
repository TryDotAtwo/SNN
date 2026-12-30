"""Control the location of each question without changing any symbol."""
from pathlib import Path
import argparse
import json
import os

import numpy as np

from fit import Fabric, need
from wave_fit import convert


def relocate(a,d):
    source=d/'wave'
    local=source/'near'
    convert(a,d/'partitioned',local/'ring',local=True)
    spec=[json.loads((folder/'ports.json').read_text()) for folder in (source,local)]
    n=(source/'test.u8').stat().st_size//(a.m['ticks']*a.m['bands'])
    old=np.memmap(source/'test.u8',mode='r',dtype='u1',shape=(n,a.m['ticks'],a.m['bands']))
    new=np.memmap(local/'test.u8',mode='w+',dtype='u1',shape=old.shape)
    origin=spec[0]['onset']
    new[:,:origin]=old[:,:origin]
    new[:,origin:]=0
    seen=set()
    for x,y in zip(spec[0]['slots'],spec[1]['slots'],strict=True):
        need(all(x[k]==y[k] for k in ('write','position','sign','period')),'changed assignment')
        for part in ('first','second'):
            to=(y[part],y['query'])
            need(to not in seen and to[0]>=origin,'temporal collision')
            seen.add(to)
            new[:,to[0],to[1]]=old[:,x[part],x['query']]
    new.flush()
    dest=local/'test.csv'
    if not dest.exists():
        os.link(source/'test.csv',dest)
    need(dest.samefile(source/'test.csv'),'wrong labels')
    print('RELOCATED',d,n,len(seen))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('layout',type=Path)
    ap.add_argument('folders',type=Path,nargs='+')
    args=ap.parse_args()
    a=Fabric(args.layout)
    for d in args.folders:
        relocate(a,d)
