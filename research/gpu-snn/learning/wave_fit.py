"""Use all independently timed slots of each Tensor cycle as moving memory.

Only the study checkpoint changes. Per-port route assignment and all gains
are inherited from concurrent_fit. No evaluation labels or test seeds.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from fit import Fabric, W, I, LOW_BIAS, need, offset


def convert(a, model, out, local=False):
    fitted=json.loads((model/'fit.json').read_text())
    task=fitted['task']
    m=a.m
    p=np.fromfile(model/'weights.f32le',dtype='<f4')
    need(len(p)==m['parameters'] and (local or len(fitted['paths'])==fitted['width']==len(task['signs'])),'not all routes protected')
    paths={z[-1]:z for z in fitted['paths']}
    onset,turn=task['onset'],task['switch']
    end=m['ticks']
    need(onset%m['bin_ticks']==turn%m['bin_ticks']==end%m['bin_ticks']==0,
         'window boundaries must be whole bins')
    p[m['readout']:m['theta']]=0.
    p[m['bias1']]=-.5
    keys=[]
    for port in sorted(map(int,task['signs'])):
        target=a.site[port]
        query=port if local else int(task['away'][str(port)])
        s=task['signs'][str(port)]
        route=[target] if local else paths[target]
        delay=len(route)-1
        t=a.tiles[target]
        n=len(t)
        # End each integration interval with H=0 so the one-tick
        # delayed negative copy cannot cross a boundary.
        need(a.site[query]==route[0] and n+delay+1<=min(turn-onset,end-turn)
             and n<onset,'timing capacity')
        # Drop the scalar bit replica. Keep the CUDA <-> Tensor presence
        # marker and the two old wires carrying P and M around the ring.
        pair=a.pairs[target][1]
        j=offset(9,1)-m['pair_cells']
        w=pair['first_weight']+j+(j//m['lanes'])*m['lanes']
        ret=pair['first_return']+j
        tap=t[0]['first_weight']+16*9+1
        lock=t[0]['first_weight']+16*9+9
        need(p[w]==p[ret]==W and p[w+m['lanes']]==p[lock]==-I and p[tap]==0,
             'unexpected storage wiring')
        p[w]=p[ret]=p[w+m['lanes']]=0
        p[pair['first_bias']+j]=LOW_BIAS
        # Tile 1 (row 1, col 1) holds last turn's bit. Tile 1 (9,1)
        # supplies the delayed lock. At tick n the whole cycle is full.
        p[tap]=W
        for k in range(onset//m['bin_ticks'],end//m['bin_ticks']):
            scale=s*a.r[target]['cells']*m['bin_ticks']/8
            p[m['readout']+m['width']+k*m['regions']+target] = (
                -scale if k*m['bin_ticks']<turn else scale)
        for u in range(n):
            early=onset+((u-onset-delay)%n)
            late=turn+((u-turn-delay)%n)
            need(early+delay<turn-1 and late+delay<end-1,'trailing guard')
            keys.append(dict(write=port,query=query,position=u,period=n,delay=delay,
                             first=early,second=late,sign=s))
    out.mkdir(exist_ok=True,parents=True)
    p.tofile(out/'weights.f32le')
    protocol=dict(ticks=m['ticks'],bands=m['bands'],onset=onset,switch=turn,
                  low=task['low'],high=task['high'],slots=keys)
    (out.parent/'ports.json').write_text(json.dumps(protocol,indent=2)+'\n')
    fitted['slots']=keys
    (out/'fit.json').write_text(json.dumps(fitted,indent=2)+'\n')
    print('WAVE',out,len(keys),'bits',len(task['signs']),'rings',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('layout',type=Path)
    ap.add_argument('folders',type=Path,nargs='+')
    args=ap.parse_args()
    a=Fabric(args.layout)
    for d in args.folders:
        convert(a,d/'concurrent/protected',d/'wave/ring')
