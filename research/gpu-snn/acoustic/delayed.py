"""Delayed auditory cue, balanced factorial trial generator.

The cue and speech are separate packets in time. No room or STFT tail
crosses the blank interval. The trial unit is a complete four-row block.
"""
import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path
import struct
import time

import numpy as np
from scipy.signal import fftconvolve

from scenes import (N,T,F,H,B,NF,read_speech,bbc,surrey,geometry,messages,
                    clean_pair,noisy,digits,labels,obtain)

BIN=T//10
START=2*BIN
SUFFIX=(T-START)*H


def pilot(h,noise,seed):
    # Linear frequency sweep from DC to Nyquist in one readout bin.
    samples=BIN*H
    t=np.arange(samples,dtype='d')
    chirp=np.sin(np.pi*t**2/(2*samples))
    chirp=(chirp/np.sqrt(np.mean(chirp**2))).astype('f')
    pair=fftconvolve(chirp[None,:,None],h[::2],axes=1)[:,:samples,:]
    if noise:
        n=np.random.default_rng(seed).standard_normal((samples,2)).astype('f')
        pair+=n[None]*np.sqrt(np.mean(pair**2)/np.mean(n**2))
    x=np.zeros((N,2),dtype='f')
    out=[]
    for wave in pair:
        x[:samples]=wave
        out.append(messages(x)[:BIN])
    return np.stack(out)


def assignments(voices,reps,full):
    pairs=list(combinations(voices,2))
    if not full:
        # Orthogonal binary factors, each balanced exactly even where
        # the number of blocks is 2 modulo 4.
        rng=np.random.default_rng([*voices,min(reps),3])
        codes=iter(rng.permutation(len(pairs)*len(reps)*5)%4)
    for a,b in pairs:
        for rep in reps:
            if full:
                pairs_ij=enumerate(digits(a,b,rep))
            else:
                pairs_ij=np.random.default_rng([a,b,rep,4]).permutation(10).reshape(5,2)
            for i,j in pairs_ij:
                v=0 if full else int(next(codes))
                flags=(v%2)^(v//2),v%2
                yield a,b,rep,int(i),int(j),flags


def make(folder,name,voices,reps,waves,rooms,count):
    mem=np.memmap(folder/(name+'.u8'),mode='w+',dtype='u1',shape=(count,T,NF))
    full=name=='test'
    total,cut,clipped,ok=0,0,0,0
    with (folder/(name+'.csv')).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('row a b rep anchor room cross noise cue flip left right target other len_a len_b cue_est'.split())
        for a,b,r,i,j,(c0,n0) in assignments(voices,reps,full):
            x,y=waves[a,i,r],waves[b,j,r]
            for room in (rooms if full else ['bbc']):
                h=rooms[room]
                for cross in (0,1) if full else (c0,):
                    clean=clean_pair(x,y,h,cross)
                    for noise in (0,1) if full else (n0,):
                        signal=noisy(clean,max(len(x),len(y)),[a,b,r,i,2]) if noise else clean
                        early=pilot(h,noise,[a,b,r,i,5])
                        late=np.stack([messages(z)[:T-START] for z in signal])
                        # Causal side estimate from the transmitted energy bands.
                        e=early.reshape(2,BIN,B,5,2)[:,:,:,0,:].astype('i8')
                        side=(e*e).sum(axis=(1,2)).argmax(1)
                        for cue in [0,1]:
                            for flip in [0,1]:
                                left,right=(i,j) if flip==0 else (j,i)
                                target,other=(left,right) if cue==0 else (right,left)
                                w.writerow([total,a,b,r,i,room,cross,noise,cue,flip,left,right,
                                            target,other,len(x),len(y),side[cue]])
                                mem[total,:BIN]=early[cue]
                                mem[total,BIN:START]=0
                                mem[total,START:]=late[flip]
                                ok+=int(cue==side[cue])
                                cut+=int(max(len(x),len(y))>SUFFIX)
                                clipped+=np.count_nonzero(mem[total]==255)
                                total+=1
    assert total==count
    mem.flush()
    return dict(rows=total,cue_correct=ok,saturated=int(clipped),truncated_dry=cut,
                sha256=hashlib.sha256(mem).hexdigest())


def generate(folder,fold,waves,rooms):
    folder.mkdir(exist_ok=True,parents=True)
    held=[fold*2,fold*2+1]
    opened=sorted(set(range(6))-set(held))
    meta=dict(test_voices=held,geometry={k:geometry(h) for k,h in rooms.items()})
    for split,voices,reps,n in [('train',opened,range(5,50),5400),('valid',opened,range(5),600),
                               ('test',held,range(50),16000)]:
        meta[split]=make(folder,split,voices,reps,waves,rooms,n)
        y=labels(folder,split).reshape(-1,4)
        assert np.array_equal(y[:,0],y[:,3]) and np.array_equal(y[:,1],y[:,2])
        assert (y[:,0]!=y[:,1]).all() and np.unique(np.bincount(y.flatten())).size==1
        print('BLOCKS',fold,split,meta[split],flush=True)
    y,z=labels(folder,'train'),labels(folder,'valid')
    with (folder/'train.bin').open('wb') as out:
        out.write(struct.pack('<8sIIII',b'SHDBIN01',len(y)+len(z),T,NF,10))
        np.concatenate([y,z]).tofile(out)
        for key in ('train','valid'):
            np.memmap(folder/(key+'.u8'),mode='r',dtype='u1').tofile(out)
    (folder/'valid.ids').write_text(''.join(f'{j}\n' for j in range(len(y),len(y)+len(z))))
    (folder/'data.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--folds',nargs='+',type=int,default=[0,1,2])
    opt=p.parse_args()
    obtain(opt.data)
    waves=read_speech(opt.data)
    rooms={'bbc':bbc(opt.data),'surrey':surrey(opt.data)}
    for f in opt.folds:
        generate(opt.out/str(f),f,waves,rooms)
