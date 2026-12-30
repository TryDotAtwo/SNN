"""Lossless per-ear wire codec and round-trip accounting. No packet persistence."""
import argparse
import csv
from pathlib import Path

import numpy as np


def packed_size(bands):
    if bands<=0:
        raise ValueError('expected positive band count')
    return (26*bands+7)//8


def eligible(x):
    if x.dtype!=np.uint8 or x.ndim<1 or not x.shape[-1] or x.shape[-1]%5:
        raise ValueError('expected five bytes per band')
    b=x.shape[-1]//5
    g=x.reshape(*x.shape[:-1],b,5)
    bad=((g[...,1]!=0)&(g[...,2]!=0))|((g[...,3]!=0)&(g[...,4]!=0))
    return ~bad.any(axis=-1) & (packed_size(b)<x.shape[-1])


def _encode(x):
    b=x.shape[-1]//5
    g=x.reshape(*x.shape[:-1],b,5)
    r=g[...,1].astype(np.int16)-g[...,2]+255
    i=g[...,3].astype(np.int16)-g[...,4]+255
    def bits(value,width):
        shifts=np.arange(width-1,-1,-1,dtype=np.uint16)
        return ((value.astype(np.uint16)[...,None]>>shifts)&1).astype(np.uint8)
    fields=np.concatenate((bits(g[...,0],8),bits(r,9),bits(i,9)),axis=-1)
    return np.packbits(fields.reshape(*x.shape[:-1],26*b),axis=-1,bitorder='big')


def pack(frame):
    """One microphone, one frame. Length signals compressed vs literal."""
    x=np.asarray(frame)
    if x.ndim!=1:
        raise ValueError('expected a single ear frame')
    return _encode(x) if eligible(x) else x.copy()


def unpack(packets,bands):
    """Decode one packet or a batch of packets of the same length."""
    p=np.asarray(packets)
    if p.dtype!=np.uint8 or p.ndim<1:
        raise ValueError('expected uint8 packets')
    width=packed_size(bands)
    if p.shape[-1]==5*bands:
        return np.ascontiguousarray(p)
    if p.shape[-1]!=width or width>=5*bands:
        raise ValueError('invalid packet width')
    stream=np.unpackbits(p,axis=-1,bitorder='big')
    if np.any(stream[...,26*bands:]):
        raise ValueError('nonzero frame padding')
    fields=stream[...,:26*bands].reshape(*p.shape[:-1],bands,26)
    def integer(bits):
        shifts=np.arange(bits.shape[-1]-1,-1,-1,dtype=np.uint16)
        return np.sum(bits.astype(np.uint16)<<shifts,axis=-1,dtype=np.uint16)
    energy=integer(fields[...,:8])
    real=integer(fields[...,8:17]).astype(np.int16)-255
    imag=integer(fields[...,17:26]).astype(np.int16)-255
    if np.any(real>255) or np.any(imag>255):
        raise ValueError('reserved signed-difference code')
    g=np.empty((*p.shape[:-1],bands,5),dtype=np.uint8)
    g[...,0]=energy
    g[...,1]=np.maximum(real,0)
    g[...,2]=np.maximum(-real,0)
    g[...,3]=np.maximum(imag,0)
    g[...,4]=np.maximum(-imag,0)
    return g.reshape(*p.shape[:-1],5*bands)


def measure(path,ticks=100,bands=14):
    channels=2*5*bands
    rows,rem=divmod(path.stat().st_size,ticks*channels)
    if rem or not rows:
        raise ValueError('incomplete scene set')
    data=np.memmap(path,dtype='u1',mode='r',shape=(rows*ticks,channels))
    for ear in range(2):
        sent=literal=0
        # Each choice depends only on a single packet. Batch packing merely
        # bounds temporary storage and keeps measurements off the disk.
        for begin in range(0,len(data),8192):
            x=data[begin:begin+8192,ear::2]
            mask=eligible(x)
            y=np.empty_like(x)
            for selected in (True,False):
                pick=mask==selected
                if not pick.any():
                    continue
                raw=x[pick]
                encoded=_encode(raw) if selected else raw
                sent+=encoded.nbytes
                if not selected:
                    literal+=len(raw)
                y[pick]=unpack(encoded,bands)
            if not np.array_equal(x,y):
                raise ValueError(f'{path}: wire mismatch at offset {begin}, ear {ear}')
        yield dict(ear=ear,frames=len(data),original_bytes=data.nbytes//2,
                   wire_bytes=sent,fallback_frames=literal)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('studies',nargs='+',type=Path)
    p.add_argument('--out',required=True,type=Path)
    opt=p.parse_args()
    records=[]
    for study in opt.studies:
        for fold in range(3):
            for split in ('train','valid','test'):
                path=study/str(fold)/(split+'.u8')
                for counts in measure(path):
                    records.append(dict(study=study.name,fold=fold,split=split,**counts))
            print('EXACT',study.name,fold,flush=True)
    with opt.out.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
