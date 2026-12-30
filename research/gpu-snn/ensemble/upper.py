# SPDX-License-Identifier: Apache-2.0
"""Streaming least squares and a causal soft-reset spiking classifier."""
import time
import numpy as np
from readouts import score


def host(a):
    return a.get() if hasattr(a,'get') else a


def chunks(records,xp,packed):
    n,t=records.shape[:2]
    d=int(np.prod(records.shape[2:]))*(32 if packed else 1)
    if xp is np:
        import os
        available=os.sysconf('SC_AVPHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')
    else:
        pool=xp.get_default_memory_pool()
        available=xp.cuda.runtime.memGetInfo()[0]+pool.free_bytes()
    # Account for old block, packed expansion, float conversion, cumsum,
    # normalization, contiguous transpose and contraction workspace.
    count=max(1,min(n,(available-8*d*d)//max(1,t*d*(4+4+4+4+4+4+4))))
    for left in range(0,n,count):
        right=min(n,left+count)
        f=xp.asarray(records[left:right])
        if packed:
            f=((f[...,None]>>xp.arange(32,dtype='uint32'))&1).reshape(right-left,t,d)
        yield left,right,f.astype('f',copy=False)


def means(words,xp):
    blocks=[]
    for a,b,x in chunks(words,xp,True):
        blocks.append(host(x.sum(axis=1,dtype='f'))/x.shape[1])
    return np.vstack(blocks)


def fit_prefix(records,y,alpha,xp,packed):
    # Minimize mean-over-ticks squared error plus the same matrix penalty
    # as in the final-mean fit. Never use other prefixes as independent folds.
    n,t=records.shape[:2]
    d=int(np.prod(records.shape[2:]))*(32 if packed else 1)
    g=np.zeros((d,d),'d'); xy=np.zeros((d,y.shape[1]),'d')
    total=np.zeros(d,'d')
    for a,b,x in chunks(records,xp,packed):
        prefixes=xp.cumsum(x,axis=1,dtype='f')
        prefixes/=xp.arange(1,t+1,dtype='f')[None,:,None]
        f=prefixes.reshape(-1,d)
        # Products in FP32, block totals and solution in FP64.
        g+=host(f.T@f)/float(t)
        avg=host(prefixes.mean(axis=1,dtype='d'))
        total+=avg.sum(axis=0)
        xy+=avg.T@y[a:b]
        del prefixes,f,x
    m=total/n; ym=y.mean(0)
    if alpha is None:
        w=np.zeros((d,len(ym)))
    else:
        g-=n*np.outer(m,m)
        xy-=np.outer(total,ym)
        # Remove round-off negatives of the centered Gram matrix.
        s,u=np.linalg.eigh(g)
        w=u@((u.T@xy)/(np.maximum(s,0)+alpha)[:,None])
    return w,ym-m@w


def class_spikes(currents):
    n,t,c=currents.shape
    v=np.zeros((n,c),'f')
    count=np.zeros((n,c),dtype=np.int32)
    first=np.full((n,c),t,dtype=np.int32)
    for j in range(t):
        v+=currents[:,j]
        fired=v>=1
        first=np.where(fired & (count==0),j,first)
        count+=fired
        v-=fired
    return count,first


def temporal(records,labels,n,alpha,xp,packed=True):
    classes=int(labels[:n].max())+1
    y=np.eye(classes)[labels[:n]]
    start=time.perf_counter()
    w,b=fit_prefix(records[:n],y,alpha,xp,packed)
    fit=time.perf_counter()-start
    start=time.perf_counter()
    ww=xp.asarray(w,dtype='f')
    bb=xp.asarray(b,dtype='f')
    out=[[],[],[],[]]
    for left,right,x in chunks(records[n:],xp,packed):
        h=host(x.reshape(-1,len(w))@ww+bb).reshape(len(x),x.shape[1],classes)
        count,first=class_spikes(h)
        reverse,_=class_spikes(h[:,::-1])
        for group,a in zip(out,[h.mean(1),count,-first,reverse]):
            group.append(a)
    elapsed=time.perf_counter()-start
    t=records.shape[1]
    avg,count,first,reverse=map(np.vstack,out)
    target=labels[n:]
    return (w.astype('f'),b.astype('f')),dict(
        fit_s=fit,replay_s=elapsed,trainable=w.size+b.size,bytes=int((w.size+b.size)*4),
        analog=score(target,avg),spike=score(target,count/t),first=score(target,first/t),
        reversed_current=score(target,reverse/t),
        mean_output_rate=float(count.mean()/t),silent=int((count.sum(1)==0).sum()),
        changed_by_order=int((count.argmax(1)!=reverse.argmax(1)).sum()),
        changed_by_threshold=int((avg.argmax(1)!=count.argmax(1)).sum()))
