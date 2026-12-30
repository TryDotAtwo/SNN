# SPDX-License-Identifier: Apache-2.0
"""Single-device execution of an already specified spike graph."""
import ctypes as ct
import json
import math
import time
from pathlib import Path
import numpy as np

MODES=('window','events','resident','green','green_window')
SUMMARY=('setup_ns','to_final_ns','drain_ns','device_bytes','pinned_bytes','green_active',
         'default_min','relaxed_min','split_kind','producer_sms','head_sms','driver_error',
         'recovered_from','producer_blocks_per_sm','head_blocks_per_sm','instrument_bytes','sms')


def catalog(lib):
    out=np.zeros(7+32,dtype=np.int32)
    if lib.stream_info(0,ct.c_void_p(out.ctypes.data),len(out)): return None
    return dict(sms=int(out[0]),limit=int(out[1]),registers=int(out[2]),local_bytes=int(out[3]),
                mapped=int(out[4]),warp_size=int(out[5]),max_threads_per_sm=int(out[6]),
                blocks=out[7:7+out[1]].tolist())


def schedule(hw,w,width,ticks,capacity):
    """CTA packing does not change the ring. Only whole rings may share a CTA."""
    plans=[]
    if not hw or not hw['mapped'] or hw['warp_size']!=32: return None
    for b in range(width,w+1,width):
        if w%b: continue
        if b>hw['limit'] or hw['blocks'][b-1]<1: continue
        count=hw['blocks'][b-1]
        in_flight=w//b*capacity
        waves=math.ceil(in_flight/(count*hw['sms']))
        occupied=min(in_flight,hw['sms'])
        plans.append(dict(cta=b,blocks_per_sm=count,groups=w//b,waves=waves,
            concurrent_sms=occupied,warps_per_sm=count*b,shared_bytes=b*128))
    if not plans: return None
    # First avoid excess waves, then expose parallel SMs. At equal reach
    # prefer more resident warps and use fewer barriers among unrelated groups.
    best=min(plans,key=lambda p:(p['waves'],-p['concurrent_sms'],-p['warps_per_sm'],p['cta']))
    # Exact masks survive chunking. Balance fraction of release barriers
    # against maximum fraction of one window waiting for publication.
    options=np.arange(1,ticks+1)
    loss=np.maximum((ticks+options-1)//options,options-1)
    chunk=int(options[loss.argmin()])
    return dict(candidates=plans,chosen=best,chunk=chunk)


def codec(model,n,t,activity,free):
    """Fixed-point serving model with exact reassociation and explicit range proof."""
    w,b=model
    d,c=w.shape
    if d%32: raise ValueError('incomplete warp')
    upper=float(np.max(np.abs(w.astype('d')).sum(0)+np.abs(b.astype('d'))))
    budget=np.iinfo('int32').max
    scale=min(budget,math.floor((budget-(d+1)/2)/upper)) if upper else budget
    if scale<1: raise OverflowError('fixed point range')
    weights=np.rint(w.T.astype('d')*scale).astype('i')
    bias=np.rint(b.astype('d')*scale).astype('i')
    bound=int(np.max(np.abs(weights.astype('int64')).sum(1)+np.abs(bias.astype('int64'))))
    if bound>budget or t*(bound+scale)>np.iinfo('int64').max: raise OverflowError('charge range')
    # Nibble tables take eight reads per word instead of one per set bit.
    # Include the fourfold expansion and one construction per table entry.
    active=32*float(activity)
    setup=weights.size*4
    projected_saved=(active-8)*n*t*(d//32)*c
    use_lut=projected_saved>setup and weights.nbytes*4<free
    if use_lut:
        selector=(np.arange(16)[:,None]>>np.arange(4))&1
        weights=(weights.reshape(c,d//4,4).astype('int64')@selector.T).astype('i')
    return np.ascontiguousarray(weights),bias,dict(scale=scale,lut=bool(use_lut),bound=bound,
            average_bits=active,estimated_read_saving=projected_saved,table_construction=setup,
            worst_roundoff_per_tick=(d+1)/(2*scale))


def intervals(a):
    out=[]
    for start,end in sorted(a):
        if out and start<=out[-1][1]: out[-1][1]=max(out[-1][1],end)
        else: out.append([int(start),int(end)])
    return out


def intersection(a,b):
    i=j=tot=0
    while i<len(a) and j<len(b):
        tot+=max(0,min(a[i][1],b[j][1])-max(a[i][0],b[j][0]))
        if a[i][1]<=b[j][1]: i+=1
        else: j+=1
    return tot


def stats(rows,target,period):
    n=len(rows)
    due,start,finish,answer=rows.T
    latency=finish-(due if period else start)
    right=(answer==target)
    good=latency<=period if period else np.ones(n,bool)
    if (latency<0).any() or np.any(np.diff(finish)<0): raise ValueError('invalid completion order')
    return dict(n=n,correct=int(right.sum()),period_contract_ns=int(period),
        completed=int((answer>=0).sum()),dropped=int((answer<0).sum()),
        late=int((~good).sum()),useful=int((good&right).sum()),
        first_ns=int(latency[0]),median_ns=float(np.median(latency)),
        p95_ns=float(np.percentile(latency,95)),max_ns=int(latency.max()),
        admission_ns=float((finish-start).mean()),queue_ns=float((start-due).mean()) if period else 0.,
        span_ns=int(finish[-1]),period_ns=float((finish[-1]-finish[0])/(n-1)) if n>1 else int(latency[0]))


class Serving:
    def __init__(self,path):
        self.lib=ct.CDLL(str(Path(path).resolve()))
        self.hw=catalog(self.lib)
        self.lib.run_stream.argtypes=[ct.c_void_p]*6+[ct.c_int]
        self.lib.run_stream.restype=ct.c_int

    def serve(self,x,labels,params,width,model,activity,mode,period,free):
        start=time.perf_counter_ns()
        n,t=x.shape; w=len(params[0]); c=len(model[1])
        depth=min(n,1 if mode in ('window','green_window') else 2)
        plan=schedule(self.hw,w,width,t,depth)
        if not plan or c>32:
            raise ValueError('unsupported native launch')
        cta=plan['chosen']['cta']; groups=plan['chosen']['groups']
        resident=mode in ('resident','green')
        chunk=plan['chunk'] if resident else t
        a,b,enc=codec(model,n,t,activity,free)
        arrays=[np.ascontiguousarray(x,dtype='f'),*params,a,b]
        if not all(z.flags.c_contiguous for z in arrays): raise ValueError('layout')
        ptr=(ct.c_void_p*len(arrays))(*[z.ctypes.data for z in arrays])
        if resident and not period:
            raise ValueError('resident execution requires a finite caller progress horizon')
        cfg=np.array([n,t,w,width,c,MODES.index(mode),cta,chunk,depth,enc['scale'],
                      int(enc['lut']),period,max(1,n*period)],dtype='int64')
        summary=np.zeros(len(SUMMARY),dtype='int64')
        rows=np.zeros((n,4),dtype='int64')
        stages=np.empty((n,groups+1,4),dtype='int64')
        err=ct.create_string_buffer(384)
        prepared=time.perf_counter_ns()
        rc=self.lib.run_stream(cfg.ctypes.data,ptr,summary.ctypes.data,rows.ctypes.data,
                              stages.ctypes.data,err,len(err))
        wall=time.perf_counter_ns()-start
        if rc: raise RuntimeError(err.value.decode(errors='replace'))
        ps=stages[:,:-1].reshape(-1,4); hs=stages[:,-1]
        pg=set(map(int,ps[:,3])); hg=set(map(int,hs[:,3]))
        overlap=intersection(intervals(ps[:,:2].tolist()),intervals(hs[:,:2].tolist()))
        wait=int(hs[:,2].sum())
        s=dict(zip(SUMMARY,map(int,summary)))
        info=dict(method=mode,depth=depth,chunk=chunk,encoding=enc,plan=plan,
           setup_host_ns=prepared-start,wall_ns=wall,mask_bytes_per_record=32*t*w,
           readiness_stores=groups*math.ceil(t/chunk) if resident else 0,
           input_bytes=4*t,output_bytes=4,producer_sms_observed=len(pg),head_sms_observed=len(hg),
           common_sms_observed=len(pg&hg),head_poll_ns=wait,overlap_ns=overlap,
           busy_overlap_lower_bound_ns=max(0,overlap-wait),
           producer_block_median_ns=float(np.median(ps[:,1]-ps[:,0])),
           head_service_median_ns=float(np.median(hs[:,1]-hs[:,0]-hs[:,2])),
           **s,**stats(rows,labels,period))
        return info,rows,stages

def host_trace(x,labels,period,predict):
    """FIFO, no discarded responses, arrival to observed result including backlog."""
    rows=np.zeros((len(x),4),dtype='int64')
    origin=time.perf_counter_ns()
    for i,row in enumerate(x):
        due=period*i
        while time.perf_counter_ns()-origin<due: pass
        start=time.perf_counter_ns()-origin
        value=predict(row,i)
        rows[i]=[due,start,time.perf_counter_ns()-origin,int(value)]
    return stats(rows,labels,period),rows


def fallback(x,labels,params,width,model,activity,period):
    from engine import reference
    w,b,enc=codec(model,len(x),x.shape[1],activity,0)
    def predict(row,i):
        words=reference(row[None,:,None],params,width)
        spikes=np.unpackbits(words.view('u1'),bitorder='little').reshape(len(row),-1)
        currents=spikes.astype('int64')@w.T+b
        v=np.zeros(len(b),'int64'); counts=np.zeros_like(v)
        for z in currents:
            v+=z
            fired=v>=enc['scale']
            counts+=fired; v-=fired*enc['scale']
        return counts.argmax()
    stats_,rows=host_trace(x,labels,period,predict)
    stats_.update(method='logical reference',encoding=enc)
    return stats_,rows,None
