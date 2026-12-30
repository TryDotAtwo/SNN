# SPDX-License-Identifier: Apache-2.0
"""Fit a shared recurrent spiking network and apply its return bus causally."""
import time
from pathlib import Path
import numpy as np
from readouts import linear,score


def packet_plan(ticks,series,words,classes,period=None):
    """An explicit contract wins. Otherwise balance traffic and sampling delay."""
    if not 1<=ticks or not 1<=words: raise ValueError('invalid clock or bus')
    if period is not None:
        if not 1<=period<=ticks: raise ValueError('period outside clock')
        return int(period),dict(contract=True)
    if ticks<3: return 1,dict(contract=False,rare_possible=False)
    # A bounded scale of input variation in ticks. Use records only from training.
    f=series.astype('d')
    f-=f.mean(1,keepdims=True)
    energy=np.square(f).mean()
    difference=np.square(np.diff(f,axis=1)).mean()
    horizon=min(ticks,max(1.,np.sqrt(energy/difference))) if difference else ticks
    # Refuse to call every-tick or a reply after the last tick "rare feedback".
    candidates=np.arange(2,ticks,dtype=np.int64)
    # Compare physical packed counter writes and return bits with full masks.
    bits=np.ceil(np.log2(candidates*32+1)).astype(np.int64)
    up=((words*bits+31)//32)*4
    down=((classes+31)//32)*4
    packets=(ticks+candidates-1)//candidates
    traffic=(packets*up+(packets-1)*down)/(ticks*words*4)
    delay=(candidates-1)/horizon
    regret=np.maximum(traffic,delay)
    winner=int(np.lexsort((candidates,traffic,regret))[0])
    return int(candidates[winner]),dict(contract=False,rare_possible=True,
        variation_ticks=horizon,legal=len(candidates),traffic_ratio=float(traffic[winner]),
        normalized_wait=float(delay[winner]),ideal_packed=True)


def build_controller(m,labels,n,period,ticks,gain):
    # Each publication is one population count per warp and plane. Keep the
    # separate spatial channels. Do not condition on a test label.
    y=np.eye(int(labels[:n].max())+1)[labels[:n]]
    f=m[:n].reshape(n,-1,8,32)
    x=f.mean(3,dtype='d').reshape(n,-1)
    (w,b),stats=linear(x,y)
    # A return is a spike, not a class potential. Give each target at most
    # the magnitude of one local return, even for simultaneous output spikes.
    tensor=f[:,:,:4,:].transpose(0,1,3,2).reshape(n,-1).astype('d')
    contrast=y.T@tensor/y.sum(0)[:,None]-tensor.mean(0)
    norm=np.abs(contrast).sum(0,keepdims=True)
    proj=np.divide(contrast*gain,norm,out=np.zeros_like(contrast),where=norm>0)
    slots=(ticks+period-1)//period
    return (np.ascontiguousarray(w.T,'f'),np.asarray(b,'f'),np.asarray(proj,'f'),
            np.float32(np.exp(-1/slots))),stats


def cpu_loop(x,params,model,width,period,mode,replay):
    a,drive,lim,leak,gains=params
    w=len(a); n,t=x.shape
    read,bias,proj,ret=model
    c=len(bias); slots=(t+period-1)//period
    a=a.reshape(w,8,4,2,2,2).transpose(0,4,1,3,2,5).reshape(w,16,16).astype('f')
    drive,lim,leak=[p.reshape(w,32,4) for p in (drive,lim,leak)]
    v=u=tensor=scalar=np.zeros((n,w,32,4),'f')
    prev=np.zeros((n,c),np.uint8); voltage=np.zeros((n,c),'f')
    trace=np.zeros((n,slots,c),np.uint8); sent=np.zeros((n,slots,8*w),np.uint32)
    for s in range(slots):
        message=replay[np.arange(n)%len(replay),s-1] if mode==2 and s>0 else prev
        extra=np.zeros((n,w*128),'f')
        if mode in (1,2):
            for j in range(c): extra+=message[:,j,None]*proj[j]
        start=s*period; end=min(t,start+period)
        for k in range(start,end):
            b=tensor.reshape(n,w,8,4,2,2).transpose(0,1,4,3,5,2).reshape(n,w,16,8)
            z=(a@b).reshape(n,w,2,8,4,2).transpose(0,1,3,4,2,5).reshape(n,w,32,4)
            peer=np.roll(tensor.reshape(n,w//width,width,32,4),1,axis=2)
            peer=np.roll(peer,-1,axis=3).reshape(tensor.shape)
            u=leak*u+gains[1]*tensor+gains[2]*peer
            v=leak*v+z+gains[0]*scalar+drive*x[:,k,None,None,None]
            if k==start: v+=extra.reshape(v.shape)
            scalar=(u>=lim).astype('f'); tensor=(v>=lim).astype('f')
            u[scalar!=0]=0; v[tensor!=0]=0
            sent[:,s]+=np.concatenate((tensor,scalar),axis=3).sum(2,dtype='uint32').reshape(n,-1)
        current=np.broadcast_to(bias,(n,c)).copy()
        for j in range(w*8):
            current+=read[:,j]*(sent[:,s,j,None].astype('f')/np.float32(32*(end-start)))
        voltage=ret*voltage+current
        if mode!=3 and c>1:
            voltage-=(prev.sum(1,keepdims=True,dtype='f')-prev)/(c-1)
        prev=(voltage>=1).astype(np.uint8)
        voltage-=prev; trace[:,s]=prev
    return trace,sent,trace.sum(1).argmax(1)


def program(xp):
    path=Path(__file__).parent
    src=(path/'controller.cu').read_text().replace('#include "tile.cuh"',(path/'tile.cuh').read_text())
    return xp.RawKernel(src,'controller',options=('--fmad=false',))


def compare(x,labels,n,net,width,m,seed,save,period=None,strict=False):
    start=time.perf_counter()
    t=x.shape[1]; w=net.w; d=8*w
    classes=int(labels[:n].max())+1
    p,plan=packet_plan(t,x[:n],d,classes,period)
    slots=(t+p-1)//p
    model,fit=build_controller(m,labels,n,p,t,float(net.params[-1][0]))
    read,bias,proj,ret=model
    report=dict(period=p,plan=plan,slots=slots,fit=fit,fit_s=time.perf_counter()-start,
        shared_counter_bytes=d*4*slots,logical_return_bits=(slots-1)*classes,
        workspace_per_record=slots*(d*4+classes)+4,models={})
    gpu=False
    begin=time.perf_counter()
    if net.kernel is not None and classes<=32*w:
        cp=net.cp
        kernel=program(cp); kernel.compile()
        from cupy_backends.cuda.api import driver
        shared=(w*32+d+classes*2)*4
        if w*32<=kernel.max_threads_per_block:
            blocks=driver.occupancyMaxActiveBlocksPerMultiprocessor(kernel.kernel.ptr,w*32,shared)
            report.update(occupancy=blocks,attributes=kernel.attributes,shared_bytes=shared)
            gpu=blocks>0
    if not gpu and strict: raise RuntimeError('controller domain exceeds device resources')
    if gpu:
        args=tuple(cp.asarray(a) for a in (x,*net.params,read,bias,proj))
        trace=cp.empty((len(x),slots,classes),'u1')
        sent=cp.empty((len(x),slots,d),'u4')
        answer=cp.empty(len(x),'i')
        cp.cuda.Stream.null.synchronize()
    report['setup_s']=time.perf_counter()-begin
    replay=np.zeros((1,slots,classes),'u1')
    baseline=None
    for name,mode in [('open',0),('loop',1),('replay',2),('no_lateral',3)]:
        tic=time.perf_counter()
        if gpu:
            other=cp.asarray(replay)
            kernel((len(x),),(32*w,),(*args,other,trace,sent,answer,
                 *map(np.int32,(t,width,p,classes)),ret,np.int32(mode),np.int32(len(replay))),
                 shared_mem=shared)
            ans=answer.get()
            wall=time.perf_counter()-tic
            tr=trace.get(); bus=sent.get()
            # One actual trajectory separates wrong fragment order, a feedback
            # delay error, a class tie and an accidental current leak.
            if mode in (0,1):
                ref=cpu_loop(x[:1],net.params,model,width,p,mode,replay)
                if not all(np.array_equal(a[:1],b) for a,b in zip((tr,bus,ans),ref)):
                    raise ValueError(('controller mismatch',width,name))
        else:
            tr,bus,ans=cpu_loop(x,net.params,model,width,p,mode,replay)
            wall=time.perf_counter()-tic
        counts=tr.sum(1)
        stat=score(labels[n:],counts[n:]/slots)
        if not np.array_equal(ans[n:],stat['pred']): raise ValueError('vote decoding')
        if mode==0: baseline=bus[n:].copy()
        if mode==1:
            # A prior training response, permuted independently of the test labels.
            replay=tr[np.random.default_rng(seed).permutation(n)].copy()
        stat.update(batch_s=wall,output_rate=float(tr[n:].mean()),
             silent=int((counts[n:].sum(1)==0).sum()),
             changed_windows=int(np.any(bus[n:]!=baseline,axis=(1,2)).sum()),
             changed_messages=int(np.any(bus[n:]!=baseline,axis=2).sum()),
             first_slot_changes=int(np.any(bus[n:,0]!=baseline[:,0],axis=1).sum()))
        if stat['first_slot_changes']: raise ValueError('noncausal return')
        report['models'][name]=stat
    np.savez(save,read=read,bias=bias,proj=proj,ret=ret,period=p)
    report.update(gpu=gpu,total_s=time.perf_counter()-start)
    return report
