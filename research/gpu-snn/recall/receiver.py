"""Full software path from already mixed, digitized microphone windows to answer.

Preparation of the simulated scenes, disk IO, answer comparison and inspection
of device memory happen outside the timer. No waveforms leave this process.
"""
from pathlib import Path
import argparse
import csv
import ctypes as c
import os
import time
import numpy as np
import torch
from compact import Compact, transform, profile
from evaluate import base, HIDDEN, SEED
from frontend import sources, encode
from paired import load,write


class Receiver:
    def __init__(self,build,d,model,shape):
        if model=='blocks':
            os.environ['SNN_PARTITION']=str((shape/'partition.txt').resolve(strict=True))
        else:
            os.environ.pop('SNN_PARTITION',None)
        os.environ['SNN_RETAIN']='31'
        self.driver=c.CDLL('libcuda.so.1')
        self.lib=c.CDLL(str(build/'clock/libshd_cuda.so'))
        def fn(name,args,ret=c.c_int):
            f=getattr(self.lib,name)
            f.argtypes,f.restype=args,ret
            return f
        p,i,u=c.c_void_p,c.c_int,c.c_uint32
        self.error=fn('shd_error',[],c.c_char_p)
        create=fn('shd_create',[c.c_char_p,i,i,i,i,i,u],p)
        upload=fn('shd_upload',[p,p,p,u,i])
        restore=fn('shd_restore',[p,p,c.c_size_t])
        self.feed=fn('study_feed',[p])
        self.infer=fn('shd_infer',[p,i,p,u,p])
        self.answer=fn('study_answer',[])
        self.destroy=fn('shd_destroy',[p],None)
        self.metric,self.idx=base.Metric(),u(0)
        w=np.fromfile(d/model/'weights.f32le',dtype='<f4')
        self.h=create(b'full-adaptive',HIDDEN,100,140,2,1,SEED)
        if not self.h:
            raise RuntimeError(self.error())
        self.check(restore(self.h,w.ctypes.data,w.size))
        blank=np.zeros((100,140),dtype='u1')
        self.check(upload(self.h,blank.ctypes.data,c.byref(c.c_ubyte(0)),1,1))

    def check(self,code):
        if code: raise RuntimeError(self.error())

    def free_bytes(self):
        free,total=c.c_size_t(),c.c_size_t()
        status=self.driver.cuMemGetInfo_v2(c.byref(free),c.byref(total))
        if status!=0: raise RuntimeError(status)
        return free.value

    def __call__(self,row):
        self.check(self.feed(row.ctypes.data))
        self.check(self.infer(self.h,1,c.byref(self.idx),1,c.byref(self.metric)))
        return self.answer()

    def close(self):
        before=self.free_bytes()
        self.destroy(self.h)
        return self.free_bytes()-before


def compact(d):
    net=Compact()
    with np.load(d/'compact-weights.npz') as w:
        net.load_state_dict({k:torch.from_numpy(v) for k,v in w.items()})
    return net.eval()


@torch.no_grad()
def run(root,build,out):
    output=[]
    summary=[]
    rng=np.random.default_rng(SEED)
    for f in range(3):
        d=root/'trials'/str(f)
        truth=load(d/'test.csv')
        order=np.array([i for i,x in enumerate(truth) if x['condition']=='mix'])
        raw=np.memmap(d/'test.u8',dtype='u1',mode='r').reshape(-1,100,140)
        prepare=sources(root,f)
        # Serial measurement avoids simultaneous serving by two implementations.
        for name in rng.permutation(['profile','compact','joint','blocks']):
            saved=load(d/(name+'-test.csv'))
            gpu=name in ('joint','blocks')
            if gpu: receive=Receiver(build,d,name,root)
            else:
                network=compact(d) if name=='compact' else profile
                def receive(row):
                    return int(network(transform(row[None]))[0].argmax())
            times=[]
            prep=[]
            differences=correct=0
            for i in rng.permutation(order):
                mics=prepare.waveforms(int(i))
                start=time.perf_counter_ns()
                x=encode(mics)
                middle=time.perf_counter_ns()
                answer=receive(x)
                end=time.perf_counter_ns()
                matched=np.array_equal(x,raw[i])
                identical=answer==int(saved[i]['pred'])
                differences+=int(not matched)
                if matched and not identical: raise ValueError('receiver mismatch')
                correct+=answer==int(truth[i]['target'])
                times.append(end-start)
                prep.append(middle-start)
                output.append(dict(fold=f,model=name,row=int(i),total_ns=end-start,
                                   encoder_ns=middle-start,same_packet=int(matched),
                                   same_prediction=int(identical),pred=int(answer)))
            released=receive.close() if gpu else ''
            summary.append(dict(fold=f,model=name,n=len(times),correct=correct,
                                packet_changes=differences,device_delta_bytes=released,
                                checkpoint_bytes=(d/name/'weights.f32le').stat().st_size if gpu else
                                    (sum(v.numel()*v.element_size() for v in network.state_dict().values())
                                     if name=='compact' else 0),
                                p50_us=float(np.median(times)/1000),p95_us=float(np.percentile(times,95)/1000)))
            print('LIVE',summary[-1],flush=True)
    out.mkdir(exist_ok=True,parents=True)
    write(out/'receive.csv',output)
    write(out/'allocations.csv',summary)
    for name in ['profile','compact','joint','blocks']:
        rows=[r for r in output if r['model']==name]
        print('RECEIVER',name,len(rows),sum(1-r['same_packet'] for r in rows),
              sum(1-r['same_prediction'] for r in rows),
              *[np.percentile([r[k] for r in rows],q)/1000 for k in ['encoder_ns','total_ns']
                for q in (50,95)],flush=True)
    print('RECEIVER_READY')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('build',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--root',type=Path,default=Path('.'))
    a=p.parse_args()
    torch.set_num_threads(1)
    run(a.root.resolve(),a.build.resolve(),a.out)
