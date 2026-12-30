"""Live single-packet speech transfer. No raw, coded or hidden speech in reports."""
import argparse
import csv
import ctypes as c
import json
import os
from pathlib import Path
import time

import numpy as np

from fit import Fabric, need
from score import base, CLASSES
from voice_front import Front, extract, logits

CLOCK = time.perf_counter_ns


class Native:
    # The same binary receiver as recall, plus access to its actual logits.
    def __init__(self, build, weights, m, partition=None, mask=31, bias=None):
        os.environ['SNN_RETAIN']=str(mask)
        if partition is None:
            os.environ.pop('SNN_PARTITION',None)
        else:
            os.environ['SNN_PARTITION']=str(partition.resolve(strict=True))
        self.lib=c.CDLL(str(build/'clock/libshd_cuda.so'))
        def fn(name, args, result=c.c_int):
            f=getattr(self.lib,name)
            f.argtypes,f.restype=args,result
            return f
        p,i,u=c.c_void_p,c.c_int,c.c_uint32
        self.error=fn('shd_error',[],c.c_char_p)
        create=fn('shd_create',[c.c_char_p,i,i,i,i,i,u],p)
        upload=fn('shd_upload',[p,p,p,u,i])
        restore=fn('shd_restore',[p,p,c.c_size_t])
        self.destroy=fn('shd_destroy',[p],None)
        self.feed=fn('study_feed',[p])
        self.infer=fn('shd_infer',[p,i,p,u,p])
        self.answer=fn('study_answer',[])
        self.get=fn('study_logits',[p])
        w=np.fromfile(weights,dtype='<f4')
        need(w.size==m['parameters'],'wrong checkpoint')
        if bias is not None:
            w[m['bias1']]=bias
        self.metric,self.idx=base.Metric(),u(0)
        self.scores=np.empty(CLASSES,dtype=np.float32)
        self.bias=w[m['bias']:m['bias']+CLASSES].copy()
        self.handle=create(b'full-adaptive',base.HIDDEN,base.T,base.NF,CLASSES,1,base.SEED)
        if not self.handle:
            raise RuntimeError(self.error())
        self.check(restore(self.handle,w.ctypes.data,w.size))
        blank=np.zeros((base.T,base.NF),dtype='u1')
        self.check(upload(self.handle,blank.ctypes.data,c.byref(c.c_ubyte(0)),1,1))

    def check(self, code):
        if code:
            raise RuntimeError(code,self.error())

    def __call__(self, packet):
        self.check(self.feed(packet.ctypes.data))
        self.check(self.infer(self.handle,1,c.byref(self.idx),1,c.byref(self.metric)))
        return self.answer()

    def margin(self):
        self.check(self.get(self.scores.ctypes.data))
        v=self.scores+self.bias
        return float(v[1])-float(v[0])

    def close(self):
        self.destroy(self.handle)
        os.environ.pop('SNN_RETAIN',None)
        os.environ.pop('SNN_PARTITION',None)


class Codec:
    """Map independent clips to addresses. Never compare across clips here."""
    def __init__(self, fit, local):
        task=json.loads(fit.read_text())['task']
        keys=sorted(map(int,task['signs']))
        self.first=np.array(keys)
        self.final=self.first if local else np.array([task['away'][str(i)] for i in keys])
        self.reverse=np.array([task['signs'][str(i)]<0 for i in keys])
        self.levels=np.array([task['low'],task['high']],dtype='u1')
        self.onset,self.switch=task['onset'],task['switch']
        self.half=self.switch-self.onset
        need(2*self.half<=self.onset and self.switch+self.half==base.T,
             'unsupported two-phase lengths')

    def early(self,x):
        signs=(x[0]>0).astype('i4')
        row=np.zeros((base.T,base.NF),dtype='u1')
        row[:self.half,self.first]=self.levels[signs]
        row[self.half:2*self.half,self.first]=self.levels[1-signs]
        return row

    def late(self,l,r):
        # Equal components make no contribution on either side.
        pos=r[0]!=l[0]
        sign=((r[0]<l[0])^self.reverse).astype('i4')
        late=np.zeros((2*self.half,base.NF),dtype='u1')
        late[:self.half,self.final]=self.levels[sign]*pos
        late[self.half:,self.final]=self.levels[1-sign]*pos
        return late

    def packet(self,front,branches):
        a,b,c=branches
        row=self.early(front.encode(a))
        row[self.onset:]=self.late(front.encode(b),front.encode(c))
        return row


def direct(front,branches,real):
    x=front.encode(branches[0])
    if not real:
        x=(x>0)
    l=front.encode(branches[1])
    r=front.encode(branches[2])
    encoded=CLOCK()
    if real:
        s=logits(x,l,r)
        return float(s[0,1])-float(s[0,0]), encoded
    return int(((2*x.astype('i4')-1)*np.sign(r-l).astype('i4')).sum()), encoded


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def order_for(model, truth):
    if model=='colocated':
        return [i for i,r in enumerate(truth) if r['condition']=='mix']
    return list(range(len(truth)))


def run_one(f, source, first, build, out, layout, rng):
    panel=source/'trials'/str(f)
    encoders=source/'encoders'/str(f)
    truth=rows(panel/'test.csv')
    raw=np.memmap(panel/'test.u8',dtype='u1',mode='r',shape=(len(truth),base.T,base.NF))
    old=rows(encoders/'compact-test.csv')
    need(len(old)==len(truth) and all(int(r['row'])==j for j,r in enumerate(old)),
         'prior reference order')
    front=Front(encoders/'compact-weights.npz')
    protected=first/'concurrent/protected'
    records={}
    # No training, model selection or state sharing between items.
    for model in rng.permutation(['float','binary','remote','colocated']):
        receiver=None
        if model in ('remote','colocated'):
            nearby=model=='colocated'
            codec=Codec(protected/'fit.json',nearby)
            if nearby:
                # Different trained topology and no regional exchange.
                receiver=Native(build,first/'partitioned/weights.f32le',layout.m,
                                Path('partition.txt'),7,-.5)
            else:
                receiver=Native(build,protected/'weights.f32le',layout.m)
        ids=order_for(model,truth)
        records[model]={}
        try:
            for j in rng.permutation(ids):
                clip=raw[j:j+1]
                start=CLOCK()
                pieces=front.parts(clip)
                if receiver:
                    packet=codec.packet(front,pieces)
                    middle=CLOCK()
                    pred=receiver(packet)
                else:
                    value,middle=direct(front,pieces,model=='float')
                    pred=int(value>0)
                end=CLOCK()
                if receiver:
                    value=receiver.margin()
                need(pred==int(value>0) and np.isfinite(value),'readout disagreement')
                records[model][j]=(pred,value,middle-start,end-start)
        finally:
            if receiver:
                receiver.close()
        print('FINISHED',f,model,len(ids),flush=True)

    with (out/f'part-{f}.csv').open('w',newline='') as stream:
        w=csv.writer(stream)
        for model in sorted(records):
            for j,record in sorted(records[model].items()):
                r=truth[j]
                w.writerow([f,j,r['condition'],r['same_group'],r['target'],model,*record])
    info=dict(fold=f, model_classes_changed=sum(
        records['float'][j][0]!=int(r['pred']) for j,r in enumerate(old)))
    for key in ('remote','colocated'):
        actual=records[key]
        expected=records['binary']
        error=[abs(obs[1]+.5-expected[j][1]) for j,obs in actual.items()]
        info[key]=dict(n=len(error),max_abs=max(error),
                       incorrect_sum=sum(x>=.5 for x in error),
                       incorrect_class=sum(v[0]!=expected[j][0] for j,v in actual.items()))
    print('AGREEMENT',info,flush=True)
    (out/f'fold-{f}.json').write_text(json.dumps(info,indent=2)+'\n')


def run(source,first,build,out,layout,folds):
    out.mkdir(exist_ok=True,parents=True)
    for f in folds:
        rng=np.random.default_rng(np.random.SeedSequence([base.SEED,f]))
        run_one(f,source,first,build,out,layout,rng)
    with (out/'predictions.csv').open('w') as combined:
        combined.write('fold,row,condition,same_group,target,model,pred,score,encode_ns,total_ns\n')
        for f in folds:
            combined.write((out/f'part-{f}.csv').read_text())


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path)
    ap.add_argument('first',type=Path)
    ap.add_argument('build',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--folds',type=int,nargs='+',default=[0,1,2])
    a=ap.parse_args()
    run(a.source,a.first,a.build,a.out,Fabric(Path('connected')),a.folds)
