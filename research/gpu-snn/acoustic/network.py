"""Train joint vs projected. Evaluate packet-preserving clocked dynamics."""
import argparse
import ctypes as c
import csv
from pathlib import Path
import os
import subprocess
import sys
import time
import numpy as np

from scenes import NF, T, labels

HIDDEN = 1059840
EPOCHS = 12
BATCH = 16
CLASSES = 10
SEED = 1


def train(build, d, arm):
    path = d/arm
    if not (path/'complete').is_file():
        opts = dict(os.environ, SNN_OUTPUT_CLASSES=str(CLASSES),
                    SNN_VALID_IDS=str(d/'valid.ids'), STUDY_TRAIN_ARM=arm)
        assert 'SNN_RETAIN' not in opts and 'STUDY_SPLIT' not in opts
        print('TRAIN',d.name,arm,flush=True)
        with (d/(arm+'.log')).open('w') as log:
            subprocess.run(list(map(str,[build/'async/shd_train_full','--model','full-adaptive',
                '--seed', SEED,'--hidden',HIDDEN,'--train','train.bin','--batch',BATCH,
                '--lr','0.0003','--epochs',EPOCHS,'--out',arm])), env=opts,
                cwd=d,stdout=log,stderr=subprocess.STDOUT,check=True)
    summary = dict(line.split('=',1) for line in (path/'summary.txt').read_text().splitlines())
    assert [int(summary[k]) for k in ('train_samples','validation_samples','epochs','seed','batch','classes')] == [5400,600,EPOCHS,SEED,BATCH,CLASSES]
    line, = [x.split(',') for x in (d/(arm+'.log')).read_text().splitlines() if x.startswith('PROJECT,')]
    count, removed, nw, stride, first, bias, reverse = map(int, line[2:])
    assert line[1] == arm and count == nw*(bias-first+stride-reverse)
    weights = np.fromfile(path/'weights.f32le',dtype='<f4')
    assert len(weights) == int(summary['parameters']) and np.isfinite(weights).all()
    slabs = weights[:nw*stride].reshape(nw,stride)
    live = [int(np.count_nonzero(slabs[:,s:t])) for s,t in [(first,bias),(reverse,stride)]]
    if arm == 'cut':
        assert removed == count and not any(live)
    else:
        assert removed == 0 and all(live)
    print('CHOSEN', d.name, arm, summary['best_epoch'],summary['best_validation_accuracy'],
          summary['training_seconds'],count,live,flush=True)
    (path/'complete').touch()


class Metric(c.Structure):
    _fields_ = [('loss',c.c_double),('acc',c.c_double),('sec',c.c_double),
                ('n',c.c_uint32),('updates',c.c_uint32)]


def scores(build, d, model, mask, split='test', collect=False, *, frames=None, counts=None, export_graph=True):
    lib = c.CDLL(str(build/'clock/libshd_cuda.so'))
    def fn(name, types, ret=c.c_int):
        f = getattr(lib,name)
        f.argtypes, f.restype = types, ret
        return f
    p, i, u = c.c_void_p,c.c_int,c.c_uint32
    error = fn('shd_error',[],c.c_char_p)
    create = fn('shd_create',[c.c_char_p,i,i,i,i,i,u],p)
    upload = fn('shd_upload',[p,p,p,u,i])
    restore = fn('shd_restore',[p,p,c.c_size_t])
    feed = fn('study_feed',[p])
    infer = fn('shd_infer',[p,i,p,u,p])
    answer = fn('study_answer',[])
    read = fn('study_logits',[p])
    graph = fn('study_graph',[p],None)
    destroy = fn('shd_destroy',[p],None)
    width = fn('study_width',[])()
    start = fn('study_offset',[])()
    feat = fn('study_features',[p])
    raw = fn('study_counts',[p])

    os.environ['SNN_RETAIN'] = str(mask)
    assert not os.getenv('STUDY_TRAIN_ARM') and not os.getenv('STUDY_SPLIT')
    w = np.fromfile(d/model/'weights.f32le',dtype='<f4')
    off = start+width*CLASSES
    bias = w[off:off+CLASSES]
    def check(code):
        if code:
            raise RuntimeError(code,error())

    h = create(b'full-adaptive',HIDDEN,T,NF,CLASSES,1,SEED)
    if not h:
        raise RuntimeError(error())
    try:
        check(restore(h,w.ctypes.data,w.size))
        y = labels(d,split)
        rows = np.memmap(d/(split+'.u8'),dtype='u1',mode='r',shape=(len(y),T,NF))
        if frames is not None:
            assert frames.shape == rows.shape and frames.dtype == rows.dtype and frames.flags.c_contiguous
            rows = frames
        if counts is not None:
            assert counts.shape == (len(y),width) and counts.dtype == np.uint32 and counts.flags.c_contiguous
        dummy, row, m = c.c_ubyte(0), u(0), Metric()
        check(upload(h,rows.ctypes.data,c.byref(dummy),1,1))
        yhat = np.empty((len(y),CLASSES),dtype='f')
        ns = np.empty(len(y),dtype=np.int64)
        features = np.empty((len(y),width),dtype='f') if collect else None
        # Each call starts from rest. Reorder differently from paired storage.
        for j in np.random.default_rng(SEED).permutation(len(y)):
            src = rows[j].ctypes.data
            then = time.perf_counter_ns()
            check(feed(src))
            check(infer(h,1,c.byref(row),1,c.byref(m)))
            a = answer()
            ns[j] = time.perf_counter_ns()-then
            check(read(yhat[j].ctypes.data))
            yhat[j] += bias
            if a != int(yhat[j].argmax()) or m.n != 1:
                raise ValueError('readout contract')
            if collect:
                check(feat(features[j].ctypes.data))
            if counts is not None:
                check(raw(counts[j].ctypes.data))
        if split=='test' and export_graph:
            print('SUPPORT', d.name,model,mask,flush=True)
            graph(None)
            c.CDLL(None).fflush(None)
        return yhat, ns, features
    finally:
        destroy(h)
        del os.environ['SNN_RETAIN']


def save(d, name, logits, times, split='test'):
    assert np.isfinite(logits).all()
    y = labels(d,split)
    with (d/(name+'-'+split+'.csv')).open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['row','pred','time_ns']+['score'+str(i) for i in range(CLASSES)])
        for j, (x,t) in enumerate(zip(logits,times)):
            w.writerow([j,int(x.argmax()),int(t),*x])
    print('SCORES', d.name, name, split, 'n',len(y),'ok',int((y==logits.argmax(1)).sum()),
          'p50us',np.median(times)/1000,flush=True)


def run(args):
    for fold in args.folds:
        d = args.data.resolve()/str(fold)
        build = args.build.resolve()
        for arm in args.arms:
            if arm in ('joint','cut'):
                train(build,d,arm)
            if args.train_only:
                continue
            model, mask = ('joint',25) if arm=='acute' else (arm,31)
            for split in args.splits:
                yhat, duration, features = scores(build,d,model,mask,split,args.features)
                save(d,arm,yhat,duration,split)
                if args.features:
                    np.save(d/(arm+'-'+split+'.npy'),features)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('build',type=Path)
    p.add_argument('data',type=Path)
    p.add_argument('--folds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--arms',nargs='+',default=['joint','acute','cut'])
    p.add_argument('--train-only',action='store_true')
    p.add_argument('--features',action='store_true')
    p.add_argument('--splits',nargs='+',default=['test'])
    run(p.parse_args())
