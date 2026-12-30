# SPDX-License-Identifier: Apache-2.0
"""Predeclared scientific contrasts, separate from selecting an operational plan."""
import argparse
import json
import os
import platform
from pathlib import Path
import time
import numpy as np
import signals
from engine import Liquid, reference
from readouts import compact, fit_score, ensemble
from upper import means, temporal


def plain(x):
    if isinstance(x,np.generic): return x.item()
    raise TypeError(type(x))


def write(path,data):
    payload=json.dumps(data,default=plain,allow_nan=False,separators=(',',':'))
    temp=path.with_suffix('.part')
    temp.write_text(payload+'\n')
    temp.replace(path)


def hardware(net):
    info=dict(python=platform.python_version(),numpy=np.__version__,kernel=net.info)
    if net.kernel is not None:
        cp=net.cp
        device=cp.cuda.Device()
        rt=cp.cuda.runtime
        props=rt.getDeviceProperties(device.id)
        info.update(cupy=cp.__version__,name=props['name'].decode(),
                    cc=device.compute_capability,driver=rt.driverGetVersion(),
                    runtime=rt.runtimeGetVersion(),resources={k:int(props[k]) for k in
                    ['multiProcessorCount','totalGlobalMem','maxThreadsPerBlock',
                     'regsPerBlock','sharedMemPerBlock','warpSize']})
    return info


def compact_panel(x,y,n,xp,keep=None):
    start=time.perf_counter()
    out={}
    for mode in ('level','delta','spectrum','joint'):
        f=compact(x,mode)
        for nonlinear in (False,True):
            # Exact RBF on signed levels and amplitude spectra are the
            # raw Euclidean and phase-invariant similarity controls.
            if nonlinear and mode not in (('level','spectrum','delta') if keep is not None else ('level','spectrum')): continue
            model,stats,z=fit_score(f,y,n,nonlinear)
            key=mode+('_rbf' if nonlinear else '')
            out[key]=stats
            if keep is not None: keep[key]=(mode,model)
    # Same temporal fitting protocol, bypassing the reservoir.
    raw=np.stack((x,np.diff(x,axis=1,prepend=x[:,:1])),axis=-1)
    _,a,_=fit_score(raw.mean(axis=1),y,n)
    direct,out['direct_if']=temporal(raw,y,n,a['alpha'],xp,False)
    if keep is not None: keep['direct_if']=('direct_if',direct)
    return dict(heads=out,seconds=time.perf_counter()-start)


def panel(x,y,n,net,width,folder,tag,require_gpu,keep=None):
    start=time.perf_counter()
    xp=net.cp if net.kernel is not None else np
    occ=net.blocks_per_sm(width)
    if require_gpu and not occ: raise RuntimeError('GPU execution unavailable: '+str(net.info))
    if not occ: xp=np
    t0=time.perf_counter()
    words=net.run(x[...,None],width)
    elapsed=time.perf_counter()-t0
    # Inspect one real trajectory on each new graph, all neurons and ticks.
    if occ:
        expect=reference(x[:1,:,None],net.params,width)
        diff=expect!=words[:1]
        if diff.any():
            coord=tuple(int(k) for k in np.argwhere(diff)[0])
            raise ValueError(('native trajectory mismatch',coord,int(expect[coord]),int(words[coord])))
    m=means(words,xp)
    f=m.reshape(len(m),net.w,2,128)
    stats=dict(width=width,warps=net.w,components=net.w//width,neurons=net.w*256,
               block_limit_per_sm=occ,checked_words=int(words[0].size) if occ else 0,
               gpu=bool(occ),published_bytes_per_record=words[0].nbytes,
               input_bytes_per_record=x[0].nbytes,diagnostic_seconds=elapsed,
               structural_contacts=net.w*128*(16+2+1),
               active_contacts=net.w*128*(16+int((net.params[4]!=0).sum())),
               mean_rates=f.mean(axis=(0,1,3),dtype='d').tolist(),
               silent_neurons=int((m.sum(0)==0).sum()),always_on=int((m.min(0)==1).sum()))
    if keep is not None:
        keep['train_activity']=float(m[:n].mean(dtype='d'))
        keep['m']=m
        keep['member_models']=[]
    for k,nonlinear in [('mean',False),('radial',True)]:
        model,stats[k],z=fit_score(m,y,n,nonlinear)
        if keep is not None: keep[k]=model
        if not nonlinear:
            np.savez(folder/(tag+'_count.npz'),w=model[0],bias=model[1])
    estimators=[]; member_logits=[]
    if width<net.w:
        for s in range(0,net.w,width):
            member,a,z=fit_score(m[:,s*256:(s+width)*256],y,n)
            if keep is not None: keep['member_models'].append(member)
            estimators.append(a); member_logits.append(z)
        stats['members']=estimators
        stats['pool']=ensemble(y[n:],member_logits)
        pick=min(range(len(estimators)),key=lambda j:estimators[j]['loo'])
        stats['train_choice']=pick
    model,stats['upper']=temporal(words,y,n,stats['mean']['alpha'],xp)
    if keep is not None: keep['if']=model
    np.savez(folder/(tag+'_if.npz'),w=model[0],bias=model[1])
    stats['seconds']=time.perf_counter()-start
    if occ: stats['pool_reserved_bytes']=xp.get_default_memory_pool().total_bytes()
    return stats


def run(opt):
    started=time.perf_counter()
    dest=Path(opt.out)
    dest.mkdir(parents=True,exist_ok=True)
    x,y,n,source=signals.records(opt.task,opt.seed)
    x,scale=signals.normalize(x,n)
    params=signals.parameters(opt.warps,x.shape[1],opt.seed)
    t0=time.perf_counter()
    net=Liquid(params)
    if opt.gpu and net.kernel is None: raise RuntimeError(str(net.info))
    xp=net.cp if net.kernel is not None else np
    meta=dict(source=source,scale=scale,seed=opt.seed,ntest=len(y)-n,ntrain=n,
              task=opt.task if opt.task in ('control','ford') else 'custom',
              ticks=x.shape[1],warps=net.w,labels=y[n:].tolist(),
              setup_s=time.perf_counter()-t0,code=opt.rev,machine=hardware(net))
    # Only resume the identical experiment. Reuse completed files after a transport retry.
    if (dest/'meta.json').exists():
        old=json.loads((dest/'meta.json').read_text())
        for k in ('source','scale','seed','warps','code','ticks','task','ntrain','ntest'):
            if old[k]!=meta[k]: raise RuntimeError('incompatible output: '+k)
    else: write(dest/'meta.json',meta)
    print('loaded',meta['task'],x.shape,meta['machine'],flush=True)
    if not (dest/'compact.json').exists():
        report=compact_panel(x,y,n,xp)
        write(dest/'compact.json',report)
        print('compact',[(k,a.get('correct',a.get('spike',{}).get('correct'))) for k,a in report['heads'].items()],flush=True)
    for condition in ('intact','no_return'):
        p=tuple(a.copy() for a in params)
        if condition=='no_return': p[-1][0]=0
        network=net if condition=='intact' else Liquid(p)
        for width in signals.contrasts(opt.warps):
            tag=condition+'_w'+str(width)
            path=dest/(tag+'.json')
            if path.exists(): continue
            report=panel(x,y,n,network,width,dest,tag,opt.gpu)
            write(path,report)
            print(tag,report['mean']['correct'],report['radial']['correct'],
                report['upper']['spike']['correct'],report['mean_rates'],
                report['block_limit_per_sm'],report['seconds'],flush=True)
    print('finished',time.perf_counter()-started,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task')
    p.add_argument('out')
    p.add_argument('--rev',required=True,help='code version used for the run')
    p.add_argument('--warps',type=int,required=True,help='fixed graph budget for the contrast')
    p.add_argument('--seed',required=True,type=int)
    p.add_argument('--gpu',action='store_true',help='require actual native GPU execution')
    run(p.parse_args())
