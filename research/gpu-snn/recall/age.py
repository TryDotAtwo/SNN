"""Acquire the missing same-age counterfactual checkpoints, without changing Adam."""
from pathlib import Path
import argparse
import os
import tempfile
import shutil
import subprocess
import numpy as np

from evaluate import HIDDEN,BATCH,SEED
from crossover import replay,raw,features,channels,apply,table
from paired import write,load
from residual import fisher
from witness import profile

ARMS=('joint','blocks')


def selected(d,arm):
    fields=dict(line.split('=',1) for line in (d/arm/'summary.txt').read_text().splitlines())
    return int(fields['best_epoch'])


def instrument(build,src,epochs,exe):
    # Only host-side checkpoint calls change. Both device libraries are reused.
    code=(src/'shd_train.rs').read_text()
    initial='    for epoch in 1..=config.epochs {'
    validation='        report(&mut log, "validation", epoch, &metrics)?;'
    assert code.count(initial)==1 and code.count(validation)==1
    snippet="""
    let save_study = |step: u32| -> Result<()> {
        let dst = config.output.join(format!("epoch-{}",step));
        fs::create_dir_all(&dst)?;
        write_checkpoint(&dst, &trainer.weights()?)
    };
    save_study(0)?;
"""
    late='\n        if '+ ' || '.join('epoch == '+str(n) for n in epochs)+' { save_study(epoch)?; }'
    code=code.replace(initial,snippet+initial).replace(validation,validation+late)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'shd_train.rs'
        p.write_text(code)
        for file in src.glob('*.rs'):
            if file.name!=p.name:
                (p.parent/file.name).symlink_to(file)
        subprocess.run(['rustc','--edition','2021','-O','-D','warnings','--cfg',
                        'shd_native_inference',str(p),'-L','native='+str(build/'async'),
                        '-l','dylib=shd_cuda','-C','link-arg=-Wl,-rpath,'+str(build/'async'),
                        '-o',str(exe)],check=True)


def trajectory(arm,d,work,epochs,exe,root):
    last=work/arm/('epoch-'+str(max(epochs)))/'weights.f32le'
    if last.exists() and (work/arm/'summary.txt').is_file():
        return
    options=dict(os.environ,SNN_VALID_IDS=str(d/'valid.ids'),SNN_OUTPUT_CLASSES='2',STUDY_TRAIN_ARM='joint')
    for k in ('SNN_PARTITION','SNN_RETAIN','STUDY_SPLIT'):
        options.pop(k,None)
    if arm=='blocks':
        options['SNN_PARTITION']=str(root/'partition.txt')
    print('ACQUIRE',arm,epochs,flush=True)
    with (work/f'{arm}.log').open('w') as log:
        subprocess.run(list(map(str,[exe,'--model','full-adaptive','--seed',SEED,'--hidden',HIDDEN,
            '--train','train.bin','--batch',BATCH,'--lr','0.0003','--epochs',max(epochs),
            '--out',work/arm])),env=options,cwd=d,stdout=log,stderr=subprocess.STDOUT,check=True)


def compare(root,build,d,cross,work,epochs):
    os.environ.pop('SNN_PARTITION',None)
    pairs=np.loadtxt(d/'ports.txt',skiprows=1,dtype=int)
    shape=profile(root,'joint')
    ports=np.arange(pairs.size)*len(shape)//pairs.size
    cells=shape['cells'][ports].astype(float)
    edges=int(shape['degree'].sum())
    labels=load(d/'train.csv')
    take=np.array([i for i,r in enumerate(labels) if r['condition']=='other20'])
    train=raw(d,'train')[take]
    y,taddr,prop,*_=table([labels[i] for i in take])
    samples=raw(cross,'test')
    target,address,b,fresh,loadk=table(load(cross/'test.csv'))
    # replay overrides every feed. Only array allocation needs the packet path.
    if not (work/'test.u8').exists(): os.link(cross/'test.u8',work/'test.u8')
    def observe(model,messages,addr,bit):
        seen,scores,_=replay(build,work,model,messages,ports,len(shape)*10)
        site,key,proposal=channels(seen,pairs,cells)
        assert np.array_equal(site,pairs[addr,1]) and np.array_equal(proposal,bit)
        return features(seen,pairs,cells,key),scores.argmax(1)
    data=[]
    memo=[]
    for arm in ARMS:
        old=np.fromfile(d/arm/'weights.f32le',dtype='<f4')
        for epoch in [0]+epochs:
            model=f'{arm}/epoch-{epoch}'
            values=np.fromfile(work/model/'weights.f32le',dtype='<f4')
            assert values.shape==old.shape and np.isfinite(values).all() and values[-edges:].max()<=1.5
            same=np.array_equal(values,old)
            match=next((s for v,s in memo if np.array_equal(v,values)),None)
            if same:
                with np.load(cross/(arm+'-joint.npz')) as z:
                    rec={k:z[k] for k in ('native','sound_refit','sound_fitted','sound_bias','sound_train','sound_test')}
                source='crossover'
            elif match is not None:
                rec=match
                source='identical'
            else:
                first,_=observe(model,train,taddr,prop)
                second,native=observe(model,samples,address,b)
                fitted=[]
                for i in [0,1]:
                    subset=prop==i
                    fitted.append(fisher(first[subset],(y^prop)[subset]))
                w,intercept=map(np.array,zip(*fitted))
                decoded=apply(w,intercept,second,b,b)
                rec=dict(native=native,sound_refit=decoded,sound_fitted=w,
                         sound_bias=intercept,sound_train=first,sound_test=second)
                source='measured'
            memo.append((values,rec))
            np.savez_compressed(work/model/'answers.npz',**rec)
            ok=rec['sound_refit']==target
            direct=rec['native']==target
            valid=fresh==1
            out=dict(training=arm,epoch=epoch,origin=source,checkpoint_same=int(same),
                     within_selected=int(epoch==selected(d,arm)),n=int(valid.sum()),
                     decoded=int(ok[valid].sum()),native=int(direct[valid].sum()),
                     accuracy=ok[valid].mean(),native_accuracy=direct[valid].mean(),
                     full=int(ok[valid].reshape(-1,4).all(1).sum()),
                     route_min=float(values[-edges:].min()),route_max=float(values[-edges:].max()))
            print('AGE',out,flush=True)
            data.append(out)
    write(work/'age.csv',data)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    a=p.parse_args()
    r=a.root.resolve()
    d=r/'queries'/'0'
    build=r/'build'
    work=r/'age'
    work.mkdir(exist_ok=True)
    exe=work/'shd_steps'
    epochs=sorted({selected(d,arm) for arm in ARMS})
    if epochs[0]<1: raise ValueError('need two trained endpoints')
    if len(epochs)<2:
        print('ALREADY_MATCHED')
    else:
        instrument(build,Path(__file__).resolve().parents[3]/'training'/'shd',epochs,exe)
        for arm in ARMS:
            trajectory(arm,d,work,epochs,exe,r)
        compare(r,build,d,r/'crossover',work,epochs)
        print('AGE_READY',flush=True)
