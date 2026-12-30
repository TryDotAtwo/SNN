"""Parameter interventions. No optimization or change to the deployment graph."""
from pathlib import Path
import argparse
import csv
import os
import re
from tempfile import TemporaryDirectory
import numpy as np

from crossover import replay, raw, features, channels, apply, table
from paired import write, load
from residual import fisher
from witness import profile

# Checkpoint order in training/shd/shd_full_cuda.cu and shd_full_graph.hpp.
SYN = ('tensor', 'mixed')
CELL = ('bias', 'module', 'region', 'input')


def layout(root, shape, ports, base, final):
    lines=(root/'age/joint.log').read_text().splitlines()
    projection, = (v for v in lines if v.startswith('PROJECT,'))
    _,_,_,_,warps,stride,forward,bias,back=projection.split(',')
    warps,stride,forward,bias,back=map(int,(warps,stride,forward,bias,back))
    params={}
    for line in lines:
        if line.startswith(('native cells=', 'regional_params=')):
            params.update({k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',line)})
    local=warps*stride
    assert params['cells']==shape['cells'].sum()==params['local_biases']
    assert params['cells']+params['synaptic_weight_slots']==local
    assert params['input_gains']==len(ports) and params['quant_steps']==warps*3
    assert params['regional_params']==4*len(shape)
    assert params['transport_edges']==shape['degree'].sum()
    assert params['cells']%warps==0
    end=forward-(params['cells']//warps-(back-bias))
    assert 0<end<forward<bias<back<stride and bias-forward==2*(back-bias)
    result=np.empty(len(base),dtype='U8')
    slab=result[:local].reshape(warps,stride)
    slab[:,:end]='tensor'
    slab[:,end:forward]='bias'
    slab[:,forward:bias]='mixed'
    slab[:,bias:back]='bias'
    slab[:,back:]='mixed'
    pos=local
    for key,block in [('readout','readout_parameters'),('module','thresholds'),
                      ('module','leaks'),('region','regional_params'),('input','input_gains')]:
        n=params[block]
        result[pos:pos+n]=key
        pos+=n
    # quant_family(): family 0 for Tensor, 1 for outgoing and 2 for return.
    q=params['quant_steps']
    result[pos:pos+q].reshape(warps,3)[:]=['tensor','mixed','mixed']
    result[pos+q:]='routes'
    assert pos+q+params['transport_edges']==len(base)==len(final)
    # Check domain and master offsets against the known reset state.
    n=len(shape)
    r=base[result=='region'].reshape(4,n)
    assert (r==np.float32([0,.002,.95,1])[:,None]).all()
    assert (base[result=='input']==np.float32(.22)).all()
    assert (base[result=='routes']==1).all()
    assert final[result=='routes'].max()<=1.5
    assert np.sum(result=='bias')==params['cells']
    return result


def run(root, families, transform=None):
    assert families and len(set(families))==len(families)
    d=root/'queries/0'
    c=root/'crossover'
    a=root/'age'
    if not (a/'age.csv').is_file():
        assert 'ALREADY_MATCHED' in (root/'age.log').read_text()
        print('ALREADY_MATCHED')
        return
    with (a/'age.csv').open() as f:
        end=max(int(r['epoch']) for r in csv.DictReader(f) if r['training']=='joint')
    folders=[a/'joint'/('epoch-'+str(i)) for i in (0,end)]
    initial,trained=[np.fromfile(p/'weights.f32le',dtype='<f4') for p in folders]
    shape=profile(root,'joint')
    pairs=np.loadtxt(d/'ports.txt',skiprows=1,dtype=int)
    ports=np.arange(pairs.size)*len(shape)//pairs.size
    cells=shape['cells'][ports].astype(float)
    group=layout(root,shape,ports,initial,trained)
    os.environ.pop('SNN_PARTITION',None)
    trainrows=load(d/'train.csv')
    choose=np.array([i for i,r in enumerate(trainrows) if r['condition']=='other20'])
    teach=raw(d,'train')[choose]
    y,key0,b0,*_=table([trainrows[i] for i in choose])
    test=raw(c,'test')
    target,key,b,new,k=table(load(c/'test.csv'))
    keep=new==1
    out=root/'families'
    out.mkdir(exist_ok=True)
    def observe(name,x,j,proposal):
        seen,scores,_=replay(root/'build',a,name,x,ports,len(shape)*10)
        site,addr,bit=channels(seen,pairs,cells)
        if not np.array_equal(site,pairs[j,1]) or not np.array_equal(bit,proposal):
            raise RuntimeError('address or proposal changed under intervention')
        return features(seen,pairs,cells,addr),scores.argmax(1)

    summary=[]
    for title,include in families.items():
        if not set(include).issubset(SYN+CELL): raise ValueError(include)
        mask=np.isin(group,include) | np.isin(group,['routes','readout'])
        values=np.where(mask,trained,initial)
        if transform is not None:
            transform(title,initial,values,group)
        saved=out/(title+'.npz')
        if saved.exists(): raise FileExistsError(saved)
        with TemporaryDirectory(dir=a) as path:
            p=Path(path)
            values.tofile(p/'weights.f32le')
            x,_=observe(p.name,teach,key0,b0)
            z,native=observe(p.name,test,key,b)
        weights=[fisher(x[b0==v],(y^b0)[b0==v]) for v in (0,1)]
        w,offset=map(np.array,zip(*weights))
        decoded=apply(w,offset,z,b,b)
        np.savez_compressed(saved,native=native,sound_refit=decoded,sound_fitted=w,
                            sound_bias=offset,sound_train=x,sound_test=z)
        hit=(decoded[keep]==target[keep]).reshape(-1,4)
        score=((z*w[b]).sum(1)+offset[b])[keep].reshape(-1,4)
        orientation=score[:,2:]-score[:,:2]
        measured=z[keep].reshape(-1,4,4)
        item=dict(name=title,epoch=end,update='+'.join(include),changed=int((values!=initial).sum()),
                  n=hit.size,correct=int(hit.sum()),full=int(hit.all(1).sum()),
                  native_correct=int((native[keep]==target[keep]).sum()),
                  native_full=int((native[keep]==target[keep]).reshape(-1,4).all(1).sum()),
                  ordered=int((orientation>0).sum()),
                  collisions=int((measured[:,2:]==measured[:,:2]).all(2).sum()))
        print('SWAP',item,flush=True)
        summary.append(item)
    write(out/(next(iter(families))+'-effects.csv'),summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    run(args.root.resolve(),dict(synaptic=SYN,cellular=CELL))
