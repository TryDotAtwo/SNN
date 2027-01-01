# SPDX-License-Identifier: Apache-2.0
"""Private event archives on the compute host. Export aggregate metadata only."""
from array import array
import gzip,hashlib,os,tempfile,time,shutil
from pathlib import Path,PurePosixPath
from urllib.request import urlopen
from zipfile import ZipFile
import numpy as np
import cupy as cp
import events,choice

SHD_BASE="https://zenkelab.org/datasets/shd/"
SHD_MD5={"train":"d47c9825dee33347913e8ce0f2be08b0","test":"3062a80ec0c5719404d5b02e166543b1"}
NAMES=("shd","nmnist")

SSC_MD5={"train":"cc61f72a5a5b6d564a3cfdbc75dadcc5","valid":"555645b13e15fe270fbfe39cb763f805","test":"e3cf5aa4524459b8e5141b9b34a9e759"}
def shd_file(part,dataset="shd"):
    md5=SSC_MD5 if dataset=="ssc" else SHD_MD5
    root=Path(os.environ.get(dataset.upper()+"_DIR",dataset))
    root.mkdir(parents=True,exist_ok=True)
    name=dataset+"_"+part+".h5.gz"
    dest=root/name
    if dest.exists():
        if not events._check(dest,md5[part]):raise ValueError("spike archive mismatch")
        return dest
    for attempt in range(4):
        try:
            with tempfile.NamedTemporaryFile(dir=root,delete=False) as f:
                tmp=Path(f.name)
                with urlopen("https://zenkelab.org/datasets/"+dataset+"/"+name,timeout=135) as source:shutil.copyfileobj(source,f)
            if not events._check(tmp,md5[part]):raise ValueError("unexpected spike archive")
            tmp.replace(dest)
            return dest
        except (OSError,ValueError):
            if attempt==3:raise
            time.sleep(2**attempt)
        finally:tmp.unlink(missing_ok=True)

def dimension(name):
    # The speech benchmark uses 100 bins across 1.4 s. The vision layout
    # is the exact same pooling and 102-bin schedule as events.py.
    if name=="shd":return 100,700,20
    if name=="ssc":return 100,700,35
    if name=="nmnist":return events._T,events._D,10
    raise ValueError(name)

def speech(part,meta):
    import h5py
    name=meta["dataset"]
    if name=="ssc" and part=="train":
        yield from speech("fit",meta)
        yield from speech("valid",meta)
        return
    if part=="fit":part="train"
    md5=SSC_MD5 if name=="ssc" else SHD_MD5
    ticks,d,k=dimension(name)
    path=shd_file(part,name)
    with tempfile.TemporaryFile(dir=path.parent) as f:
        with gzip.open(path,"rb") as stream:shutil.copyfileobj(stream,f)
        f.seek(0)
        with h5py.File(f,"r") as archive:
            x=archive["spikes/times"];u=archive["spikes/units"]
            y=np.asarray(archive["labels"],np.int64).reshape(-1)
            groups=(np.asarray(archive["extra/speaker"]).reshape(-1) if name=="shd"
                    else np.zeros(len(y),np.uint8))
            if len(x)!=len(y) or len(u)!=len(y) or len(groups)!=len(y):raise ValueError("invalid HDF5")
            if (y<0).any() or (y>=k).any():raise ValueError("SHD labels")
            if name=="ssc":
                meta.setdefault("checksums",{})[part]=md5[part]
                if part=="train":meta["train_n"]=len(y)
                meta["nominal_s"]=1.4
            else:meta.update(md5=md5[part],nominal_s=1.4)
            for i in range(len(y)):
                times=np.asarray(x[i],np.float64);channel=np.asarray(u[i],np.int64)
                if times.shape!=channel.shape or not np.isfinite(times).all() or (times<0).any():
                    raise ValueError("invalid spike times")
                if (channel<0).any() or (channel>=d).any():raise ValueError("invalid channel")
                ids=np.floor(times*(ticks/1.4)).astype(np.int64)
                meta["tail"]+=int(np.count_nonzero(times>1.4))
                if (times>1.4).any():raise ValueError("SHD record exceeds specified duration")
                yield y[i],groups[i],np.minimum(ticks-1,ids)*d+channel

def vision(part,meta):
    ticks,d,k=dimension("nmnist")
    meta.update(md5=events._SOURCES[part][1],nominal_us=events._US)
    with ZipFile(events._archive(part)) as z:
        seen=set()
        for member in sorted(z.infolist(),key=lambda m:m.header_offset):
            p=PurePosixPath(member.filename);label=p.parent.name
            if (p.suffix.lower()!=".bin" or not p.stem.isdecimal() or p.parent.parent.name.lower()!=part
                or len(label)!=1 or label not in "0123456789"):continue
            if member.filename in seen:raise ValueError("duplicate record")
            seen.add(member.filename)
            u,v,polarity,t=events.decode(z.read(member)).T
            tick=np.minimum(t.astype(np.int64)*ticks//events._US,ticks-1)
            cell=(polarity*events._POOL+v//2)*events._POOL+u//2
            meta["tail"]+=int(np.count_nonzero(t>=events._US))
            yield int(label),0,tick*d+cell
        if len(seen)!={"train":60000,"test":10000}[part]:raise ValueError("incomplete N-MNIST")

# Repeated events were coalesced once per record. No atomics or dense
# full-dataset feature matrix. IDs used inside the GPU loop come from panels.
SCATTER=cp.RawKernel(r"""
extern "C" __global__ void scatter(const long long *p,const int *col,
    const unsigned short *val,const int *idx,float *z,int n,int width){
    int i=idx[blockIdx.x];
    if(i<0 || i>=n)return;
    float* dst=z+(long long)blockIdx.x*width;
    for(long long a=p[i]+threadIdx.x;a<p[i+1];a+=blockDim.x)dst[col[a]]=val[a];
}
""","scatter")

class EventMatrix:
    def __init__(self,name,part,seed,*,rotate_train=False):
        t,d,k=dimension(name)
        self.name=name;self.t=t;self.d=d;self.k=k
        data=speech if name in ("shd","ssc") else vision
        meta=dict(dataset=name,part=part,tail=0,ticks=t,channels=d,classes=k)
        cols=array("i");vals=array("H");ptr=[0];y=[];groups=[];nspikes=0
        if cols.itemsize!=4 or vals.itemsize!=2:raise RuntimeError("integer widths")
        for label,group,a in data(part,meta):
            distinct,counts=np.unique(a,return_counts=True)
            if len(distinct) and (distinct[0]<0 or distinct[-1]>=t*d or counts.max()>65535):
                raise OverflowError("event coordinates or multiplicity")
            cols.frombytes(distinct.astype(np.int32).tobytes())
            vals.frombytes(counts.astype(np.uint16).tobytes())
            nspikes+=len(a);ptr.append(len(cols));y.append(label);groups.append(group)
        y=np.asarray(y,np.int32)
        if len(np.unique(y))!=k:raise ValueError("missing class")
        rng=np.random.default_rng(seed)
        if part=="test":
            order=np.arange(len(y));self.cut=None
        elif name=="ssc":
            self.cut=meta["train_n"];order=np.arange(len(y))
            if not 0<self.cut<len(y):raise ValueError("official SSC validation required")
        elif name=="shd":
            # Optional private fold map for aggregate-only development comparisons.
            g,inv=np.unique(groups,return_inverse=True);inv=inv.ravel()
            if len(g)<2:raise RuntimeError("no training groups")
            held=rng.integers(len(g))
            if rotate_train:self._fold=(inv,held,len(g),y)
            ids=np.flatnonzero(inv!=held);val=np.flatnonzero(inv==held)
            self.cut=len(ids);order=np.r_[ids,val];meta.update(train_groups=len(g),held_groups=1)
        else:
            self.cut=choice.split(len(y));order=rng.permutation(len(y))
        self.y=y[order]
        self.map=cp.asarray(order,cp.int32);self.ptr=cp.asarray(ptr,cp.int64)
        self.col=cp.asarray(np.frombuffer(cols,dtype=np.int32))
        self.val=cp.asarray(np.frombuffer(vals,dtype=np.uint16))
        self.meta=dict(meta,n=len(y),fit=self.cut,events=nspikes,nonzero=len(cols),
                       device_storage=sum(x.nbytes for x in (self.ptr,self.map,self.col,self.val)),
                       dense_float_bytes=4*len(y)*t*d)
        self.shape=(len(y),t,d)
        SCATTER.compile()
        warp=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["warpSize"]
        nmax=SCATTER.attributes["max_threads_per_block"]
        self.block=min(nmax,warp*max(1,(len(cols)+warp*len(y)-1)//(warp*len(y))))
    def rotate(self,offset):
        inv,held,n,y=self._fold
        if not 0<offset<n:raise ValueError("unused development group required")
        keep=inv!=(held+offset)%n
        order=np.r_[np.flatnonzero(keep),np.flatnonzero(~keep)]
        self.y=y[order]
        self.cut=int(keep.sum())
        self.map=cp.asarray(order,cp.int32)
    def __len__(self):return self.shape[0]
    def __getitem__(self,ix):
        ids=cp.ascontiguousarray(self.map[ix])
        if ids.ndim!=1:raise ValueError("batch required")
        z=cp.zeros((len(ids),self.t,self.d),cp.float32)
        if len(ids):
            SCATTER((len(ids),),(self.block,),(self.ptr,self.col,self.val,ids,z,np.int32(len(self)),np.int32(self.t*self.d)))
        return z

class Scaled:
    def __init__(self,x,mu,sd):
        self.x=x;self.mu=mu;self.sd=sd;self.shape=(x.cut,x.t,x.d)
    def __getitem__(self,ix):
        if isinstance(ix,slice):ix=slice(*ix.indices(self.shape[0]))
        x=self.x[ix]
        x-=self.mu;x/=self.sd
        return x
