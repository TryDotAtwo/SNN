# SPDX-License-Identifier: Apache-2.0
"""Native replica executor. Only aggregate measurements leave the node."""
import ctypes as ct
import hashlib,json,math,subprocess
from pathlib import Path
from time import perf_counter
import numpy as np
import cupy as cp

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
N=1984
NW=6400
P=NW+2*N
F=cp.float32
PTR="w x z v snap err delta carry g dx encoder reader initial law answers".split()
INT="batch ticks seg terminal mode world channels classes".split()
MODES=("frozen","input","bptt","checkpoint","truncated","eprop","local","evolution")

class Job(ct.Structure):
    _fields_=[(p,ct.c_void_p) for p in PTR]+[(p,ct.c_int) for p in INT]+[("portal",ct.c_float)]+[(k,ct.c_void_p) for k in ("ring","gain","dgain","adapt","trace","dcurrent","dadapt","mix")]+[(k,ct.c_int) for k in ("banks","rule","box")]

def sync():cp.cuda.get_current_stream().synchronize()

def ptr(a):
    if a is None:return None
    if not a.flags.c_contiguous: raise ValueError("noncontiguous native buffer")
    return a.data.ptr

def check(code):
    if code:raise RuntimeError("CUDA status %d"%code)

def build(path,adaptive=False,study=False):
    path=Path(path).resolve()
    path.mkdir(exist_ok=True)
    t=perf_counter()
    arch=cp.cuda.Device().compute_capability
    src=HERE/"warp3.cu"
    flags=["nvcc","-std=c++17","-O3","-lineinfo","-arch=sm_"+arch,"-Xcompiler=-fPIC",
           "-Xptxas=-v","-I"+str(ROOT),"-DHYBRID_REGION_RESIDENT_CTAS=46",
           "-DHYBRID_REGION_COMPUTE_WARPS=11"]
    if adaptive:flags.append("-DADAPTIVE_CURRENT=1")
    if study:flags.append("-DCELL_STUDY=1")
    version=subprocess.check_output(["nvcc","--version"],text=True).splitlines()[-1]
    deps=subprocess.check_output(flags+["-MM",str(src)],text=True)
    key=hashlib.sha256(repr((flags,version)).encode())
    for f in sorted(deps.replace("\\\n"," ").split(":",1)[1].split()):
        key.update(Path(f).read_bytes())
    # Keep a live CDLL for an older build isolated from subsequent compilations.
    so=path/(key.hexdigest()+".so")
    log=path/(key.hexdigest()+".json")
    if so.exists() and log.exists():
        meta=json.loads(log.read_text())
        if key.hexdigest()==meta["key"]:return so,dict(meta,reused=True,check_s=perf_counter()-t)
    p=subprocess.run(flags+["--shared",str(src),"-o",str(so)],stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT,text=True)
    (path/"nvcc.log").write_text(p.stdout)
    if p.returncode:raise RuntimeError(p.stdout[:2500])
    sass=subprocess.check_output(["cuobjdump","--dump-sass",str(so)],text=True)
    obj={}
    for body in sass.split("Function : ")[1:]:
        sym=body.splitlines()[0].strip()
        if "3one" not in sym:continue
        obj[sym]=dict(hmma=body.count("HMMA."),hfma2=body.count("HFMA2"),
                      local_load=body.count("LDL."),local_store=body.count("STL."))
    meta=dict(arch=arch,compiler=version,key=key.hexdigest(),kernels=obj,reused=False,
              seconds=perf_counter()-t)
    log.write_text(json.dumps(meta))
    return so,meta

def window(t):
    n=math.isqrt(t)
    return min((n,min(t,n+1)),key=lambda k:(max(k,(t+k-1)//k),k))

class Engine:
    def __init__(self,seed,folder="build3",*,adaptive=False,study=False):
        self.seed=seed;self.study=study
        self.adaptive=adaptive or study
        so,meta=build(folder,self.adaptive,study)
        f=self.lib=ct.CDLL(str(so))
        V,I=ct.c_void_p,ct.c_int
        for name,sig in dict(seed3=[ct.c_uint,V],info3=[I,I,V],forward3=[V,V,V,V],backward3=[V,V,V]).items():
            getattr(f,name).argtypes=sig
            getattr(f,name).restype=I
        props=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        self.sms=int(props["multiProcessorCount"])
        self.profile=dict(gpu=props["name"].decode(),sms=self.sms,
                          runtime=cp.cuda.runtime.runtimeGetVersion(),
                          driver=cp.cuda.runtime.driverGetVersion(),
                          numpy=np.__version__,cupy=cp.__version__,build=meta)
        sample=np.empty(P+2,np.float32)
        check(f.seed3(seed,sample.ctypes.data))
        self.base=cp.asarray(sample[:P])
        self.portal=float(sample[P])
        self.profile.update(source_warp=int(sample[P+1]),portal=self.portal,leak=float(sample[NW]))
        self.blocks=(ct.c_int*9)()
        self.configure(1,1,False)
    def configure(self,batch,t,terminal):
        shape=[]
        for k,n in enumerate((32,32,32,32,32,384,N,N+3072,N*(1 if terminal else t))):
            b=(ct.c_int*5)()
            check(self.lib.info3(k,min(1<<30,n*batch),ct.byref(b)))
            self.blocks[k]=b[0]
            shape.append(dict(threads=b[0],warps_per_sm=b[1],regs=b[2],local=b[3],shared=b[4]))
        self.profile["layout"]=shape
        self.wave=self.sms*shape[0]["warps_per_sm"]
        return shape
    def forward(self,w,x,terminal,mode,*,seg=None,world=None,ring=None,gain=None,adapt=None,mix=None,rule=0,box=False):
        if x.dtype!=F or w.dtype!=F or w.shape!=(P,) or x.shape[-1]!=32:raise ValueError("shape")
        b,t,_=x.shape
        j=Job()
        j.batch,j.ticks,j.terminal,j.mode,j.portal=b,t,int(terminal),mode,self.portal
        j.seg=window(t) if seg is None else int(seg)
        if not 1<=j.seg<=t:raise ValueError("segment")
        arrays=dict(w=w,x=x,z=cp.empty((b,t,N//32),cp.uint32))
        j.banks=1
        if self.study:
            if rule not in (0,1,2) or world and mode:raise ValueError("neuron mode")
            j.rule=int(rule);j.box=int(box)
            if mix is not None:
                if mix.ndim!=2 or mix.shape[0]!=32 or mix.shape[1] not in (32,128,N) or mix.dtype!=F:
                    raise ValueError("input projection")
                j.banks=mix.shape[1]//32
                arrays["mix"]=mix
                if not world:arrays["x"]=x@mix
        elif mix is not None or rule or box:raise ValueError("cell study build required")
        if self.adaptive:
            if not mode in (0,2) or (world and not self.study):raise ValueError("adaptive full BPTT or open inference only")
            if adapt is None or adapt.shape!=(3,N) or adapt.dtype!=F:raise ValueError("kinetics")
            arrays["adapt"]=adapt
            if mode:arrays["trace"]=cp.empty((b,t,N),cp.float16)
        elif adapt is not None:raise ValueError("adaptive build needed")
        if ring is not None:
            if ring.dtype!=cp.int32 or ring.shape!=(24,):raise ValueError("routing layout")
            arrays["ring"]=ring
        if gain is not None:
            if gain.dtype!=F or gain.shape!=(1536,):raise ValueError("presynaptic layout")
            arrays["gain"]=gain
        if world:
            j.world,init,enc,dec,law=world
            j.channels,j.classes=enc.shape[0]-1,len(dec)
            arrays.update(initial=init,encoder=enc,reader=dec,law=law,answers=cp.empty((b,t,j.classes),F))
            arrays["x"]=cp.ascontiguousarray(x[:,0])
            out=None
        else:
            if mode==3:arrays["snap"]=cp.empty((b,(t+j.seg-1)//j.seg,N),cp.float16)
            elif mode:arrays["v"]=cp.empty((b,t,N),cp.float16)
            out=cp.empty((b,1 if terminal else t,N),F)
        for k,a in arrays.items():setattr(j,k,ptr(a))
        check(self.lib.forward3(ct.byref(j),ptr(out),ct.byref(self.blocks),cp.cuda.get_current_stream().ptr))
        return (arrays["answers"] if world else out),(j,arrays)
    def backward(self,ctx,error):
        j,a=ctx
        b,t=j.batch,j.ticks
        if error.dtype!=F or error.shape!=(b,1 if j.terminal else t,N):raise ValueError("credit")
        new=dict(err=cp.ascontiguousarray(error),carry=cp.empty((b,2,N),F),
                 dx=cp.empty((b,t,32*j.banks),F),g=cp.zeros((b,P),F))
        if j.mode==3:new["v"]=cp.empty((b,j.seg,N),cp.float16)
        if j.mode not in (5,6):new["delta"]=cp.empty((b,j.seg,N),F)
        if "adapt" in a:
            new.update(dcurrent=cp.empty((b,N),F),dadapt=cp.zeros((b,3,N),F))
        if "gain" in a:new["dgain"]=cp.zeros((b,1536),F)
        a.update(new)
        for k,v in new.items():setattr(j,k,ptr(v))
        check(self.lib.backward3(ct.byref(j),ct.byref(self.blocks),cp.cuda.get_current_stream().ptr))
        return new["g"].sum(0),new["dx"]

def size_buffers(ctx):
    return sum(x.nbytes for x in ctx[1].values() if x is not None)

def verify(engine,tape):
    """One real fitting prefix. Check source permutations and an interior boundary."""
    import oracle3
    n=min(2,len(tape))
    t=min(tape.shape[1],int(math.ceil(math.sqrt(tape.shape[1])))+1)
    x=cp.ascontiguousarray(tape[:n,:t])
    column=cp.arange(N,dtype=F)
    upstream=cp.sin(column[None,None]+cp.arange(n*t,dtype=F).reshape(n,t,1))
    results={}
    for k in (2,3,4,5):
        a,ctx=engine.forward(engine.base,x,False,k)
        g,dx=engine.backward(ctx,upstream)
        if k==2:
            allgrad=(a,g,dx)
            pre=ctx[1]["v"].get()
            if not np.array_equal(a.get(),(pre>=1).astype(np.float32)):raise RuntimeError("packed firing mismatch")
        if k==3:
            equal=[bool(cp.array_equal(left,right)) for left,right in zip(allgrad,(a,g,dx))]
            results["replay_equal"]=equal
            if not all(equal):raise RuntimeError("checkpoint changed outputs or adjoints")
            continue
        refs=[oracle3.reference(engine.base.get(),engine.portal,pre[i],upstream[i].get(),
                 cut=ctx[0].seg if k==4 else None,diagonal=k==5) for i in range(n)]
        gg=np.sum([pair[0] for pair in refs],axis=0)
        xx=np.stack([pair[1] for pair in refs])
        errors={}
        # Bound from operand precision times depth, on the normwise discrepancy.
        for name,ref,v in (("tensor",gg[:3072],g[:3072]),("other",gg[3072:],g[3072:]),("drive",xx,dx)):
            dist=np.linalg.norm(v.get()-ref)/max(np.linalg.norm(ref),np.finfo(np.float32).tiny)
            errors[name]=float(dist)
            if not np.isfinite(dist) or dist>t*np.finfo(np.float16).eps:
                raise RuntimeError(f"adjoint mismatch {MODES[k]} {name}: {dist}")
        results[MODES[k]]=errors
    return results
