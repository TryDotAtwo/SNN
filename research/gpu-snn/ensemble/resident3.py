# SPDX-License-Identifier: Apache-2.0
"""Compile a saved 1984-cell expert to a CUDA-only forward pass."""
from pathlib import Path
import ctypes as ct
import hashlib,math,os,json,time,subprocess
import numpy as np
import cupy as cp
from engine3 import F,N,ROOT,HERE,check,ptr,sync
from contacts3 import validate_ring
import choice

I,V=ct.c_int,ct.c_void_p
class Job(ct.Structure):
    _fields_=([(s,V) for s in "w gain x reader encoder initial law z answers".split()]+
              [(s,I) for s in "batch ticks channels classes world".split()]+[("portal",ct.c_float),("adapt",V),("mix",V),("token_drive",V),("first_drive",V)])

def cycle(ring):
    if ring is None:return list(range(12))
    validate_ring(ring)
    route=ring.get().tolist()
    order=[0]
    while len(order)<12:order.append(route[order[-1]])
    return order

def build(ring,gain,path="resident3",*,fixed=False,cooperative=False,adaptive=False,banks=0,rule=0,only=0,table=False,vector=False,bank=False,roll=False):
    started=time.perf_counter()
    order=cycle(ring)
    folder=Path(path).resolve()
    folder.mkdir(exist_ok=True)
    arch=cp.cuda.Device().compute_capability
    src=HERE/"resident3.cu"
    flags=["nvcc","-std=c++17","-O3","-arch=sm_"+arch,"-Xcompiler=-fPIC","-Xptxas=-v",
           "-I"+str(ROOT),"-DHYBRID_REGION_RESIDENT_CTAS=46","-DHYBRID_REGION_COMPUTE_WARPS=11",
           "-DAMPLITUDE="+str(int(gain is not None)),"-DCONSTANT_LIF="+str(int(fixed))]
    if banks not in (0,1,4,62) or rule not in (0,1,2) or only not in (0,4,5,6,8):raise ValueError("code generation")
    if bank:
        if table or (adaptive and not vector) or only not in (4,5):raise ValueError("bank mode")
        flags.append("-DBUILD_BANK=1")
        if roll:flags.append("-DROLL_BANK=1")
    if vector:
        if not adaptive:raise ValueError("vector kinetics need an adaptive current")
        flags.append("-DVECTOR_LAW=1")
    if banks:flags.append("-DINPUT_BANKS="+str(banks))
    if table:
        if not banks or only not in (6,8):raise ValueError("closed categorical mixer required")
        flags.append("-DTOKEN_TABLE=1")
    if rule:flags.append("-DCELL_RESET="+str(rule))
    if only:flags.append("-DSINGLE_JOB="+str(only))
    if adaptive:flags.append("-DADAPTIVE_CURRENT=1")
    if cooperative:flags.append("-DENABLE_TEAM=1")
    # nvcc treats commas in a -D option as argument separators. Pass the
    # validated integer constants through the translation unit instead.
    order_string=",".join(map(str,order))
    version=subprocess.check_output(["nvcc","--version"],text=True).splitlines()[-1]
    deps=subprocess.check_output(flags+["-MM",str(src)],text=True)
    digest=hashlib.sha256(repr((flags,version,order_string)).encode())
    for f in sorted(deps.replace("\\\n"," ").split(":",1)[1].split()):digest.update(Path(f).read_bytes())
    key=digest.hexdigest()
    so=folder/(key+".so");meta=folder/(key+".json")
    if not so.exists() or not meta.exists():
        cu=folder/(key+".cu")
        cu.write_text("#define CELL_ORDER "+order_string+"\n#include \""+str(src)+"\"\n")
        r=subprocess.run(flags+["--shared",str(cu),"-o",str(so)],stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT,text=True)
        (folder/(key+".log")).write_text(r.stdout)
        if r.returncode:raise RuntimeError(r.stdout[:1800])
        sass=subprocess.check_output(["cuobjdump","--dump-sass",str(so)],text=True)
        stats={}
        for body in sass.split("Function : ")[1:]:
            tag=body.splitlines()[0].strip()
            if "8resident" in tag:
                stats[tag]=dict(shared128=body.count("LDS.128"),hmma=body.count("HMMA."),hfma2=body.count("HFMA2"),
                                local_load=body.count("LDL."),local_store=body.count("STL."))
        info=dict(compiler=version,arch=arch,compile_s=time.perf_counter()-started,sass=stats)
        meta.write_text(json.dumps(info));fresh=True
    else:info=json.loads(meta.read_text());fresh=False
    lib=ct.CDLL(str(so))
    for name,args in dict(size_res=[],prep_res=[V,V,V],layout_res=[I,I,I,V],
                          launch_res=[V,V,I,I,V]).items():
        f=getattr(lib,name);f.argtypes=args;f.restype=I
    if table:
        lib.prepare_tokens.argtypes=[V,V];lib.prepare_tokens.restype=I
    if cooperative:
        lib.layout_team.argtypes=[I,I,I,V]
        lib.layout_team.restype=I
    return lib,dict(info,elapsed_s=time.perf_counter()-started,fresh=fresh,key=key)

class Matmul:
    """Private cuBLAS handle for stream capture. Use host scalars and never
    mutate the stream or workspace of the framework's shared handle.
    """
    def __init__(self):
        self.lib=ct.CDLL("libcublas.so."+str(cp.cuda.runtime.runtimeGetVersion()//1000))
        self.handle=V()
        self._ok(self.lib.cublasCreate_v2(ct.byref(self.handle)))
        self.alpha=ct.c_float(1.);self.beta=ct.c_float(0.)
        self.stream=None
    def _ok(self,code):
        if code:raise RuntimeError("cuBLAS status %d"%code)
    def __del__(self):
        if getattr(self,"handle",None):self.lib.cublasDestroy_v2(self.handle)
    def __call__(self,a,b,c):
        # All matrices use C order. C^T = B^T A^T.
        stream=cp.cuda.get_current_stream().ptr
        if self.stream!=stream:
            self._ok(self.lib.cublasSetStream_v2(self.handle,V(stream)))
            self.stream=stream
        m,k=a.shape[-2:];n=b.shape[1]
        args=(self.handle,0,0,n,m,k,ct.byref(self.alpha),V(ptr(b)),n)
        third=(ct.byref(self.beta),V(ptr(c)),n)
        if a.ndim==2:
            self._ok(self.lib.cublasSgemm_v2(*args,V(ptr(a)),k,*third))
        else:
            self._ok(self.lib.cublasSgemmStridedBatched(*args,ct.c_longlong(0),
                V(ptr(a)),k,ct.c_longlong(m*k),*third,ct.c_longlong(m*n),len(a)))

class Kernel:
    def __init__(self,expert,*,cooperative=False,only=0,table=False,vector=False):
        self.table=table
        self.cooperative=cooperative
        self.expert=expert
        self.p=p=expert.p
        self.w,self.a,self.h,ring,self.gain=expert.weights
        self.fixed=bool(cp.array_equal(self.w[6400:].astype(cp.float16),p.gpu.base[6400:].astype(cp.float16)))
        self.only=only
        self.mix=getattr(expert,"mix",None)
        self.rule=getattr(expert,"rule",0)
        self.banks=self.mix.shape[1]//32 if self.mix is not None else 0
        self.adapt=getattr(expert,"adapt",None) if getattr(expert,"slow",True) else None
        if self.adapt is not None:
            if self.adapt.shape!=(3,N) or self.adapt.dtype!=F:raise ValueError("adaptive layout")
            self.fixed=False
        self.lib,self.profile=build(ring,self.gain,fixed=self.fixed,cooperative=cooperative,
                                    adaptive=self.adapt is not None,banks=self.banks,rule=self.rule,only=only,table=table,vector=vector)
        self.profile["constant_lif"]=self.fixed
        self.mm=Matmul()
        self.buf=cp.empty(self.lib.size_res(),cp.uint8)
        j=Job();j.w=ptr(self.w);j.gain=ptr(self.gain);j.adapt=ptr(self.adapt)
        check(self.lib.prep_res(ct.byref(j),ptr(self.buf),cp.cuda.get_current_stream().ptr))
        self.layouts={}
    def layout(self,k,n):
        key=k,int(n)
        if n<1 or n>2**31-1024:raise ValueError("launch count")
        if key not in self.layouts:
            rec=(I*7)()
            check(self.lib.layout_res(k,n,self.p.gpu.sms,ct.byref(rec)))
            self.layouts[key]=dict(zip("threads warps_per_sm max_warps_per_sm regs local shared waves".split(),rec))
        return self.layouts[key]
    def team_layout(self,n):
        if not self.cooperative:raise ValueError("cooperative readout was not compiled")
        rec=(I*7)()
        check(self.lib.layout_team(n,self.p.k,self.p.gpu.sms,ct.byref(rec)))
        return dict(zip("threads warps_per_sm blocks_per_sm regs local shared waves".split(),rec))
    def launch(self,j,k,block):
        check(self.lib.launch_res(ct.byref(j),ptr(self.buf),k,block,cp.cuda.get_current_stream().ptr))
    def bind(self,batch,world=None):
        return Bound(self,batch,world)

class Bound:
    """One preallocated shape. Output is borrowed until the next call.
    A closed loop consumes only x[:,0]. All ticks run on the device.
    """
    def __init__(self,kernel,batch,world=None):
        self.kernel=kernel
        p=self.p=kernel.p
        self.world=world
        if world:
            kind,law=world
            if ((kind==1 and (p.d,p.k)!=(3,3)) or (kind==2 and (p.d,p.k)!=(2,1)) or
                (kind==3 and p.d!=p.k) or kind not in (1,2,3) or p.end):raise ValueError("closed layout")
            if kind!=3 and (law is None or law.dtype!=cp.float64 or law.size!=(4 if kind==1 else 11)):
                raise ValueError("closed law")
            self.kind=8 if kind==3 and kernel.cooperative else 6
        else:
            if p.end and p.t>65535:raise ValueError("packed terminal counters unavailable")
            self.kind=4 if p.end else 5
        j=self.job=Job()
        j.batch,j.ticks,j.portal,j.channels,j.classes=batch,p.t,p.gpu.portal,p.d,p.k
        self.width=(kernel.team_layout(batch) if self.kind==8 else kernel.layout(self.kind,batch))["threads"]
        self.core_width=0 if kernel.only else kernel.layout(3,batch)["threads"]
        self.a=kernel.a;self.h=h=kernel.h
        self.raw=cp.empty((batch,1 if world else p.t,p.d),F)
        self.obs=cp.empty_like(self.raw)
        self.drive=cp.empty((*self.raw.shape[:2],32),F)
        self.prepared=None
        j.mix=ptr(kernel.mix)
        if kernel.mix is not None and not world:
            self.prepared=cp.empty((*self.raw.shape[:2],kernel.mix.shape[1]),F)
        j.x=ptr(self.drive if self.prepared is None else self.prepared)
        self.out=cp.empty((batch,p.h,p.k),F)
        self.z=None;self.counts=None
        if self.kind==4:
            self.counts=cp.empty((batch,N),F)
            j.answers=ptr(self.counts)
        else:
            self.reader=cp.ascontiguousarray(cp.vstack([h[:-1]*p.ys,(h[-1]-p.centre@h[:-1])*p.ys+p.y0]).T)
            j.reader=ptr(self.reader);j.answers=ptr(self.out)
            if world:
                enc=self.a[:-1]/p.sd[:,None]
                self.a=cp.vstack([enc,self.a[-1]-p.mu@enc])
                j.encoder=ptr(self.a);j.initial=ptr(self.raw)
                j.world=kind;j.law=ptr(law)
                if kernel.table:
                    if kind!=3:raise ValueError("only categorical feedback can be tabulated")
                    width=max(1,kernel.banks//2)*32
                    self.token_drive=cp.empty((p.k,width),cp.uint32)
                    self.first_drive=cp.empty((batch,width),cp.uint32)
                    j.token_drive=ptr(self.token_drive);j.first_drive=ptr(self.first_drive)
                    check(kernel.lib.prepare_tokens(ct.byref(j),cp.cuda.get_current_stream().ptr))
            else:
                self.z=cp.empty((batch,p.t,64),cp.uint32)
                j.z=ptr(self.z)
                self.decode_width=kernel.layout(7,batch*p.t*p.k)["threads"]
        self.graph=None
    def encode(self):
        p=self.p
        if self.world:x=self.raw
        else:
            cp.subtract(self.raw,p.mu,out=self.obs)
            cp.divide(self.obs,p.sd,out=self.obs)
            x=self.obs
        if self.world:self.kernel.mm(x[:,0],self.a[:-1],self.drive[:,0])
        else:self.kernel.mm(x,self.a[:-1],self.drive)
        cp.add(self.drive,self.a[-1],out=self.drive);cp.tanh(self.drive,out=self.drive)
        if self.prepared is not None:self.kernel.mm(self.drive,self.kernel.mix,self.prepared)
    def run(self):
        self.kernel.launch(self.job,self.kind,self.width)
    def decode(self):
        p=self.p
        if self.kind==4:
            cp.subtract(self.counts,p.centre,out=self.counts)
            self.kernel.mm(self.counts,self.h[:-1],self.out[:,0])
            cp.add(self.out,self.h[-1],out=self.out)
            cp.multiply(self.out,p.ys,out=self.out)
            cp.add(self.out,p.y0,out=self.out)
        elif self.kind==5:
            self.kernel.launch(self.job,7,self.decode_width)
            if p.increment:cp.add(self.out,self.raw,out=self.out)
    def pipeline(self):
        self.encode();self.run();self.decode()
    def capture(self):
        # All buffers are persistent. Replay on the caller's stream.
        sync()
        s=cp.cuda.Stream(non_blocking=True)
        with s:
            self.pipeline()
            s.synchronize()
            s.begin_capture()
            try:self.pipeline()
            finally:self.graph=s.end_capture()
            self.graph.launch(s)
            s.synchronize()
        return self
    def launch(self):
        if self.graph is None:self.pipeline()
        else:self.graph.launch(cp.cuda.get_current_stream())
        return self.out
    def load(self,x):
        if self.world:x=x[:,:1]
        if x.shape!=self.raw.shape:raise ValueError("input layout")
        if isinstance(x,cp.ndarray):cp.copyto(self.raw,x)
        else:self.raw.set(np.ascontiguousarray(x,dtype=np.float32))
    def predict(self,x):
        self.load(x)
        return self.launch().get()

def book_plan(expert,batch,world,remaining):
    """Compare closed-loop rows avoided with complete table construction.
    No input identity or test labels. Price the first row on every request.
    """
    mix=getattr(expert,"mix",None)
    p=expert.p
    if mix is None or not world or world[0]!=3 or p.d!=p.k or p.k<2 or p.end:
        return dict(action="direct",reason="no finite nonlinear feedback mixer")
    banks=mix.shape[1]//32
    words=max(banks//2,1)*32
    # Shape and grid bounds, plus live memory. Bind failure still falls back.
    fixed=4*(p.k+batch)*words
    free=int(cp.cuda.runtime.memGetInfo()[0])+cp.get_default_memory_pool().free_bytes()
    extra=4*(batch*(2*p.d+32+p.t*p.k)+expert.weights[1].size+expert.weights[2].size)
    errors=[]
    if max(p.k,batch)*(words//32)>=2**31:errors.append("CUDA x grid")
    if fixed+extra>free:errors.append("estimated free memory")
    saved=remaining*batch*(p.t-1)
    if saved<=p.k:errors.append("no projected reduction in mixed rows")
    return dict(action="direct" if errors else "table",reason=errors,covered=saved,
                setup_rows=p.k,additional_bytes=fixed)

def bind_service(expert,batch,world,*,remaining=1,history=(),table=None):
    if batch<=0 or remaining<=0:raise ValueError("positive requests and batch required")
    plan=book_plan(expert,batch,world,remaining)
    use=plan["action"]=="table" if table is None else table
    try:
        b=_bind(expert,batch,world,remaining=remaining,history=history,table=use)
    except (OSError,RuntimeError,ValueError,AttributeError,subprocess.CalledProcessError,
            cp.cuda.memory.OutOfMemoryError) as exc:
        if not use or table is not None:raise
        b=_bind(expert,batch,world,remaining=remaining,history=history,table=False)
        plan.update(fallback=type(exc).__name__)
    b.mixer_plan=dict(plan,used_table=b.kernel.table)
    return b

def _bind(expert,batch,world,*,remaining,history,table):
    """Choose a resident readout. A shape-only estimate is used when there
    is no applicable paired timing history. Both variants share the same
    build, packed weights and captured inputs. No benchmark is run on bind.
    """
    if batch<=0 or remaining<=0:raise ValueError("positive requests and batch required")
    if not world or world[0]!=3 or expert.p.k<2:
        return Kernel(expert,only=(6 if world else 4 if expert.p.end else 5) if hasattr(expert,"rule") else 0).bind(batch,world)
    if history:
        # Include any path-specific compilation or switching costs.
        plan=choice.schedule(history,["serial","cooperative"],remaining,probes=["additional_timing"])
        if plan["action"]=="serial":
            b=Kernel(expert,only=6 if table else 0,table=table).bind(batch,world)
            b.readout_plan=plan
            return b
    try:
        kernel=Kernel(expert,cooperative=True,only=8 if hasattr(expert,"rule") else 0,table=table)
        team=kernel.team_layout(batch)
        old=kernel.layout(6,batch)
        classes=expert.p.k
        width=team["threads"]//32
        if not history:
            # Hiding a reduction behind new waves of recurrent work is
            # uncertain. Keep serial in that case, or if no pass is saved.
            serial=classes*old["waves"]
            parallel=math.ceil(classes/width)*team["waves"]
            action="cooperative" if team["waves"]<=old["waves"] and parallel<serial else "serial"
            plan=dict(action=action,estimate="sequential class passes at equal or fewer CTA waves",
                      serial_passes=serial,team_passes=parallel,team_warps=width,
                      serial_waves=old["waves"],team_waves=team["waves"],probe=False)
        b=kernel.bind(batch,world)
        if plan["action"]=="serial":b.kind=6;b.width=old["threads"]
    except (OSError,RuntimeError,ValueError,AttributeError,subprocess.CalledProcessError,
            cp.cuda.memory.OutOfMemoryError) as exc:
        b=Kernel(expert,only=6 if table else 0,table=table).bind(batch,world)
        plan=dict(action="serial",fallback=type(exc).__name__)
    b.readout_plan=plan
    return b

def choose(expert,x,*,remaining,history=(),world=None):
    """Repeated service with matched, caller-observed costs (seconds).
    Use 'generic' and 'resident' rows for the same device, input size and output
    tolerance only. Include compilation in switch.resident on a cold start.
    A single prediction works even when no compilation history is available.
    """
    if remaining<=0:raise ValueError("number of remaining calls")
    def fallback():return expert.predict(x,world)
    if not history or expert.p.end and expert.p.t>65535:return fallback,{"action":"generic"}
    plan=choice.schedule(history,["generic","resident"],remaining,probes=["rebuild"])
    if plan["action"]=="resident":
        try:
            b=bind_service(expert,len(x),world,remaining=remaining)
            b.load(x);b.capture()
            return lambda:b.predict(x),plan
        except (OSError,RuntimeError,ValueError,AttributeError,subprocess.CalledProcessError) as exc:
            plan.update(action="generic",failed=type(exc).__name__)
    return fallback,plan
