# SPDX-License-Identifier: Apache-2.0
"""Single-card executor for the original hybrid population and compressed heads."""
import ctypes as C
import json
import math
from pathlib import Path
import time
import numpy as np
import cupy as cp

P, I, L = C.c_void_p, C.c_int, C.c_ulonglong
PTR = ("weights plan boxes voltage spikes input filters signs assignment address message syn hidden "
       "commands replay state location ready timing audit decoder answer").split()
INT = "n t w b width emit slots interval loop classes step query_tick first".split()


class Job(C.Structure):
    _fields_ = [(k,P) for k in PTR] + [(k,I) for k in INT] + [("leak",C.c_float)]


class Read(C.Structure):
    _fields_ = [(k,P) for k in ("coeff","scratch","stats")] + [("kind",I),("groups",I),("infer_syn",P)]


class World(C.Structure):
    _fields_ = [(k,P) for k in ("project","law","state")] + [("kind",I),("dims",I)]


def addr(a):
    if a is None:
        return None
    if not a.flags.c_contiguous:
        raise ValueError("non-contiguous device buffer")
    return a.data.ptr


def stream():
    return cp.cuda.get_current_stream().ptr


def wait():
    cp.cuda.get_current_stream().synchronize()


def check(err):
    if err:
        raise RuntimeError("native status %s" % err)


def mapping(original, w, width, block):
    """Preserve the membership of every incoming route, including multiplicity."""
    plan = original[:w].copy()
    if not width and w != len(original):
        raise ValueError("the archived connected graph is indivisible")
    if width and (w % width or block % width):
        raise ValueError("an expert must fit without splitting a CTA")
    ends = np.r_[original[:,1], int(original[-1,1]+original[-1,0])].astype(int)
    contacts = unique = 0
    for i, row in enumerate(plan):
        start, count = int(row[1]), int(row[0])
        row[2] = ends[(i//block)*block] if width>1 else 0
        words = row[4:]
        mask = words & 7
        active = np.flatnonzero(mask)
        source = words >> 3
        if width:
            lo = ends[i//width*width]
            hi = ends[(i//width+1)*width]
            # All distinct incoming routes retain their original masks. Make
            # the ROI cycle explicit even when fewer than 64 slots are used.
            source[active] = lo+(source[active].astype(np.int64)-lo)%(hi-lo)
            taken = set()
            destinations = sorted(range(count),key=lambda k: int(np.count_nonzero(mask & (1<<k))))
            for dst in destinations:
                possible = np.flatnonzero(mask & (1<<dst))
                slot = next((int(x) for x in possible if x not in taken),None)
                if slot is None:
                    raise ValueError("cycle matching unavailable in this route table")
                source[slot]=lo+(start+dst-1-lo)%(hi-lo)
                taken.add(slot)
        dilated = (mask * np.uint32(1+(1<<9)+(1<<18))) & np.uint32(0x100401)
        words[:] = (source<<21) | dilated
        for k in range(count):
            senders=source[(mask & (1<<k))!=0]
            contacts+=len(senders)
            unique+=len(set(map(int,senders)))
    return cp.asarray(plan),dict(incoming_contacts=contacts,distinct_pairs=unique,
                                portal_lanes_per_contact=30,regions=int(ends[w]))


class Bundle:
    def __init__(self, **attrs):
        self.data={}
        self.j=Job()
        for key,value in attrs.items():
            self.bind(key,value)

    def bind(self,key,x):
        if key in PTR:
            self.data[key]=x
            setattr(self.j,key,addr(x))
        else:
            setattr(self.j,key,x)
        return x

    def __getitem__(self,key):
        return self.data.get(key)

    def live(self):
        # Union underlying allocations. A slice retains its entire allocation.
        return sum({x.data.mem.ptr:x.data.mem.size for x in self.data.values() if x is not None}.values())


class Device:
    def __init__(self,seed,build="build"):
        self.build=Path(build)
        self.lib=C.CDLL(str((self.build/"native.so").resolve()))
        f=self.lib
        for name,sig in dict(population_info=[I,I,P],original_data=[C.c_uint,P,P,P],
                             population_call=[P,I,I,P],head_call=[P,I,I,P],read_call=[P,P,P],
                             pages=[P,P,P,P],create_service=[P,I,P],serve=[P,P,I,L],
                             release_service=[P]).items():
            func=getattr(f,name)
            func.argtypes=sig
            func.restype=None if name=="release_service" else I
        props=cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
        self.sms=int(props["multiProcessorCount"])
        self.coop=bool(props["cooperativeLaunch"])
        self.name=props["name"].decode()
        self.cap={mode:[self.info(mode,b) for b in range(1,props["maxThreadsPerBlock"]//32+1)]
                  for mode in range(4)}
        info=self.cap[0][0]
        self.w=info["warps"]
        self.rois=info["regions"]
        self.areas=info["cells"]
        self.seed=int(seed)
        weight=np.empty((self.w,info["stride"]),np.float32)
        self.original=np.empty((self.w,68),np.uint32)
        relay=np.empty(info["plan_words"],np.uint32)
        check(f.original_data(seed,weight.ctypes.data,self.original.ctypes.data,relay.ctypes.data))
        self.weights=cp.asarray(weight)
        self.relay=cp.asarray(relay)
        self.clock=cp.asarray(self.original)
        rng=np.random.default_rng(seed)
        self.signs=cp.asarray(rng.integers(0,2**32,self.w,dtype=np.uint32))
        self.routes={}
        self.constraints=dict(gpu=self.name,sms=self.sms,cooperative=self.coop,
                              capacity=[dict(mode=m,legal_blocks_per_sm=[p["resident"] for p in self.cap[m]],
                                             regs=self.cap[m][0]["regs"],local=self.cap[m][0]["local"]) for m in self.cap],
                              build=json.loads((self.build/"build.json").read_text()))

    def info(self,mode,b):
        out=np.empty(13,np.int32)
        check(self.lib.population_info(mode,b,out.ctypes.data))
        return dict(zip(("resident regs local shared max_threads warps cells stride plan_words regions "
                         "relay_b return_count state_words").split(),map(int,out)),b=b,mode=mode)

    def schedule(self,w,width,loop=0,mode=0,force_pages=False):
        need=(width==0 or bool(loop) or mode>=2)
        if force_pages: mode=1
        candidates=[]
        for a in self.cap[mode]:
            b=a["b"]
            ct=math.ceil(w/b)
            if mode==3:
                if b!=a["relay_b"]: continue
                ct=w//(b-1)
            if width and b%width: continue
            cap=a["resident"]*self.sms
            if not cap: continue
            if mode!=1 and need and (not self.coop or ct>cap): continue
            # Prefer fewest resident waves, exposing spatial concurrency
            # for ONE record before considering throughput over a batch.
            loss=(math.ceil(ct/cap),-min(self.sms,ct),ct*b-w,-a["resident"]*b,ct)
            candidates.append((loss,dict(a,ctas=ct,grid_capacity=cap)))
        if candidates: return min(candidates,key=lambda pair:pair[0])[1]
        if mode==0:
            return self.schedule(w,width,loop,1)
        if mode>=2: return None
        raise RuntimeError("no CTA can hold this expert")

    def widths(self,w):
        legal=sorted({a["b"] for a in self.cap[0] if a["resident"] and not w%a["b"]})
        return [b for b in legal if b>1]

    def weights_for(self,invert):
        w=len(invert)
        weights=self.weights[:w].copy()
        end=self.cap[0][0]["return_count"]
        weights[:,-end:]*=cp.where(invert,-1,1).astype(cp.float32)[:,None]
        return weights

    def job(self,x,width,emit,interval,loop=0,w=None,weights=None,filters=None,
            syn=None,assignment=None,replay=None,address=None,query_tick=0,terminal=False,
            force_pages=False,leak=None,drop=False):
        n,t,d=x.shape
        w=self.w if w is None else w
        if d!=32 or x.dtype!=cp.float32 or not(0<w<=self.w) or interval%emit:
            raise ValueError("encoder, weight or exchange schedule")
        p=self.schedule(w,width,loop,force_pages=force_pages)
        b=p["b"]
        key=(w,width,b)
        if key not in self.routes: self.routes[key]=mapping(self.original,w,width,b)
        plan,route=self.routes[key]
        if drop:
            if width!=1: raise ValueError("deletion control uses isolated warp groups")
            plan=plan.copy()
            plan[:,4:]=0
            route=dict(route,incoming_contacts=0,distinct_pairs=0)
        slots=math.ceil(t/emit)
        z=Bundle(weights=self.weights[:w] if weights is None else weights,plan=plan,
                 input=x,filters=filters,signs=self.signs[:w],assignment=assignment,
                 address=address,query_tick=query_tick,syn=syn,replay=replay,n=n,t=t,w=w,
                 b=b,width=width,emit=emit,slots=slots,interval=interval,loop=loop,first=int(terminal),
                 leak=float(math.exp(-emit/math.sqrt(t)) if leak is None else leak))
        z.p=dict(p,**route,experts=w//width if width else 1,expert_warps=width or w,
                 active_cells=w*self.areas,interval=interval,emit=emit)
        z.bind("message",cp.empty((n,slots,w),cp.float32))
        z.bind("boxes",cp.empty(2*self.rois,cp.uint32))
        if loop:
            if syn is None or (loop==3 and replay is None):
                raise ValueError("missing controller or replay")
            z.bind("commands",cp.zeros((n,slots),cp.uint32))
        z.gy=1 if width==0 or loop else min(n,max(1,p["grid_capacity"]//p["ctas"]))
        z.bind("location",cp.empty((z.gy,p["ctas"]),cp.uint32))
        return z

    def page(self,z,model=None,world=None):
        j=z.j
        words=self.cap[1][0]["state_words"]
        per=4*(32*j.w*words+2*self.rois+2*32*3)
        pool=cp.get_default_memory_pool()
        free=cp.cuda.runtime.memGetInfo()[0]+pool.free_bytes()
        batch=min(j.n,65535,free//per)
        if world is not None and batch<j.n:
            raise MemoryError("split independent worlds before closed-loop launch")
        saved={k:z[k] for k in ("input","message","address","commands","boxes","location")}
        n=j.n
        # Allocation failure can reflect fragmentation rather than live bytes.
        while batch:
            try:
                z.bind("state",cp.empty((batch,j.w,words,32),cp.uint32))
                z.bind("boxes",cp.empty((batch,2,self.rois),cp.uint32))
                z.bind("location",cp.empty((batch,z.p["ctas"]),cp.uint32))
                z.bind("audit",cp.zeros((2,batch,32,3),cp.uint32))
                break
            except cp.cuda.memory.OutOfMemoryError:
                for k in ("state","boxes","location","audit"): z.bind(k,None)
                if world is not None: raise
                batch//=2
        if not batch: raise MemoryError("one paged record")
        z.p.update(page_batch=batch,page_bytes_per_record=per)
        for start in range(0,n,batch):
            j.n=min(batch,n-start)
            if start: z["audit"].fill(0)
            for k in ("input","message","commands","address"):
                if saved[k] is not None: z.bind(k,saved[k][start:start+j.n])
            check(self.lib.pages(C.byref(j),C.byref(model) if model is not None else None,
                                 C.byref(world) if world is not None else None,stream()))
        j.n=n
        z.p["page_live"]=z.live()
        z.p["sms_used"]=int(len(np.unique(z["location"][:min(n,batch)].get())))
        for k,a in saved.items(): z.bind(k,a)
        for k in ("state","audit"): z.bind(k,None)

    def run(self,z):
        if z.p["mode"]==1: self.page(z)
        else:
            check(self.lib.population_call(C.byref(z.j),0,z.gy,stream()))

    def head(self,z,syn):
        z.bind("syn",syn)
        h=z.bind("hidden",cp.empty((z.j.n,z.j.slots,32),cp.float32))
        commands=z["commands"]
        z.bind("commands",None)
        check(self.lib.head_call(C.byref(z.j),-1,0,stream()))
        z.bind("commands",commands)
        return h

    def predict(self,z,model):
        k=model["k"]
        j=z.j
        j.classes=k
        z.bind("answer",cp.empty((j.n,j.slots,k),cp.float32))
        if model["kind"]==3:
            z.bind("syn",model["syn"])
            z.bind("decoder",model["coeff"])
        scratch=cp.empty((j.n,2,k),cp.float32) if model["kind"]==2 else None
        z.scratch=scratch
        return Read(addr(model["coeff"]),addr(scratch),addr(model.get("stats")),
                    model["kind"],model.get("groups",1),addr(model.get("syn")))

    def read(self,z,model):
        m=self.predict(z,model)
        saved=z["commands"]
        z.bind("commands",None)
        check(self.lib.read_call(C.byref(z.j),C.byref(m),stream()))
        z.bind("commands",saved)
        return z["answer"]
