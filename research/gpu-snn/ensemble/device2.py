# SPDX-License-Identifier: Apache-2.0
"""Second series GPU executor. Use a separate shared object and a six-word LIF bank."""
import ctypes as C
import numpy as np
import cupy as cp
from device import Device, check, stream
from routes2 import make


class Array(Device):
    def __init__(self,seed,build="build2"):
        super().__init__(seed,build)
        self.lib.initial_decay.restype=C.c_float
        self.decay=float(self.lib.initial_decay())
        self.groups=self.cap[0][0]["return_count"]//32
        self.graphs={}
        self._logical=0

    def population(self,requested=None):
        if requested is not None:
            if not 1<=requested<=self.w: raise ValueError("outside source population")
            return int(requested)
        # Last complete CTA's worth of tail choices. Prefer as many equal
        # expert factors as the device actually supports, then retain cells.
        limit=max(p["b"] for p in self.cap[0] if p["resident"])
        return max(range(max(1,self.w-limit+1),self.w+1),
                   key=lambda w:(len(self.widths(w)),w))

    def schedule(self,w,width,loop=0,mode=0,force_pages=False):
        if not width and self._logical:
            # Global mailboxes do not remove the within-expert CTA constraint.
            return super().schedule(w,self._logical,1,mode,force_pages)
        return super().schedule(w,width,loop,mode,force_pages)

    def job(self,x,width,emit,interval,w=None,link="local",donors=None,**kw):
        if w is None or link=="archive":
            return super().job(x,width,emit,interval,w=w,**kw)
        kw.update(emit=emit,interval=interval)
        global_boxes=link!="local"
        gpu_width=0 if global_boxes else width
        self._logical=width if global_boxes else 0
        try:
            p=self.schedule(w,gpu_width,kw.get("loop",0),force_pages=kw.get("force_pages",False))
            b=p["b"]
            key=(w,width,b,link,None if donors is None else donors.tobytes())
            if key not in self.graphs:
                a,stats=make(self.original,w,width,b,link,donors)
                self.graphs[key]=cp.asarray(a),stats
            self.routes[(w,gpu_width,b)]=self.graphs[key]
            # The phase-one ABI used mode 3 for a prerecorded payload.
            # All transmitted controls here are computed online; allocate
            # their common live-controller buffers, then select the routing.
            control=kw.get("loop",0)
            if control: kw["loop"]=2
            z=super().job(x,gpu_width,w=w,query_tick=max(1,width),**kw)
            z.j.loop=control
        finally:
            self._logical=0
        if z.j.loop:
            if not width: raise ValueError("addressed return requires partition")
            z.bind("commands",cp.zeros((z.j.n,z.j.slots,32),cp.uint32))
        z.p.update(experts=w//width if width else 1,expert_warps=width or w,
                   link=link,global_boxes=global_boxes,route_bytes=z["plan"].nbytes,
                   active_cells=w*self.areas)
        return z

    def page(self,z,model=None,world=None):
        j=z.j
        words=self.cap[1][0]["state_words"]
        per=4*(32*j.w*words+2*self.rois+2*32*6)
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
                z.bind("audit",cp.zeros((2,batch,32,6),cp.uint32))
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

