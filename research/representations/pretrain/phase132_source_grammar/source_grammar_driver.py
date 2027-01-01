"""Root source-only, actual bound old DGR ledger -> first persistent state birth.
No heldout or new observer query when FrozenLedger is supplied. Native direct
relaxation is same semantic tied-state family as SLP search; raw-only SLP
following profiles propose rows, never runtime labels. All CP acceptance
uses independently decoded chronology on every original source byte/doc.
"""
from time import perf_counter
START=perf_counter()
import argparse,ctypes as C,json,math,os,resource,sys
from pathlib import Path
from hashlib import sha256
from collections import Counter
import numpy as np
from predictive_state_operations_cli import atomic,atomic_json,nowusage
from predictive_state_operations import Model,Row
from source_grammar_state_search import ByteModel,Refused,Infeasible,Overlay
from phase131_dgr_frozen_ledger import FrozenLedger,meta_source
from dgr_target_ledger import _hard_cap,_head,_remain,export,Unresolved

U=C.c_uint64;I=C.c_int64;P=C.c_void_p;UI=C.c_uint32;D=C.c_double
NIL=(1<<32)-1
class Word(C.Structure):
    _fields_=[("lo",U),("hi",I)]
    def value(self):return (int(self.hi)<<64)|int(self.lo)
class Prep(C.Structure):
    _fields_=[(k,U) for k in ("n","docs","nodes","profiles","postings","peak_named","work","reason")]+[(k,D) for k in ("seconds","build_seconds","profile_seconds","forecast")]
class Fit(C.Structure):
    _fields_=[(k,U) for k in ("n","head","base0","native0","base1","native1","passes","reason")]+[("seconds",D)]
class Stats(C.Structure):
    _fields_=[("lo",Word),("hi",Word)]+[(k,U) for k in ("events","docs","terms","reason","witnesses")]+[("seconds",D)]
assert C.sizeof(Word)==16 and C.sizeof(Prep)==96 and C.sizeof(Fit)==72 and C.sizeof(Stats)==80
def rec(x):
    return {k:v.value() if isinstance(v,Word) else v for k,_ in x._fields_ for v in (getattr(x,k),)}
def ptr(a):
    return P(int(a.ctypes.data))
def sha(x):return sha256(x).hexdigest()
def left(end):return max(0.,end-perf_counter())
def require(end):
    s=left(end)
    if not s:raise Refused("actual source deadline")
    return s

class Work:
    # Actual wall/AS contract, named compile operations only; no fake
    # primitive cost calibration. Native calls have their own receipts.
    def __init__(self,end,cap):self.end=end;self.cap=cap;self.n=0
    def charge(self,n=1,records=None,kind=None):
        require(self.end);self.n+=n

class Native:
    def __init__(self,path,raw,O,L,cap,end):
        self.lib=C.CDLL(str(path));self.cap=cap;self.end=end;self.N=len(raw);self.nd=len(O)-1
        self.raw=np.frombuffer(raw,dtype=np.uint8);self.off=np.asarray(O,dtype=np.uint64)
        self.L=L;self.v=L.targets;self.w=L.upper_prefix;self.nonempty=sum(a<b for a,b in zip(O,O[1:]))
        if len(self.v)!=32*self.N or len(self.w)!=self.N+1:raise ValueError("actual packed ledger extent")
        self.P=np.frombuffer(self.v,dtype=np.uint8);self.pref=np.frombuffer(self.w,dtype=np.uint64)
        if sys.byteorder!="little" or any(a.ctypes.data%8 for a in (self.off,self.P,self.pref)):raise ValueError("actual native aligned little-endian ABI")
        self.handle=None;self.lo=self.hi=self.pred=None
        fn=self.lib
        def bind(name,args,ret=C.c_int):
            f=getattr(fn,name);f.argtypes=args;f.restype=ret
        bind("sg_prep_bound",[U,U],U)
        bind("sg_prepare",[P,U,P,U,P,U,U,D,C.POINTER(Prep)],P)
        bind("sg_close",[P],None);bind("sg_named",[P],U);bind("sg_next",[P,C.POINTER(U)])
        bind("sg_fit",[P,U,P,P,U,U,D,C.POINTER(U),C.POINTER(Fit)])
        bind("sg_direct_fit",[U,U,P,P,U,U,D,C.POINTER(U),C.POINTER(Fit)])
        bind("sg_row",[P,P,U,U,C.POINTER(U),C.c_uint,P,P,D,C.POINTER(Stats)])
        bind("sg_relax2",[P,U,P,U,P,P,P,C.POINTER(U),C.POINTER(U),D,C.POINTER(Stats)])
        bind("sg_replay",[P,U,P,U,P,P,C.c_uint,P,P,D,C.POINTER(Stats)])
        bind("sg_short",[P,U,P,U,P,P,C.POINTER(Word),C.POINTER(Word),D,C.POINTER(Stats)])
    def head(self,extra=0):return _head(self.cap,None,extra=extra)[0]
    def reserve(self):
        # Full all-N independently replayable row scores + exact two-state
        # relaxation predecessor. This reservation precedes cohort choice.
        ext=18*self.N
        self.head(ext)
        self.lo=np.empty(self.N,np.int64);self.hi=np.empty(self.N,np.int64);self.pred=np.empty(2*self.N,np.uint8)
        self.head()
        return ext
    def prepare(self,O,seconds):
        # Source-order whole-doc maximal prefix by actual memory upper.
        # Reserve largest profile numerical scratch too (long double native).
        avail=self.head();ld=C.sizeof(C.c_longdouble)
        def fits(d):return int(self.lib.sg_prep_bound(O[d],d))+ld*O[d]<=avail
        a,b=0,self.nd
        while a<b:
            m=(a+b+1)//2
            if fits(m):a=m
            else:b=m-1
        if not a:return None,dict(reason="no resource-admitted full source doc",requested_docs=0)
        cap=int(self.lib.sg_prep_bound(O[a],a));r=Prep()
        h=self.lib.sg_prepare(ptr(self.raw),self.N,ptr(self.off),self.nd,ptr(self.pref),a,cap,seconds,C.byref(r))
        self.handle=h
        z=rec(r)|dict(requested_docs=a,memory_admitted_prefix_bytes=O[a],named_bound=cap,complete_native=bool(h))
        if h:z["retained_named"]=int(self.lib.sg_named(h))
        self.head()
        return h,z
    def profiles(self):
        if not self.handle:return
        z=(U*3)()
        while True:
            rc=self.lib.sg_next(self.handle,z)
            if rc==1:break
            if rc:raise Refused("profile heap")
            yield tuple(map(int,z))
    def fit(self,key,seconds):
        # key int = grammar following profile; tuple = direct completed
        # document/whole-source profile, used only as resource fallback.
        hist=(U*256)();r=Fit();head=self.head()
        if isinstance(key,tuple):
            a,b=key;rc=self.lib.sg_direct_fit(a,b,ptr(self.raw),ptr(self.P),self.N,head,seconds,hist,C.byref(r))
        else:
            rc=self.lib.sg_fit(self.handle,key,ptr(self.raw),ptr(self.P),self.N,head,seconds,hist,C.byref(r))
        s=rec(r)
        if rc or r.reason:return (),s|dict(complete=False)
        rows=[]
        if r.base0 and r.native0:rows.append(Row(int(r.base0),((int(r.head),int(r.native0)),)))
        if r.base1 and r.native1:
            rows.append(Row(int(r.base1*r.n),tuple((y,int(r.native1*n)) for y,n in enumerate(hist) if n)))
        # Native ABI tickets <=uint64, total <=uint64. More complicated
        # arithmetic is unoffered here, not globally impossible.
        rows=tuple(dict.fromkeys(r for r in rows if r.total<1<<64 and r.extra))
        return rows,s|dict(complete=True,proposed_rows=len(rows))
    def row(self,row,end):
        z=(U*256)()
        for y,v in row.extra:z[y]=v
        if row.total>=1<<64:raise Refused("native ticket width")
        r=Stats();rc=self.lib.sg_row(ptr(self.raw),ptr(self.P),self.N,row.base,z,self.L.bits,ptr(self.lo),ptr(self.hi),require(end),C.byref(r))
        s=rec(r)
        if rc or r.reason or r.events!=self.N:raise Refused(("actual whole-source row interval",s))
        return s
    def relax(self,allow,end):
        r=Stats();cnt=(U*1024)();pen=(U*1024)()
        if allow.dtype!=np.uint8 or allow.shape!=(512,):raise ValueError("actual map domain ABI")
        rc=self.lib.sg_relax2(ptr(self.raw),self.N,ptr(self.off),self.nd,ptr(self.hi),ptr(allow),ptr(self.pred),cnt,pen,require(end),C.byref(r))
        s=rec(r)
        if rc or r.reason or r.events!=self.N or r.docs!=self.nd:raise Refused(("actual full source relaxation",s))
        return s,tuple(map(int,cnt)),tuple(map(int,pen))
    def short(self,end):
        L=(Word*257)();H=(Word*257)();r=Stats()
        rc=self.lib.sg_short(ptr(self.raw),self.N,ptr(self.off),self.nd,ptr(self.lo),ptr(self.hi),L,H,require(end),C.byref(r))
        if rc or r.reason or r.docs!=self.nd or r.events!=self.N-self.nonempty:raise Refused("actual short-memory comparator")
        return tuple(x.value() for x in L),tuple(x.value() for x in H),rec(r)
    def replay(self,cp,old,row,end):
        if cp==old:return dict(lo=0,hi=0,events=self.N,docs=self.nd,terms=0,seconds=0.,reason=0,K=1,persistent_map=False,witnesses=0)
        # Independent physical decoder; actual row equality binds cached
        # per-event score intervals to this exact decoded CP.
        M=Model.read(cp)
        if M.base!=old or M.mode!=1 or not 1<=M.K<=2 or any(len(g)!=1 for g in M.dispatch):raise ValueError("actual byte-state CP")
        labels=[]
        for r in M.rows:
            if r==Row():labels.append(0)
            elif r==row:labels.append(1)
            else:raise ValueError("decoded row not bound to actual R32 score cache")
        table=tuple(M.action(bytes([y])) for y in range(256))
        T=np.asarray(table,dtype=np.uint8).reshape(256*M.K);R=np.asarray(labels,dtype=np.uint8)
        z=Stats();rc=self.lib.sg_replay(ptr(self.raw),self.N,ptr(self.off),self.nd,ptr(self.lo),ptr(self.hi),M.K,ptr(R),ptr(T),require(end),C.byref(z))
        if rc or z.reason or z.events!=self.N or z.docs!=self.nd:raise Refused("actual decoded full source chronology")
        return rec(z)|dict(K=M.K,persistent_map=M.K==2 and len(set(labels))==2 and z.witnesses>0)
    def close(self):
        if self.handle:self.lib.sg_close(self.handle);self.handle=None
        self.P=self.pref=None;self.raw=None;self.lo=self.hi=self.pred=None
        # NumPy exported views released before underlying mmap close.
        self.v.release();self.w.release()

def short_wire(old,row,bos,S):
    # Semantic labels 0 neutral, 1 candidate. Exact all-byte reset map;
    # both default choices physically serialized, unused states removed.
    S=frozenset(S)
    if not S and not bos:return old
    if len(S)==256 and bos:return Model(old,(row,),((0,),),0,(),1).wire()
    rows=(Row(),row) if bos==0 else (row,Row())
    A=[]
    for d in (0,1):
        target=d^bos;other=(1-d)^bos
        keys=tuple(y for y in range(256) if int(y in S)!=d)
        ops=((target,target),) if not keys else ((target,target),(other,other))
        cp=Model(old,rows,ops,0,tuple((bytes([y]),1) for y in keys),1).wire()
        A.append(cp)
    return min(A,key=lambda x:(len(x),x))

def short_control(old,row,lo,hi,bits,cap,end):
    """All 256 predecessor-byte choices + BOS, exact cardinality paid
    envelope for offered constant-map code. Same cardinality/default
    has same physical byte price: one-byte keys and same map ID.
    """
    from predictive_state_operations import uv,blob
    L=sorted(range(256),key=lambda y:(-lo[y],y));H=sorted(range(256),key=lambda y:(-hi[y],y))
    # Reuse actual physical row/map prefix bytes instead of copying the
    # complete retained old CP for every cardinality. One-byte dispatch
    # keys have exactly equal field cost, independent of their values.
    prefix={}
    for bos in (0,1):
        rows=(Row(),row) if bos==0 else (row,Row())
        for d in (0,1):
            target=d^bos;other=(1-d)^bos
            for nonempty in (0,1):
                ops=((target,target),) if not nonempty else ((target,target),(other,other))
                prefix[bos,d,nonempty]=len(Model(old,rows,ops,0,(),1).prefix())
    static_size=len(short_wire(old,row,1,range(256)))
    record=len(blob(bytes([0])))+len(uv(1))
    def size(bos,k):
        if not bos and k==0:return len(old)
        if bos and k==256:return static_size
        A=[]
        for d,n in ((0,k),(1,256-k)):
            A.append(prefix[bos,d,int(bool(n))]+len(uv(0))+len(uv(n))+n*record)
        return min(A)
    val=up=0;best_k=0;best_bos=0;best_size=len(old)
    for bos in (0,1):
        l=lo[256] if bos else 0;h=hi[256] if bos else 0
        for k in range(257):
            require(end);p=size(bos,k)
            if p<=cap:
                fee=(8*(p-len(old)))<<bits
                up=max(up,h-fee)
                if l-fee>val:best_size=p;best_k=k;best_bos=bos;val=l-fee
            if k<256:l+=lo[L[k]];h+=hi[H[k]]
    best=short_wire(old,row,best_bos,L[:best_k])
    if len(best)!=best_size:raise ValueError("actual cardinality code identity")
    return best,dict(lower=val,upper=up,keys=best_k,bos=best_bos,
                     raw_semantic_upper=sum(max(0,x)for x in hi))

class Runner:
    def __init__(self,a,cp,raw,O,source,L,N,cap,end,pass_seconds):
        self.a,self.old,self.raw,self.O,self.source,self.L,self.N= a,cp,raw,O,source,L,N
        self.cap,self.end,self.oldpass=cap,end,pass_seconds;self.bits=L.bits;self.raw_upper=L.raw_upper
        # No retained-old candidate can earn more bytes than whole old
        # source NLL. Actual fee authority, not prior unrelated size cap.
        self.cp_cap=min(a.cp_cap if a.cp_cap is not None else len(cp)+L.raw_upper//(8<<self.bits),
                        len(cp)+L.raw_upper//(8<<self.bits))
        self.best=cp;self.best_record=dict(kind="OFF",raw_lo=0,raw_hi=0,fee=0,paid_lower=0,paid_upper=0,cp_bytes=len(cp),cp_sha256=sha(cp),events=len(raw),docs=len(O)-1)
        self.control_lower=0;self.rows=[];self.fits=[];self.prep={};self.profiles_seen=0;self.proposals_seen=set()
        self.timing={};self.reason="partial finite offers";self.keys=tuple(sorted(set(raw)))
        self.compile_work=0;self.total_branches=0;self.max_row_seconds=0.;self.max_relax_seconds=0.;self.max_replay_seconds=0.
    def fee(self,cp):return (8*(len(cp)-len(self.old)))<<self.bits
    def consider(self,cp,row,kind,end,meta=None):
        if len(cp)>self.cp_cap:return None
        r=self.N.replay(cp,self.old,row,end);self.max_replay_seconds=max(self.max_replay_seconds,r["seconds"])
        fee=self.fee(cp);p=r["lo"]-fee;u=r["hi"]-fee
        rr=dict(kind=kind,raw_lo=r["lo"],raw_hi=r["hi"],fee=fee,paid_lower=p,paid_upper=u,
                cp_bytes=len(cp),cp_sha256=sha(cp),events=r["events"],docs=r["docs"],
                active_row_events=r["terms"],states=r["K"],persistent_map=r["persistent_map"],source_witness_bytes=r["witnesses"],
                replay_seconds=r["seconds"],full_seconds=perf_counter()-START)
        if meta:rr.update(meta)
        if kind=="short":self.control_lower=max(self.control_lower,p)
        if kind=="dynamic":
            rr["kind"]="persistent" if r["persistent_map"] and 0<r["terms"]<len(self.raw) else "dynamic_nonpersistent_or_unused"
        if p>self.best_record["paid_lower"]:
            self.best=cp;self.best_record=rr
            atomic(self.a.out,cp)
            atomic_json(self.a.report+".verified.json",dict(source=self.source,old_cp_sha256=sha(self.old),bits=self.bits,verified=rr))
            print(json.dumps(dict(event="verified",**rr)),flush=True)
        return rr
    def useful(self):
        # Minimal useful birth: paid source incumbent is actually a
        # non-reset persistent map, both states used, stronger than
        # all *evaluated actual* control lower witnesses. Strict control
        # upper comparison reported separately, not silently asserted.
        return self.best_record["kind"]=="persistent" and self.best_record["paid_lower"]>self.control_lower
    def compile(self,row,table,end):
        B=ByteModel(self.old,2,(),lambda:(),(row,),self.bits,keys=self.keys,cap=self.cp_cap)
        a=[0,1]+[0]*(2*len(B.keys))
        for (y,s),g in B.group.items():a[g]=int(table[2*y+s])
        W=Work(end,self.cap);cp=B.compile(tuple(a),W);self.compile_work+=W.n
        return cp
    def maps(self,row,short,root_end):
        # Full source search. Only row choice fixed; all 4 maps over the
        # two memory states are available for every observed byte.
        allow=np.full(512,3,np.uint8);K=set(self.keys)
        for y in range(256):
            if y not in K:allow[2*y]=1;allow[2*y+1]=2
        stack=[(allow,self.L.raw_upper)];unresolved=None;active=None;seen=set();visited=pruned=tried=0;root_upper=None
        witnesses=Counter();start=perf_counter()
        def maxu(a,b):return b if a is None else a if b is None else max(a,b)
        while stack:
            # Subsequent branch admission from observed native relaxation
            # plus decoded full replay time; no fixed branch-count menu.
            forecast=self.max_relax_seconds+self.max_replay_seconds
            if forecast and left(root_end)<forecast:break
            D,parent=stack.pop();active=parent
            if parent<=self.best_record["paid_lower"]:pruned+=1;active=None;continue
            try:
                z,Ct,Pen=self.N.relax(D,root_end);self.max_relax_seconds=max(self.max_relax_seconds,z["seconds"])
                self.total_branches+=1;visited+=1
                U=min(parent,z["hi"],self.L.raw_upper);active=U
                if root_upper is None:root_upper=U
                if U<=self.best_record["paid_lower"]:pruned+=1;active=None;continue
                # Choose coherent all-use map proposal by exact suffix
                # loss penalties of the relaxed best path; counts/ties
                # only order proposals and branch cells.
                tab=[];conflict=None
                for j,m in enumerate(D):
                    dest=[t for t in (0,1) if int(m)&(1<<t)]
                    t=min(dest,key=lambda t:(Pen[2*j+t],-Ct[2*j+t],t!=(j&1),t))
                    tab.append(t)
                    if len(dest)==2:
                        c0,c1=Ct[2*j:2*j+2];p0,p1=Pen[2*j:2*j+2]
                        # Max conflicting unavoidable relaxed continuation
                        # penalty, then observed disagreement/support.
                        key=(min(p0,p1),min(c0,c1),c0+c1,-j)
                        if conflict is None or key>conflict[0]:conflict=(key,j,t)
                code=bytes(tab)
                if code not in seen:
                    cp=self.compile(row,tab,root_end);tried+=1
                    if len(cp)<=self.cp_cap:
                        rr=self.consider(cp,row,"dynamic",root_end,dict(row_bytes=len(row.wire()),short_paid_upper=short["upper"]))
                        if rr is not None:
                            witnesses[rr["kind"]]+=1
                            if rr["kind"]=="persistent":
                                rr["strictly_above_same_row_short_upper"]=rr["paid_lower"]>short["upper"]
                                # Update classified verified receipt if this
                                # is the actual best CP (already replayed).
                                if rr["cp_sha256"]==self.best_record["cp_sha256"]:
                                    self.best_record=rr
                                    atomic_json(self.a.report+".verified.json",dict(source=self.source,old_cp_sha256=sha(self.old),bits=self.bits,verified=rr))
                    seen.add(code)
                if U<=self.best_record["paid_lower"]:pruned+=1;active=None;continue
                if conflict is None:
                    # Singleton domain; actual upper may still overlap best.
                    unresolved=maxu(unresolved,U);active=None;continue
                if self.useful():
                    unresolved=maxu(unresolved,U);active=None;break
                _,j,t=conflict
                A=D.copy();B=D.copy();A[j]=1<<t;B[j]=1<<(1-t)
                # Complete disjoint cover; keep active bound until both
                # children stored, then prioritize preferred actual demand.
                stack.append((B,U));stack.append((A,U));active=None
            except (Refused,Unresolved,MemoryError):
                unresolved=maxu(unresolved,active);active=None;break
        for _,u in stack:unresolved=maxu(unresolved,u)
        if active is not None:unresolved=maxu(unresolved,active)
        return dict(root_raw_upper=root_upper,remaining_paid_upper=unresolved,
                    complete=unresolved is None,branches=visited,pruned=pruned,tried=tried,
                    witnesses=dict(witnesses),seconds=perf_counter()-start)
    def row_job(self,row):
        # Same measured old reference pass as first unverified full-source
        # trial cost proxy. Once observed row/DP/replay cost exists, use it
        # for the subsequent resource admission; proxy is not a wall proof.
        reserve=self.max_relax_seconds+self.max_replay_seconds or self.oldpass
        if left(self.end)<=reserve:raise Refused("reserve full actual state trial")
        t=perf_counter();row_end=min(self.end-reserve,t+max(self.oldpass,self.max_row_seconds))
        if left(row_end)<=0:raise Refused("reserve full row/state trial")
        r=self.N.row(row,row_end);self.max_row_seconds=max(self.max_row_seconds,r["seconds"])
        l,h,S=self.N.short(self.end)
        cp,sc=short_control(self.old,row,l,h,self.bits,self.cp_cap,self.end)
        cr=self.consider(cp,row,"short",self.end,dict(row_bytes=len(row.wire())))
        if cr is None:raise ValueError("actual short physical comparator")
        if cr["paid_lower"]<sc["lower"] or cr["paid_upper"]>sc["upper"]:raise ValueError("actual paid short interval replay")
        # One declared reference-pass-cost slice for a finite tied row
        # search, measured on this job; unvisited maps remain unresolved.
        local=min(self.end,perf_counter()+max(self.oldpass,self.max_relax_seconds+self.max_replay_seconds))
        z=self.maps(row,sc,local)
        self.rows.append(dict(row_bytes=len(row.wire()),row_terms=len(row.extra),full_row=r,
                              short=dict(sc,verified=cr),search=z,seconds=perf_counter()-t))
    def run(self,prep_budget):
        if left(self.end)<=self.oldpass:raise Refused("reserve actual complete full-source trial")
        self.prep["reserved_full_score_bytes"]=self.N.reserve()
        h,z=self.N.prepare(self.O,min(prep_budget,left(self.end)-self.oldpass));self.prep.update(z)
        print(json.dumps(dict(event="prepared",**self.prep)),flush=True)
        # Source structural profile priority by actual full old NLL
        # upper at repeated-block continuation positions. No score labels
        # choose cohort. If grammar construction refuses, direct
        # whole-source/doc profiles are source-order resource fallback.
        if h:
            offers=((k,n,u) for k,n,u in self.N.profiles())
        else:
            offers=(( (a,b),b-a,0) for a,b in zip(self.O,self.O[1:]) if b>a)
        for key,n,u in offers:
            reserve=(self.max_row_seconds+self.max_relax_seconds+self.max_replay_seconds) or self.oldpass
            if left(self.end)<=reserve:break
            self.profiles_seen+=1
            # One measured original reference pass caps any speculative
            # fit before it produces an actual full-source candidate.
            rows,f=self.N.fit(key,min(self.oldpass,left(self.end)-reserve))
            self.fits.append(dict(profile_count=n,potential_ticks=u,**{k:v for k,v in f.items() if k not in ("head","base0","native0","base1","native1")}))
            for row in rows:
                w=row.wire()
                if w in self.proposals_seen:continue
                self.proposals_seen.add(w)
                if len(w)>self.cp_cap-len(self.old):continue
                try:self.row_job(row)
                except (Refused,Unresolved,MemoryError):
                    self.reason="actual row/trial resource refusal"
                    if left(self.end)<=reserve:break
                if self.useful():self.reason="first verified paid persistent state birth";return
            if left(self.end)<=reserve:break
        # No claim all source-derived row programs/capacities exhausted.
        if self.reason=="partial finite offers":self.reason="budget or finite offered profile frontier settled; broader unoffered"

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--base",required=True);p.add_argument("--raw",required=True);p.add_argument("--meta","--metadata",dest="meta",required=True)
    a0=p.add_mutually_exclusive_group(required=True);a0.add_argument("--ledger-root");a0.add_argument("--target-lib")
    p.add_argument("--lib",required=True);p.add_argument("--out",required=True);p.add_argument("--report",required=True)
    p.add_argument("--memory",type=int,required=True);p.add_argument("--seconds",type=float,required=True)
    p.add_argument("--bits",type=int,default=35);p.add_argument("--cp-cap",type=int);p.add_argument("--prep-seconds",type=float)
    a=p.parse_args()
    if not math.isfinite(a.seconds)or a.seconds<=0 or a.prep_seconds is not None and (not math.isfinite(a.prep_seconds)or a.prep_seconds<=0):raise ValueError("actual resource contract")
    cap=_hard_cap(a.memory,None);end=START+a.seconds
    cp=Path(a.base).read_bytes()
    if not cp.startswith((b"DGR1",b"DPR1"))or a.cp_cap is not None and a.cp_cap<len(cp):raise ValueError("old physical DGR")
    atomic(a.out,cp);R=None;L=None;N=None;source=None;failure=None;ledger_seconds=0.
    try:
        raw,O,source=meta_source(a.raw,a.meta);t=perf_counter()
        if a.ledger_root:
            L=FrozenLedger(a.ledger_root,cp,raw,O)
            oldpass=float(L.receipt["total_seconds"])
        else:
            L=export(a.target_lib,cp,raw,O,cap,require(end),prefix_bits=a.bits,physical_limit=cap)
            oldpass=perf_counter()-t
        L.bind(cp,raw,O);L.require_complete(prefix=True)
        if not math.isfinite(oldpass)or oldpass<=0 or L.bits!=a.bits:raise ValueError("actual old receipt/precision")
        ledger_seconds=perf_counter()-t
        N=Native(a.lib,raw,O,L,cap,end)
        R=Runner(a,cp,raw,O,source,L,N,cap,end,oldpass)
        atomic_json(a.report+".verified.json",dict(source=source,old_cp_sha256=sha(cp),bits=L.bits,verified=R.best_record))
        R.run(a.prep_seconds if a.prep_seconds is not None else oldpass)
    except (Refused,Unresolved,MemoryError) as e:
        failure=str(e)
    finally:
        if N is not None:N.close()
        if L is not None:L.close()
    report=dict(scope="actual TRAIN retained-old DGR deterministic first-state birth; no validation",
                source=source,old_cp_sha256=sha(cp),old_cp_bytes=len(cp),bits=a.bits,
                as_limit=cap,ledger_bind_seconds=ledger_seconds,full_seconds=perf_counter()-START,
                status="partial" if failure or R is not None else "refused",failure=failure,usage=nowusage())
    if R is not None:
        report.update(dict(reason=R.reason,prep=R.prep,profiles_seen=R.profiles_seen,proposed_unique_rows=len(R.proposals_seen),
                           profile_fits=R.fits,rows=R.rows,branches=R.total_branches,compile_work=R.compile_work,
                           verified=R.best_record,actual_cp_cap=R.cp_cap,old_pass_cost_proxy=R.oldpass,
                           global_retained_old_upper=R.raw_upper,cp_bytes=len(R.best)))
        # CP already atomically published only after full verified replay.
        # On a watchdog, require the matching verified sidecar hash.
    atomic_json(a.report,report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("rows","profile_fits")}),flush=True)

if __name__=="__main__":main()
