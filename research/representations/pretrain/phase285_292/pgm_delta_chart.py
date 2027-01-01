"""Packed actual event source, sparse causal edit replay and readout reuse.

Optional read/patch certificates preserve exact execution even while
candidate/baseline *whole* states disagree. Supports all actual PGM1
templates through indexed direct engine; general owner direct/snapshot
route is semantic fallback, no approximation or portable format change.
"""
from dataclasses import dataclass
from collections import Counter
from bisect import bisect_right
from time import monotonic
from recurrent_answer_trace import Chart as OwnerChart,TraceResult,route_laws
from recurrent_answer_model import signature
from recurrent_raw_context import Memory,MemoryKeys,Event
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from predictive_state_operations import Refused as WorkRefused
from pgm_indexed import Machine,Divergence,Certificate,limbs
from causal_native_package import index

def check(T,K):
    if not T.sealed or not isinstance(K,MemoryKeys)or K.groups or K.schema.wire()!=T.S.wire()or K.schema.G.wire()!=T.S.G.wire()or K.schema.bank.wire()!=T.S.bank.wire():
        raise ValueError("actual same immutable pre-answer source and graph program")

@dataclass(frozen=True)
class Frame:
    token:object
    keys:tuple # first actual occurrence (namespace,raw bytes) identity
    events:tuple # route, tuple of local typed key IDs
    prior_n:int

class PackedTape:
    def __init__(self,T):
        if not T.sealed:raise ValueError("actual complete source tape")
        self.T=T;self.L=T.L;self.A=Arena(T.L);self.frames=[];self.source=T.source_token
        self.original=tuple(T.frames);self.stats=Counter()
        try:
            for f in self.original:
                D={};B=[];E=[]
                for e in f.events:
                    R=T.S.routes[index(e.route,len(T.S.routes))];z=[]
                    if len(R.ports)!=len(e.values):raise ValueError("actual event extent")
                    T.W.charge(1+len(R.ports),kind="actual packed typed event compilation")
                    for p,w in zip(R.ports,e.values):
                        if type(w)is not bytes:raise ValueError("actual observed raw value")
                        k=p.namespace,w;i=D.get(k)
                        if i is None:
                            i=len(B);self.A.add(2+limbs(k));D[k]=i;B.append(k)
                        z.append(i)
                    self.A.add(2+len(z)+sum(limbs(i)for i in z));E.append((e.route,tuple(z)))
                self.A.add(3);self.frames.append(Frame(f.token,tuple(B),tuple(E),f.prior_n))
                self.stats["keys"]+=len(B);self.stats["ports"]+=sum(len(z)for r,z in E);self.stats["events"]+=len(E)
            self.frames=tuple(self.frames);self.stats["frames"]=len(self.frames)
        except BaseException:self.close();raise
    def bind(self,T):
        if self.T is not T or self.source is not T.source_token or not T.sealed or len(T.frames)!=len(self.original)or any(a is not b for a,b in zip(T.frames,self.original)):
            raise ValueError("actual unchanged source chart")
    def close(self):self.A.close();self.frames=();self.original=()

class History:
    def __init__(self):self.cuts=[];self.values=[]
    def append(self,j,v):
        if self.cuts and self.cuts[-1]>=j:raise AssertionError("actual causal slot history")
        self.cuts.append(j);self.values.append(v)
    def at(self,j,default):
        k=bisect_right(self.cuts,j)-1
        return self.values[k]if k>=0 else default

class FrameTrace:
    """One baseline actual effect trace. History has only net writes,
    so no full graph/address copy at any event boundary."""
    def __init__(self,K,f,R,L,W):
        self.L=L;self.A=Arena(L);self.frame=f;self.R=R;self.patches=[];self.H={};self.obs={};self.stats=Counter();M=None
        try:
            M=Machine(K,L,f.keys)
            for j,(r,a)in enumerate(R,1):
                W.charge(1,kind="actual immutable baseline dependency event")
                q=M.consume(r,a);self.A.add(q.cells+1);self.patches.append(q)
                self.stats["point_reads"]+=len(q.dependency.points);self.stats["range_reads"]+=len(q.dependency.ranges)
                self.stats["patch_slots"]+=len(q.changes)
                for k,b,v in q.changes:
                    h=self.H.get(k)
                    if h is None:self.A.add(2+limbs(k));h=History();self.H[k]=h
                    self.A.add(limbs(j)+limbs(v)+2);h.append(j,v)
                self.stats["events"]+=1
            self.patches=tuple(self.patches)
        except BaseException:self.close();raise
        finally:
            if M is not None:M.close()
    def at(self,k,j):
        d=0 if k==("nv",)or k==("nh",)else None
        h=self.H.get(k);return d if h is None else h.at(j,d)
    def terminal(self,K):
        """Load only the final actual nonzero logical slots, never
        re-execute the old operations for a new readout family."""
        M=Machine(K,self.L,self.frame.keys)
        try:
            for k,h in self.H.items():M.S._put(k,h.values[-1])
            M.n=len(self.R);return M
        except BaseException:M.close();raise
    def key(self,K,r):return K.program.spec,K.program.patterns[r.pattern],K.program.modulus,tuple(getattr(r,"bindings",()))
    def cache_row(self,K,r,M,z):
        q=self.key(K,r)
        if q in self.obs:return
        C=readout_certificate(M,self.R,r)
        P=K.program.patterns[r.pattern]
        n=C.cells+limbs(z)+2+len(P.types)+sum(2+len(e.links)+(len(e.alias)if e.alias else 0)for e in P.edges)+limbs(K.program.modulus)+sum(2+len(b.links)for b in getattr(r,"bindings",()))
        try:self.A.add(n)
        except Refused:return
        try:self.obs[q]=(z,C)
        except BaseException:self.A.drop(n);raise
    def unchanged(self,K,reads,stats):
        X=[];I=[];M=None
        try:
            for i,r in enumerate(reads):
                self.L.charge();q=self.key(K,r);p=self.obs.get(q)
                if p is not None:X.append(p[0]);stats["readout_hits"]+=1
                else:I.append(i);X.append(None)
            if I:
                M=self.terminal(K);stats["terminal_loads"]+=1
                A=tuple(reads[i]for i in I);Z=shared_counts(M,self.frame,self.R,A,stats)
                for i,r,z in zip(I,A,Z):
                    X[i]=z;self.cache_row(K,r,M,z);stats["readout_misses"]+=1
            return tuple(r.apply(z)for r,z in zip(reads,X))
        finally:
            if M is not None:M.close()
    def changed(self,K,reads,changed,W,stats):
        M=Machine(K,self.L,self.frame.keys);D=Divergence(self.L)
        try:
            for j,((r,a),q)in enumerate(zip(self.R,self.patches),1):
                W.charge(1,kind="actual chronological dependency edit execution")
                if r not in changed and D.clean(q.dependency):
                    # Every old written value is itself a point dep;
                    # all untouched divergent slots remain unchanged.
                    M.replay(q);stats["patch_events"]+=1
                else:
                    p=M.consume(r,a);stats["executed_events"]+=1
                    touched={k for k,b,v in q.changes};touched.update(k for k,b,v in p.changes)
                    A=Arena(self.L)
                    try:
                        A.add(sum(limbs(k)for k in touched));D.update(lambda k:self.at(k,j),M.S,touched)
                    finally:A.close()
                stats["peak_divergence"]=max(stats["peak_divergence"],len(D.D))
            X=[];I=[]
            for i,r in enumerate(reads):
                self.L.charge();q=self.key(K,r);p=self.obs.get(q)
                if p is not None and D.clean(p[1]):
                    X.append(p[0]);stats["readout_hits"]+=1
                else:I.append(i);X.append(None)
            if I:
                A=tuple(reads[i]for i in I);Z=shared_counts(M,self.frame,self.R,A,stats)
                for i,r,z in zip(I,A,Z):
                    X[i]=z;stats["readout_misses"]+=1
                    if not D.D:self.cache_row(K,r,M,z)
            return tuple(r.apply(z)for r,z in zip(reads,X))
        finally:M.close();D.close()
    def close(self):self.A.close();self.patches=();self.H.clear();self.obs.clear()

def readout_certificate(M,R,r):
    """Complete conservative dependency on actual terminal graph and
    query provider. Whole matching route ranges include unseen rows;
    bindings use actual transported key, live and vertex slots only.
    Source event arguments immutable under this FrameTrace.
    """
    P=M.P.patterns[r.pattern];D=M.S.D;L=M.L;points=set();ranges={("er",e.route)for e in P.edges};I={v for e in P.edges for j,v in e.links};bound=set()
    for b in getattr(r,"bindings",()):
        bound.update(v for v,j in b.links)
        for route,ids in R:
            if route!=b.route:continue
            for v,j in b.links:
                L.charge();k=("k",ids[j]);points.add(k);h=D.get(k)
                if h is not None:
                    k=("l",h);points.add(k);w=D.get(k)
                    if w is not None:points.add(("v",w))
    for v,t in enumerate(P.types):
        if v not in I and v not in bound:ranges.add(("v",)if t is None else ("vt",t))
    L.charge(len(points)+len(ranges)+1)
    return Certificate(frozenset(points),frozenset(ranges))

def shared_counts(M,frame,R,reads,stats):
    from pgm_shared_observer import raw_counts
    # Reconstruct only actual immutable event arguments already retained
    # by the packed tape; no raw provider extraction/replay.
    S=M.snapshot(M.K.schema,frame.token);A=Arena(M.L)
    try:
        # Snapshot and event argument tuple coexist with observer factor
        # bank. Raw byte objects borrowed from the immutable packed tape.
        A.add(S.cells+sum(2+len(a)for r,a in R))
        E=tuple(Event(r,tuple(frame.keys[i][1]for i in a))for r,a in R)
        z,t=raw_counts(M.P,S.state,reads,M.L,events=E,keys=S.keys,schema=M.K.schema)
        for k,v in t.items():
            if k=="seconds":stats["observer_seconds"]+=v
            elif type(v)is int:stats["observer_"+k]+=v
        return z
    finally:A.close()

class DeltaChart:
    """Compatible readout source Chart for actual sealed raw event Tape.
    Routes:
      owner: existing authoritative immutable Graph direct replay;
      indexed: local exact indexed state, no baseline retention;
      patch: optional actual dependency trace and exact sparse edit replay.
    Auto requires a caller full-cost selector (no invented runtime tariff);
    absent justified preference it retains no optional baseline trace.
    """
    def __init__(self,T,K,*,prior_only=False,checkpoints="auto",chooser=None):
        check(T,K)
        if checkpoints not in (True,False,"auto")or type(prior_only)is not bool:raise ValueError("actual source route")
        self.T=T;self.K=K;self.L=T.L;self.W=T.W;self.prior_only=prior_only;self.laws=route_laws(K);self.chooser=chooser
        self.pack=None;self.traces={};self.stats=Counter();self.closed=False;self.cache=checkpoints is True;self.request=checkpoints
        try:self.pack=PackedTape(T)
        except Refused:self.stats["packed_refused"]+=1
        except BaseException:self.close();raise
    def _direct(self,K,f,reads,stats):
        M=Machine(K,self.L,f.keys)
        try:
            R=f.events[:f.prior_n]if self.prior_only else f.events
            for r,a in R:self.W.charge(1,kind="actual indexed direct recurrent event");M.consume(r,a,keep=False)
            z=shared_counts(M,f,R,reads,stats)
            return tuple(r.apply(n)for r,n in zip(reads,z)),len(R)
        finally:M.close()
    def _owner(self,K,f,reads,observer):
        M=Memory(K,self.L,mode="direct")
        try:
            R=f.events[:f.prior_n]if self.prior_only else f.events
            for e in R:self.W.charge(1,kind="actual immutable graph fallback");M.consume(e)
            if observer is None:z=signature(K.program,M.state,reads,self.L,events=R,keys=M.keys,schema=K.schema)
            else:z=tuple(observer(K,M.snapshot(f.token),f,reads,self.L))
            return tuple(z),len(R)
        finally:M.close()
    def drop(self,packed=False):
        for q in self.traces.values():q.close()
        self.traces.clear();self.cache=False
        if packed and self.pack is not None:self.pack.close();self.pack=None
    def close(self):
        self.drop(True);self.closed=True
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def run(self,K,reads,*,observer=None):
        if self.closed:raise ValueError("actual closed source chart")
        check(self.T,K);P=self.pack
        if P is not None:P.bind(self.T)
        A=tuple(reads);U=route_laws(K)
        if len(U)!=len(self.laws):raise ValueError("actual complete route bank")
        C=frozenset(range(len(U)))if K.program.spec!=self.K.program.spec else frozenset(i for i,(a,b)in enumerate(zip(self.laws,U))if a!=b);S=Counter();out=[]
        base=monotonic()
        for i,f0 in enumerate(self.T.frames):
            self.L.charge()
            if self.pack is None or observer is not None:route="owner"
            else:
                f=self.pack.frames[i];R=f.events[:f.prior_n]if self.prior_only else f.events
                if self.request is True and self.cache:route="patch"
                elif self.request=="auto" and self.chooser is not None:
                    # The selector receives actual same-source event/route
                    # geometry and existing retained trace costs. It may
                    # refuse optional routes, not change semantic output.
                    q=self.traces.get(i)
                    route=self.chooser(dict(events=len(R),ports=sum(len(a)for r,a in R),keys=len(f.keys),
                        changed=sum(r in C for r,a in R),readouts=len(A),cached=q is not None,
                        trace_cells=0 if q is None else q.A.n,trace_stats={}if q is None else dict(q.stats),
                        available_cells=self.L.cells-self.L.live,remaining_work=self.L.work-self.L.used))
                    if route not in ("owner","indexed","patch"):raise ValueError("actual full-cost route decision")
                else:route="indexed"
            try:
                if route=="patch":
                    q=self.traces.get(i)
                    if q is None:
                        t=monotonic();q=FrameTrace(self.K,f,R,self.L,self.W)
                        try:self.traces[i]=q
                        except BaseException:q.close();raise
                        self.stats["trace_prepared"]+=1;self.stats["trace_seconds"]+=monotonic()-t
                    if any(r in C for r,a in R):z=q.changed(K,A,C,self.W,S)
                    else:z=q.unchanged(K,A,S);S["unchanged_frames"]+=1
                elif route=="indexed":z,n=self._direct(K,f,A,S);S["executed_events"]+=n
                else:z,n=self._owner(K,f0,A,observer);S["owner_events"]+=n
            except Refused:
                if route=="owner":raise
                # Optional cache/resource failure cannot publish partial
                # candidate rows. Release retained auxiliary packets; replay
                # only THIS frame with exact same actual source and model.
                # All prior completed rows remain complete; work sunk.
                self.drop(True);S["fallback_frames"]+=1
                z,n=self._owner(K,f0,A,observer);S["owner_events"]+=n
            out.append(z);S["frames"]+=1
        S["seconds"]=monotonic()-base;S["trace_cells"]=sum(q.A.n for q in self.traces.values())
        self.stats.update({k:v for k,v in S.items()if type(v)is int})
        return TraceResult(self,K,A,tuple(out),self.prior_only,dict(S,changed_routes=len(C),cache=bool(self.traces)))

