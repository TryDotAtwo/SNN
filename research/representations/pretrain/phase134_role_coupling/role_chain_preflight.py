"""Compact causal prefix-chain role graph preflight and source packets.

Exact same RLC1 latent law. All-handle parity uses triangular GF(2)
coordinate transform, not expansion of every historical argument list.
Absolute old target endpoints only; no counterpart query, no raw loader
until the owner's explicit CLI. Source graph views are ephemeral.
"""
from fractions import Fraction as F
from collections import Counter,OrderedDict
from array import array
from heapq import heappush,heappop,merge
from weakref import ref
from math import inf
from pathlib import Path
import hashlib,json,os,resource,sys,struct,math
from time import perf_counter
from predictive_state_operations import Refused,ticks
from latent_role_program import Model,Op,role_sign,mean_interval,target_query_only_box
from causal_native_package import u,blob

def negflip(S,j):
    if j<0:return
    if j in S:S.remove(j)
    else:S.add(j)
def parity(A):
    S=set()
    for j in A:negflip(S,j)
    return S
def target_char(G,i):
    return tuple(sorted(parity((i,int(G.chain[i])))))if G.all else(i,)
def operation_char(G,i):
    p=int(G.parent[i])
    if p<0:return ()
    return tuple(sorted(parity((i,int(G.chain[i]),p))))if G.all else(i,p)
def prior_parents(G,i):
    p=int(G.parent[i])
    if p<0:return ()
    return tuple(sorted(parity((int(G.chain[i]),p))))if G.all else(p,)

def occurrences(Y,y):
    w=bytes((y,));i=Y.find(w)
    while i>=0:
        yield i;i=Y.find(w,i+1)
def relevant_roles(G,M):
    R=M.roles[0]
    if not R.strength:return iter(())
    return merge(*(occurrences(G.S.Y,y)for y in R.pair))
def magnitude(G,M,i):
    """Same target-only upper as latent_role_program, with exact
    saturation check directly on current positive R32 lower dyadic."""
    R=M.roles[0];S=G.S.S;t=int(G.S.pos[i]);P=getattr(S,"packet",None)
    if P is not None:
        (m,e),_=P.pair(t)
        if not m:raise Refused("actual positive target endpoint missing")
        k=-e-1;b=m.bit_length()-1
        if b<k or b==k and m==1<<k:return R.strength
        p=F(m<<e)if e>=0 else F(m,1<<-e)
        if not 0<p<=1:raise ValueError("actual old target lower")
        return R.strength*min(F(1),(1-p)/p)
    d=int(G.S.doc[i]);j=t-S.O[d];a,b=target_query_only_box(R,G.S.Y[i],S.interval(d,j));return max(abs(a),abs(b))

class Normal:
    """Quotient by actual factor character span. Each called transformed
    row has unique latest pivot, so implicit substitution requires no
    upfront dense factor basis. Cache only actual normal forms fitting
    remaining named capacity; eviction never changes semantics."""
    def __init__(self,G):
        self.owner=ref(G);self.cache=OrderedDict();self.entries=0
    def evict(self,maximum):
        while self.cache and self.entries>max(0,maximum):
            k,A=self.cache.popitem(last=False);self.entries-=len(A)+1
    def row(self,G,i,W,cap,live):
        if self.owner()is not G:raise ValueError("actual role graph identity")
        A=self.cache.get(i)
        if A is not None:
            self.cache.move_to_end(i)
            if live+len(A)>cap:raise Refused("actual cached role normal row cap")
            self.evict(cap-live-len(A));return set(A)
        S=set(target_char(G,i));H=[-j for j in S if G.parent[j]>=0]
        from heapq import heapify
        heapify(H)
        while H:
            j=-heappop(H)
            if j not in S:continue
            S.remove(j)
            for k in prior_parents(G,j):
                negflip(S,k)
                if k in S and G.parent[k]>=0:heappush(H,-k)
            z=len(S)+len(H)+live
            if z>cap:raise Refused("actual sparse role normal form cap")
            self.evict(cap-z);W.charge(1+len(prior_parents(G,j)),z+self.entries,"actual implicit causal parity reduction")
        if len(S)+live>cap:raise Refused("actual neutral quotient row cap")
        self.evict(cap-live-2*len(S)-1)
        if self.entries+live+2*len(S)+1<=cap:
            A=tuple(sorted(S));self.cache[i]=A;self.entries+=len(A)+1
        return S


class ChainRank:
    """One generator-synchronous rank/necessary query support hook.
    Exact min-weight information set by descending actual h then
    greedy quotient matroid. Provenance is optional: if its named
    cap fails, retain rank upper and request all informative roles,
    never falsely omit a query. Last result private, aggregate only
    returned to the proposal generator."""
    def __init__(self,physical=None):
        self.normal=None;self.last=None;self.physical=physical
    def __call__(self,G,M,W,bits,records):
        self.last=None
        if len(M.roles)!=1 or len(M.ops)!=1 or M.ops[0].tag!=0 or len(M.ops[0].data)!=1 or M.ops[0].data[0][0]!=(0,)or M.roles[0].call.selectors[0].fold is not None:
            raise ValueError("actual one pure chain monomial offer")
        Y=G.S.Y;R=M.roles[0];k=sum(Y.count(bytes((y,)))for y in R.pair)if R.strength else 0;scale=1<<bits
        # This counts source occurrence entries, not heap/RSS. Actual
        # hard AS and physical check remain separately authoritative.
        if self.physical is not None:
            head=max(0,self.physical.cap-self.physical.extent());records=min(records,head//array('Q').itemsize)
        fallback=min(k,G.called)*scale
        if self.normal is None or self.normal.owner()is not G:self.normal=Normal(G)
        C=self.normal;C.evict(max(0,records-3*k))
        if 3*k>records:return dict(raw_upper=fallback,bits=bits,complete=False,reason="actual informative role packet cap",observed_rank=None,query_complete=False)
        sat=[];rest=[]
        try:
            for i in relevant_roles(G,M):
                h=magnitude(G,M,i)
                if h==R.strength:sat.append((h,i))
                else:rest.append((h,i))
                W.charge(1,3*k+C.entries,"actual paired role upper moment")
            rest.sort(key=lambda z:(-z[0],z[1]))
            if len(sat)+len(rest)!=k:raise AssertionError("actual paired source count")
            from itertools import chain
            basis={};prov={};query=set();rank=0;row_entries=prov_entries=0;exact_query=True
            cost=Counter()
            def live():return 3*k+row_entries+prov_entries+len(query)
            def discard_provenance():
                nonlocal exact_query,prov_entries
                prov.clear();query.clear();prov_entries=0;exact_query=False
            for h,i in chain(sat,rest):
                # Keep actual normal row; if provenance blocks the
                # needed row route, drop only optional provenance.
                try:v=C.row(G,i,W,records,live())
                except Refused:
                    if not exact_query:raise
                    discard_provenance();v=C.row(G,i,W,records,live())
                pset={i}if exact_query else None
                while v:
                    p=max(v);r=basis.get(p)
                    if r is None:break
                    extra=len(v)+len(r)+(0 if pset is None else len(pset)+len(prov[p]))
                    C.evict(records-live()-extra)
                    if live()+extra>records and exact_query:
                        discard_provenance();pset=None;extra=len(v)+len(r)
                    if live()+extra>records:raise Refused("actual quotient elimination cap")
                    W.charge(extra,live()+C.entries+extra,"actual weighted quotient matroid")
                    v.symmetric_difference_update(r)
                    if pset is not None:pset.symmetric_difference_update(prov[p])
                if not v:
                    rank+=1;cost[h]+=1
                    if pset is not None:
                        C.evict(records-live()-len(pset))
                        if live()+len(pset)>records:discard_provenance()
                        else:query.update(pset)
                    continue
                extra=len(v)+(0 if pset is None else len(pset))
                C.evict(records-live()-2*extra)
                if live()+2*extra>records and exact_query:
                    discard_provenance();pset=None;extra=len(v)
                if live()+2*extra>records:raise Refused("actual quotient basis cap")
                p=max(v);basis[p]=frozenset(v);row_entries+=len(v)
                if pset is not None:prov[p]=frozenset(pset);prov_entries+=len(pset)
            raw=min(fallback,rank*scale)
            for h,n in cost.items():W.charge(1,live()+C.entries,"actual information-set log tariff")
            raw=min(raw,sum(n*ticks(1+h,bits)[1]for h,n in cost.items()))
            # Release optional basis/provenance before private packet.
            basis.clear();prov.clear();C.evict(max(0,records-4*k-len(query)))
            if not rank:Q=()
            else:
                if 3*k+(len(query)if exact_query else k)>records:
                    return dict(raw_upper=raw,bits=bits,complete=True,observed_rank=rank,query_complete=False,reason="actual query packet cap")
                if self.physical is not None:self.physical.admit(8*(len(query)if exact_query else k))
                Q=array('Q',sorted(query))if exact_query else array('Q',relevant_roles(G,M))
            self.last=(ref(G),R.pair,R.strength,Q,exact_query or not rank)
            return dict(raw_upper=raw,bits=bits,complete=True,processed=G.called,observed_rank=rank,
                        forbidden_rank=G.called-rank,query_complete=True,query_exact=exact_query or not rank,
                        necessary_query_upper=len(Q),paired=k,scope="actual compact transformed quotient rank and weighted information-set upper")
        except (Refused,MemoryError)as e:
            C.evict(0)
            return dict(raw_upper=fallback,bits=bits,complete=False,reason=type(e).__name__,observed_rank=None,query_complete=False,paired=k)
    def get(self,G,M):
        R=self.last
        if R is None or R[0]()is not G or R[1]!=M.roles[0].pair or R[2]!=M.roles[0].strength:return None
        return R[3],R[4]

def source_tail(M):
    q=u(len(M.ops))+b"".join(blob(x.wire())for x in M.ops)+u(len(M.roles))+b"".join(blob(x.wire())for x in M.roles)
    if 4+len(u(len(M.old)))+len(q)!=M.payload_bytes:raise AssertionError("actual complete physical role fee")
    return q
def source_model(old,tail):return Model.read(b"RLC1"+blob(old)+tail)

class PrivateStore:
    """One compact actual graph packet per generator graph, no
    repeated raw scan or old CP duplication. Named disk contract,
    real statvfs/write/fsync; private paths never public report."""
    def __init__(self,root,cap):
        self.root=Path(root);self.cap=cap;self.used=0;self.graphs=[];self.offers=[];self.last=None
        self.root.mkdir(parents=False,exist_ok=False,mode=0o700)
    def admit(self,n):
        D=os.statvfs(self.root)
        if self.used+n>self.cap or D.f_bavail*D.f_frsize<n:raise Refused("actual private role packet disk cap")
    def atomic(self,name,parts,n):
        self.admit(n);p=self.root/name;q=p.with_name(p.name+".part");H=hashlib.sha256();z=0
        try:
            fd=os.open(q,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            with os.fdopen(fd,"wb")as f:
                for v in parts:
                    if f.write(v)!=len(v):raise OSError("actual short private role packet")
                    H.update(v);z+=len(v)
                if z!=n:raise AssertionError("actual private role packet extent")
                f.flush();os.fsync(f.fileno())
            os.replace(q,p)
        except BaseException:q.unlink(missing_ok=True);raise
        self.used+=z;return dict(file=name,bytes=z,sha256=H.hexdigest())
    def graph(self,G):
        if self.last is not None and self.last[0]()is G:return self.last[1]
        n=G.S.N;j=len(self.graphs);A=(G.S.pos,G.parent,G.chain)
        if sys.byteorder!="little"or any(x.itemsize!=8 or len(x)!=n for x in A):raise ValueError("actual compact role graph ABI")
        V=tuple(memoryview(x).cast('B')for x in A)
        try:r=self.atomic(f"graph-{j}.bin",V,24*n)
        finally:
            for v in V:v.release()
        r.update(id=j,roles=n,calls=G.called,all_handles=G.all);self.graphs.append(r);self.last=ref(G),j;return j
    def offer(self,O,Q,exact_queries):
        G=O.graph;j=self.graph(G);i=len(self.offers);M=O.model
        A=Q if isinstance(Q,array)and Q.typecode=='Q'else array('Q',Q)
        if A.itemsize!=8:raise ValueError("actual private role query index ABI")
        V=memoryview(A).cast('B')
        try:r=self.atomic(f"query-{i}.bin",(V,),8*len(A))
        finally:V.release()
        x=dict(graph=j,model=source_tail(M).hex(),static=source_tail(O.static).hex(),
               latest=None if O.latest is None else source_tail(O.latest).hex(),query=r,query_exact=exact_queries,
               query_count=len(A),pair=M.roles[0].pair,upper_ticks=O.upper_ticks,extra_cp_bytes=M.payload_bytes,
               meta=O.meta)
        # Actual per-offer manifest checkpoint, no leading giant list
        # in memory. The small retained aggregate tracks completion.
        z=(json.dumps(x,separators=(',',':'),default=str)+"\n").encode()
        try:w=self.atomic(f"offer-{i}.json",(z,),len(z))
        except BaseException:
            (self.root/r["file"]).unlink(missing_ok=True);self.used-=r["bytes"];raise
        self.offers.append(w);return i
    def finish(self,source,old,bits,status):
        d=dict(source=source,old_sha256=hashlib.sha256(old).hexdigest(),old_bytes=len(old),bits=bits,
               graphs=self.graphs,offers=self.offers,status=dict(status),scope="private actual complete compact provider packets; no counterpart query or paid acceptance")
        z=(json.dumps(d,separators=(',',':'))+"\n").encode()
        return self.atomic("manifest.json",(z,),len(z))

