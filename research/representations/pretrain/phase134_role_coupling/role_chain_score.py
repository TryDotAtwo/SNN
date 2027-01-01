"""Load private compact role graph offers; exact source fit/score.

No raw loader or observer query; caller binds existing frozen TRAIN
source and PairLedger. Same RLC1 installed model. Never infer a
counterpart probability from actual target alone except directed box.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from array import array
from bisect import bisect_left,bisect_right
from collections import defaultdict
from heapq import heappush,heappop
from pathlib import Path
import mmap,os,sys,hashlib,json
from latent_role_program import (Model,Op,Limits,Posterior,Component,role_sign,
    mean_interval,target_query_only_box,parity_set)
from role_chain_preflight import source_model,source_tail
from predictive_state_operations import Refused,ticks
from phase131_dgr_frozen_ledger import source_identity
from pst_structured_memory_model import INVALID
from pst_memory_bridge import FIELDS

def check_file(root,r):
    p=Path(root)/r["file"]
    if p.parent!=Path(root)or p.name!=r["file"]:raise ValueError("actual private packet relative name")
    with p.open("rb")as f:
        if os.fstat(f.fileno()).st_size!=r["bytes"]or hashlib.file_digest(f,"sha256").hexdigest()!=r["sha256"]:
            raise ValueError("actual private compact packet identity")
    return p

class GraphPacket:
    """Actual previously compiled source graph. mmap 24 bytes/role,
    position + parent head + previous writer chain. One complete
    source provenance and independent final decoded rebind."""
    def __init__(self,root,r,raw,O,W=None):
        if sys.byteorder!="little":raise ValueError("actual compact graph ABI")
        self.raw=raw;self.O=tuple(O);self.N=r["roles"];self.called=r["calls"];self.all=r["all_handles"];self.m=None;self.V=[]
        if type(self.N)is not int or self.N<1 or r["bytes"]!=24*self.N or type(self.called)is not int or not 0<=self.called<=self.N:
            raise ValueError("actual compact graph extent")
        p=check_file(root,r)
        with p.open("rb")as f:self.m=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
        try:
            for k,c in enumerate(('Q','q','q')):
                v=memoryview(self.m)[8*self.N*k:8*self.N*(k+1)].cast(c).toreadonly();self.V.append(v)
            self.pos,self.parent,self.chain=self.V
            self.validate(W)
        except BaseException:self.close();raise
    def validate(self,W):
        d=0;start=0;last=-1;calls=0
        for i,(t,p,q)in enumerate(zip(self.pos,self.parent,self.chain)):
            if t<=last or not 0<=t<len(self.raw):raise ValueError("actual chronological role targets")
            while t>=self.O[d+1]:d+=1;start=i
            if t==self.O[d]or any(v!=-1 and not start<=v<i for v in(p,q)):raise ValueError("actual source reset/early handle chronology")
            last=t;calls+=p>=0
            if W is not None:W.charge(1,kind="actual compact graph provenance/chronology")
        if calls!=self.called:raise ValueError("actual graph call count")
    def byte(self,i):return self.raw[self.pos[i]]
    def doc(self,i):return bisect_right(self.O,self.pos[i])-1
    def close(self):
        self.pos=self.parent=self.chain=None
        for v in self.V:v.release()
        self.V.clear()
        if self.m is not None:self.m.close();self.m=None
    def __enter__(self):return self
    def __exit__(self,*_):self.close()

class QueryPacket:
    def __init__(self,root,r,G,M,W=None):
        p=check_file(root,r);self.m=None;self.ids=None
        if r["bytes"]%8:raise ValueError("actual uint64 query packet extent")
        if r["bytes"]:
            with p.open("rb")as f:self.m=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
            self.ids=memoryview(self.m).cast('Q').toreadonly()
        else:self.ids=()
        try:
            last=-1;R=M.roles[0]
            for i in self.ids:
                if not last<i<G.N or not role_sign(R,G.byte(i)):raise ValueError("actual sorted informative query scope")
                last=i
                if W is not None:W.charge(1,kind="actual compact query provenance")
        except BaseException:self.close();raise
    def contains(self,i):
        j=bisect_left(self.ids,i);return j<len(self.ids)and self.ids[j]==i
    def close(self):
        if isinstance(self.ids,memoryview):self.ids.release()
        self.ids=None
        if self.m is not None:self.m.close();self.m=None
    def __enter__(self):return self
    def __exit__(self,*_):self.close()

class Manifest:
    def __init__(self,root,old,raw,O,bits):
        self.root=Path(root);self.old=old;self.raw=raw;self.O=tuple(O);self.bits=bits
        self.data=json.loads((self.root/"manifest.json").read_text())
        if self.data["source"]!=source_identity(raw,O)or self.data["old_sha256"]!=hashlib.sha256(old).hexdigest()or self.data["old_bytes"]!=len(old)or self.data["bits"]!=bits:
            raise ValueError("actual private offer/source/old provenance")
    def offer(self,i):
        r=self.data["offers"][i];p=check_file(self.root,r);X=json.loads(p.read_text())
        M=source_model(self.old,bytes.fromhex(X["model"]));S=source_model(self.old,bytes.fromhex(X["static"]))
        C=None if X["latest"]is None else source_model(self.old,bytes.fromhex(X["latest"]))
        if M.payload_bytes!=X["extra_cp_bytes"]or tuple(X["pair"])!=M.roles[0].pair:raise ValueError("actual stored physical offer code")
        return X,M,S,C
    def graph(self,X,W=None):
        i=X["graph"];r=self.data["graphs"][i]
        if r["id"]!=i:raise ValueError("actual private graph ID")
        return GraphPacket(self.root,r,self.raw,self.O,W)
    def queries(self,X,G,M,W=None):
        Q=QueryPacket(self.root,X["query"],G,M,W)
        if len(Q.ids)!=X["query_count"]:Q.close();raise ValueError("actual query count")
        return Q

def kind(M):
    """Actual supported pure monomial CP. Other installed RLC1
    semantics use general factor/reader route; no false exclusion."""
    if len(M.roles)!=1 or len(M.ops)!=1:raise Refused("actual compact scorer needs one role/one op")
    R=M.roles[0];A=M.ops[0]
    if R.call is None or R.call.op!=0 or A.tag!=0 or len(A.data)!=1:raise Refused("actual nonzero monomial CP required")
    I,c=A.data[0];t=F(c,A.den)
    if A.n==0 and I==()and not R.call.selectors and R.writer is None:return "static",t
    if A.n==1 and I==(0,)and R.writer is not None and len(R.call.selectors)==1:
        q=R.call.selectors[0]
        if q.namespace==0 and q.fold is None and R.writer.retain_all==q.all_handles:return ("all"if q.all_handles else "latest"),t
    raise Refused("actual arbitrary latent operation needs general factor route")
def structural_signature(M):
    k,t=kind(M)
    return M.old,M.roles,k,M.ops[0].n,M.ops[0].data[0][0]
def same_support(A,B):return structural_signature(A)==structural_signature(B)

def low_target_upper(packet,t,strength):
    (m,e),_=packet.pair(t)
    if not m:raise Refused("actual positive target lower missing")
    k=-e-1;b=m.bit_length()-1
    if b<k or b==k and m==1<<k:return strength
    p=F(m<<e)if e>=0 else F(m,1<<-e)
    if not 0<p<=1:raise ValueError("actual old target endpoint")
    return strength*min(F(1),(1-p)/p)

class Means:
    """Actual directed neutral mean provider. Only the SAME graph,
    pair, strength and support coefficient menu may use private
    certified omitted rows. Static/latest controls use their OWN
    required rows (unknowns get target-only boxes, not invented zero).
    """
    def __init__(self,G,M,packet,pairs=None,*,certificate_model=None,query=None,unknown=False):
        packet.bind(M.old,G.raw,G.O);self.G=G;self.M=M;self.P=packet;self.pairs=pairs;self.query=query;self.stats=defaultdict(int);self.unknown=bool(unknown)
        if pairs is not None:pairs.bind(M.old,G.raw,G.O)
        if query is not None and (certificate_model is None or not same_support(M,certificate_model)):
            raise ValueError("actual same structural query-omission law required")
    def get(self,i):
        R=self.M.roles[0];y=self.G.byte(i);s=role_sign(R,y)
        if not s:return F(0),F(0)
        if self.query is not None and not self.query.contains(i):
            self.stats["certified_omitted"]+=1;return F(0),F(0)
        t=int(self.G.pos[i]);c=R.pair[1]if s>0 else R.pair[0]
        if self.pairs is not None:
            try:
                a,b=map(F,self.pairs.mean(t,c,R.strength,s))
                if not -R.strength<=a<=b<=R.strength or s>0 and a<0 or s<0 and b>0:raise ValueError("actual directed role mean")
                self.stats["bound_pair"]+=1;return a,b
            except (KeyError,Refused):
                if not self.unknown:raise
        elif not self.unknown:raise Refused("actual required counterpart packet unavailable")
        self.stats["target_only"]+=1;h=low_target_upper(self.P,t,R.strength)
        return (F(0),h)if s>0 else(-h,F(0))

def query_requests(G,M,Q=None):
    """Chronological actual counterpart requests, candidate omission
    only if Q bound to this support. Full matched static/other graph Q=None."""
    R=M.roles[0]
    for i in range(G.N)if Q is None else Q.ids:
        s=role_sign(R,G.byte(i))
        if s:yield int(G.pos[i]),R.pair[1]if s>0 else R.pair[0]

def to_ticks(a,S):return a.numerator*S//a.denominator
def box_ticks(a,b,S):return to_ticks(a,S),-to_ticks(-b,S)
def mul_box(A,B,S):
    a,b=A;c,d=B;V=(a*c,a*d,b*c,b*d)
    return min(V)//S,-(-max(V)//S)
def compact_counts(G,M,means,W,bits,physical=None):
    """Exact directed Jensen sufficient counts, no argument expansion.
    All-handle parity prefix products along actual writer chain,
    not repeated argument materialization. Width bits from actual
    source directed contract; each product rounded outward."""
    k,t=kind(M)
    if type(bits)is not int or not 2<=bits<=62:raise Refused("actual packed signed moment grid needs <=62 bits")
    S=1<<bits;A=array('q');B=array('q');n=l=h=0
    if physical is not None:physical.admit(16*G.N if k!="static"else 0)
    for i in range(G.N):
        x,y=means.get(i);m=box_ticks(x,y,S);p=int(G.parent[i]);q=int(G.chain[i])
        if k=="static":z=m;n+=1;l+=z[0];h+=z[1]
        else:
            if p>=0:
                z=mul_box(m,(A[p],B[p]),S);n+=1;l+=z[0];h+=z[1]
            z=mul_box(m,(A[q],B[q]),S)if k=="all"and q>=0 else m
            A.append(z[0]);B.append(z[1])
        W.charge(1,len(A)+len(B),"actual compact neutral parity-product counts")
    if n!=(G.N if k=="static"else G.called):raise AssertionError("actual complete compact tied-use count")
    return n,F(l,S),F(h,S)

def observed_pair(m,side,L):
    a,b=m
    if side==0:
        if a!=b:raise Refused("actual exact role mean unresolved")
        x,y=a,a
    elif side<0:x,y=a,b
    else:x,y=b,a
    return L.add(1,x),L.add(1,-y)
def op_pair(t,L):return L.add(1,t),L.add(1,-t)
def pair_mul(A,B,L):return L.mul(A[0],B[0]),L.mul(A[1],B[1])
def avg(A,L):return L.div(L.add(*A),2)
def normal(A,z,L):return tuple(L.div(v,z)for v in A)
def logstep(x,bits,side,W):
    if not x:return None
    W.charge(1,kind="actual directed compact role log scaling")
    l,h=ticks(x,bits);return l if side<0 else h if side>0 else(l,h)
def add_ticks(a,b,side):
    if side:return a+b
    return a[0]+b[0],a[1]+b[1]

def tree_route(G,k):
    if k in ("static","latest"):return True
    return all(p<0 or p==q for p,q in zip(G.parent,G.chain))
def tree_score(G,M,means,L,W,bits,side):
    """Exact positive tree/forest contraction with per-message
    normalization, no full role assignment or prior handle list.
    Latest graph always forest. All mode p=q on every active call
    has unary transformed operation and chain-pair observation.
    Other actual graphs use sparse component fallback.
    """
    k,t=kind(M);I=(F(1),F(1));C=op_pair(t,L);D={};z=0 if side else(0,0)
    if not tree_route(G,k):raise Refused("actual all-handle cross-key graph not forest")
    for i in range(G.N-1,-1,-1):
        p=int(G.parent[i]);q=int(G.chain[i]);m=means.get(i);B=observed_pair(m,side,L)
        if k=="static":
            # independent target roles, constant conditional mean.
            x=avg(pair_mul(C,B,L),L);parent=-1;E=I
            if not x:return None
            z=add_ticks(z,logstep(x,bits,side,W),side);continue
        if k=="latest":parent=p;E=C;A=B
        else:
            parent=q;E=B;A=C if p>=0 else I
            if q<0:A=pair_mul(A,B,L)
        V=pair_mul(A,D.pop(i,I),L);a=avg(V,L)
        if not a:return None
        z=add_ticks(z,logstep(a,bits,side,W),side)
        if parent>=0:
            # Normalize child to probability before conditional edge.
            den=L.mul(2,a);r=L.div(V[0],den);s=L.div(V[1],den)
            T=(L.add(L.mul(r,E[0]),L.mul(s,E[1])),L.add(L.mul(r,E[1]),L.mul(s,E[0])))
            A=pair_mul(D.get(parent,I),T,L);x=avg(A,L)
            if not x:return None
            z=add_ticks(z,logstep(x,bits,side,W),side)
            if parent not in D and len(D)>=L.handles:raise Refused("actual tree live message cap")
            D[parent]=normal(A,x,L)
        W.charge(1,len(D)*2,"actual compact reverse role tree message")
    if D:raise AssertionError("actual complete causal forest contraction")
    return z

class SparseFilter(Posterior):
    """Actual positive transformed factors on sparse current scope.
    General cross-key all-handle route under explicit component cap."""
    def extend(self,i,O,E,theta,unary):
        L=self.L;C=op_pair(theta,L)if E else(F(1),F(1));B=unary
        P=set(O[:-1])if B!=(1,1)else set()
        if E:P.update(E[:-1])
        # O/E sorted tuples contain unique newest i.
        K=tuple(sorted(set(self.owner[v]for v in P)));A=tuple(sorted(v for k in K for v in self.C[k].vars));J={v:j for j,v in enumerate(A)}
        N=L.size(len(A)+1)
        if self.cells+2*N>L.cells:raise Refused("actual sparse transformed component cap")
        X=[F(0)]*N;z=F(0);h=N//2
        for j,p in self._iter(K,A,J):
            o=sum((j>>J[v])&1 for v in O[:-1])%2 if B!=(1,1)else 0
            e=sum((j>>J[v])&1 for v in E[:-1])%2 if E else 0
            for k in (0,1):
                g=L.mul(L.div(p,2),L.mul(B[o^k],C[e^k]));X[j+k*h]=g;z=L.add(z,g)
        if not z:return z
        C=Component(A+(i,),tuple(normal(X,z,L)))
        for k in K:self._remove(k)
        self._install(C);return z

def sparse_score(G,M,means,L,W,bits,side,physical=None):
    k,t=kind(M)
    if k!="all":return tree_score(G,M,means,L,W,bits,side)
    if physical is not None:physical.admit(8*G.N)
    end=array('Q',range(G.N))
    for i,(p,q)in enumerate(zip(G.parent,G.chain)):
        # Conservative actual use horizon; uninformative obs can
        # safely overretain its previous writer.
        if q>=0:end[q]=i
        if p>=0:end[p]=i
        W.charge(1,len(end),"actual sparse role last-use geometry")
    P=SparseFilter(L);heap=[];z=0 if side else(0,0)
    for i,(p,q)in enumerate(zip(G.parent,G.chain)):
        O=tuple(sorted(parity_set((i,q)if q>=0 else(i,))))
        E=tuple(sorted(parity_set(tuple(v for v in(i,q,p)if v>=0))))if p>=0 else()
        B=observed_pair(means.get(i),side,L);a=P.extend(i,O,E,t,B)
        if not a:return None
        z=add_ticks(z,logstep(a,bits,side,W),side);heappush(heap,(end[i],i))
        dead=[]
        while heap and heap[0][0]<=i:dead.append(heappop(heap)[1])
        P.drop(dead);W.charge(1,len(heap)+len(end)+P.cells,"actual transformed sparse role frontier")
    if heap or P.C:raise AssertionError("actual complete sparse role contraction")
    return z

def score(G,M,means,L,W,bits,physical=None):
    """Actual fixed CP directed FULL source raw gain vs same DGR.
    Both positive endpoint partitions, no signed endpoint substitution.
    Static/latest matched controls must provide own mean scope.
    """
    k,t=kind(M);route=tree_route(G,k)
    fn=tree_score if route else lambda G,M,m,L,W,b,s:sparse_score(G,M,m,L,W,b,s,physical)
    a=fn(G,M,means,L,W,bits,-1);b=fn(G,M,means,L,W,bits,1)
    fee=8*M.payload_bytes*(1<<bits)
    return dict(raw_lower=a,raw_upper=b,paid_lower=None if a is None else a-fee,paid_upper=None if b is None else b-fee,
        route="exact_positive_tree"if route else"exact_positive_sparse_components",
        fee_ticks=fee,extra_cp_bytes=M.payload_bytes,mean_stats=dict(means.stats),bits=bits)

