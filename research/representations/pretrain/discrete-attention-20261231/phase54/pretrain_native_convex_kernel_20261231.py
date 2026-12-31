"""Proper normalized byte-ready kernels and finite convex realization.
Actual CP wire with rational row weights and strict DAG order.
"""
from fractions import Fraction as F
from collections import defaultdict
from heapq import heappush,heappop
from time import perf_counter
import pretrain_native_resource_series_20261231 as E
import pretrain_native_relative_kernel_20261231 as W
import pretrain_native_recursive_program_20261231 as R

STOP=-1
def add(q,k,v):
    if v:q[k]=q.get(k,F(0))+v
def canon(q):
    return tuple(sorted((i,x) for i,x in q.items() if x))
def norm(q):
    z=sum(q.values(),F(0))
    if z<=0:raise ArithmeticError('positive row')
    return {i:v/z for i,v in q.items() if v}
def proper(q,n):
    return bool(q) and all(type(i)is int and 0<=i<n and isinstance(v,F) and v>0 for i,v in q.items()) and sum(q.values(),F(0))==1

class Kernel:
    """All old named states may be retained for a source interface. A
    deployed root-only model may additionally trim unreachable states."""
    def __init__(self,B,rows,initial):
        self.B=tuple(B);self.rows=tuple(dict(v) for v in rows);self.initial=dict(initial);self.n=len(self.B)
        if len(self.rows)!=self.n or not proper(self.initial,self.n):raise ValueError('initial normalized kernel')
        h=[]
        for i,(b,q) in enumerate(zip(self.B,self.rows)):
            if type(b)is not int or not -1<=b<256:raise ValueError('emission')
            if b==STOP:
                if q:raise ValueError('STOP exits')
                h.append(0)
            else:
                if not proper(q,i):raise ValueError('positive earlier-only successor law')
                h.append(1+max(h[j] for j in q))
        self.height=tuple(h)
    def trim(self):
        live=set(self.initial);Q=list(live)
        while Q:
            i=Q.pop()
            for j in self.rows[i]:
                if j not in live:live.add(j);Q.append(j)
        keep=tuple(sorted(live));a={i:j for j,i in enumerate(keep)}
        return Kernel(tuple(self.B[i] for i in keep),tuple({a[j]:v for j,v in self.rows[i].items()} for i in keep),{a[i]:v for i,v in self.initial.items()}),a
    def mix(self,row,rep):
        o={}
        for i,w in row.items():
            for j,v in rep[i].items():add(o,j,w*v)
        return o
    def replace(self,rep):
        # Exact law certificate is caller-supplied. Validate positive
        # normalized mixtures and height decrease before compiling.
        if len(rep)!=self.n or any(not proper(q,self.n) for q in rep):raise ValueError('representations')
        keep=tuple(sorted({i for q in rep for i in q},key=lambda i:(self.height[i],i)))
        if any(rep[i]!={i:F(1)} for i in keep):raise ValueError('representatives must be fixed')
        at={i:j for j,i in enumerate(keep)}
        def convert(q):return {at[i]:v for i,v in self.mix(q,rep).items()}
        # Reorder representatives by actual longest remaining length.
        # Height monotonicity alone suffices for each rewritten byte edge.
        if any(self.height[j]>self.height[i] for i,q in enumerate(rep) for j in q):raise ValueError('semantic height')
        return Kernel(tuple(self.B[i] for i in keep),tuple(convert(self.rows[i]) for i in keep),convert(self.initial)),at
    def structural(self):
        # Bottom-up marked normalized transition bisimulation.
        # Equal signature rows have exact same future law by induction.
        H={};at={};B=[];V=[]
        for i,(b,q) in enumerate(zip(self.B,self.rows)):
            y={}
            for j,p in q.items():add(y,at[j],p)
            z=b,canon(y)
            if z not in H:H[z]=len(B);B.append(b);V.append(y)
            at[i]=H[z]
        a={}
        for i,v in self.initial.items():add(a,at[i],v)
        return Kernel(B,V,a),at
    def event(self,prefix):
        """Joint raw prefix mass, normalized next-byte/STOP, and
        posterior state row. Zero prefix has undefined conditional."""
        q=self.initial
        for b in prefix:
            o={}
            for i,w in q.items():
                if self.B[i]==b:
                    for j,v in self.rows[i].items():add(o,j,w*v)
            q=o
            if not q:break
        z=sum(q.values(),F(0));h={}
        if z:
            for i,w in q.items():add(h,self.B[i],w/z)
        return z,h,q
    def maps(self,max_records=None):
        """Exact suffix and root word maps; record counter includes
        retained state maps and root map; not total key bytes or RSS."""
        t=perf_counter();M=[];records=0;products=0
        def put(q,k,v):
            nonlocal records
            if k not in q:
                if max_records is not None and records>=max_records:raise E.Limit('suffix map record cap')
                records+=1
            add(q,k,v)
        for b,row in zip(self.B,self.rows):
            a={}
            if b==STOP:put(a,b'',F(1))
            else:
                c=bytes((b,))
                for j,w in row.items():
                    for v,p in M[j].items():put(a,c+v,w*p);products+=1
            if sum(a.values(),F(0))!=1:raise ArithmeticError('suffix law')
            M.append(a)
        a={}
        for i,w in self.initial.items():
            for v,p in M[i].items():put(a,v,w*p);products+=1
        return tuple(M),a,dict(records=records,products=products,raw_key_bytes=sum(len(w) for m in M+[a] for w in m),
                numeric_bits=sum(E.width(v) for m in M+[a] for v in m.values()),seconds=perf_counter()-t)
    def path_bound(self,cap=None):
        n=[];total=0
        def plus(a,b):return a+b if cap is None else min(cap+1,a+b)
        for b,row in zip(self.B,self.rows):
            z=1 if b==STOP else 0
            for j in row:z=plus(z,n[j])
            n.append(z);total=plus(total,z)
        root=0
        for j in self.initial:root=plus(root,n[j])
        return plus(total,root)
    def pack(self):
        def row(q):
            z=tuple(sorted(q));return W.uint(len(z))+b''.join(W.uint(j)+(R.rational(q[j]) if i+1<len(z) else b'') for i,j in enumerate(z))
        return b'CSQ1'+W.uint(self.n)+row(self.initial)+b''.join(W.uint(b+1)+(b'' if b==STOP else row(q)) for b,q in zip(self.B,self.rows))
    @staticmethod
    def unpack(w):
        r=W.Reader(w)
        if r.get(4)!=b'CSQ1':raise ValueError('wire')
        n=r.u()
        def row():
            d=r.u();q={};z=F(1)
            for i in range(d):
                j=r.u();p=z if i+1==d else R.unpack_rat(r);z-=p
                if j in q:raise ValueError('duplicate row target')
                q[j]=p
            return q
        a=row();B=[];V=[]
        for i in range(n):
            b=r.u()-1;B.append(b);V.append({} if b==STOP else row())
        C=Kernel(B,V,a)
        if r.i!=len(w) or C.pack()!=w:raise ValueError('canonical wire')
        return C
    def report(self):
        return dict(states=self.n,positive_edges=sum(map(len,self.rows)),root_mixture=len(self.initial),max_raw_length=max(self.height[i] for i in self.initial),
            wire_bytes=len(self.pack()),max_posterior_records=self.n)

class FromBytes:
    """Trimmed successful byte automaton; exact total suffix mass and
    longest raw length per state before Doob and sparse epsilon close."""
    def __init__(self,A,max_kernel_edges=None,max_ops=None):
        t=perf_counter();self.A=A;n=len(A.S);deg=[0]*n;E0=[]
        if max_kernel_edges is not None and (type(max_kernel_edges)is not int or max_kernel_edges<0):raise ValueError('kernel edge cap')
        for i,s in enumerate(A.S):
            q=tuple(A.E[i]) if i<A.nchoice else () if i==A.final else (s[1],)
            for j in q:deg[j]+=1
            E0.append(q)
        Q=[i for i,d in enumerate(deg) if not d];order=[];self.h=[F(0)]*n;self.length=[-1]*n
        while Q:
            i=Q.pop();order.append(i)
            for j in E0[i]:
                deg[j]-=1
                if not deg[j]:Q.append(j)
        if len(order)!=n:raise ArithmeticError('finite successful DAG')
        L=E.Ledger(max_ops)
        for i in reversed(order):
            if i==A.final:self.h[i]=F(1);self.length[i]=0
            elif i<A.nchoice:
                L.tick(2*len(A.E[i]),'suffix_mass');self.h[i]=sum((w*self.h[j] for j,w in A.E[i].items()),F(0));self.length[i]=max(self.length[j] for j in E0[i])
            else:
                _,j=A.S[i];self.h[i]=self.h[j];self.length[i]=1+self.length[j]
        if self.h[A.root]!=A.Z or any(not x for x in self.h):raise ArithmeticError('positive suffix mass')
        keep=tuple(sorted(range(A.nchoice,n),key=lambda i:(self.length[i],i)));self.keep=keep;at={i:j for j,i in enumerate(keep)}
        def closed(q,z):
            v=A.close(q,L)
            L.tick(2*len(v),'Doob_normalization')
            return {at[j]:w*self.h[j]/z for j,w in v.items()}
        a=closed({A.root:F(1)},A.Z);B=[];V=[];edges=len(a)
        if max_kernel_edges is not None and edges>max_kernel_edges:raise E.Limit('byte-ready kernel edge cap')
        for i in keep:
            if i==A.final:B.append(STOP);V.append({});continue
            b,j=A.S[i];q=closed({j:F(1)},self.h[i]);B.append(b)
            if max_kernel_edges is not None and edges+len(q)>max_kernel_edges:raise E.Limit('byte-ready kernel edge cap')
            V.append(q);edges+=len(q)
        self.kernel=Kernel(B,V,a);self.stats=dict(named_arithmetic=L.report(),seconds=perf_counter()-t,edges_including_root=edges)
        if self.kernel.height!=tuple(self.length[i] for i in keep):raise ArithmeticError('exact byte height')

def trie(raw):
    """Strong direct output-map comparator: exact trie of positive
    complete raw strings followed by marked normalized transition
    quotient. No hidden corpus or target generation constraints."""
    V=[{}];m=[F(0)];end=[F(0)]
    for w,p in raw.items():
        if not p:continue
        if p<0:raise ValueError('positive word map')
        i=0;m[i]+=p
        for b in w:
            if b not in V[i]:V[i][b]=len(V);V.append({});m.append(F(0));end.append(F(0))
            i=V[i][b];m[i]+=p
        end[i]+=p
    if m[0]<=0:raise ValueError('positive word map')
    # Edge states are deterministic first byte, suffix mixture of
    # STOP and child edge states. Bottom-up signature interning.
    B=[STOP];rows=[{}];H={(STOP,()):0};Q={}
    for i in range(len(V)-1,-1,-1):
        p={0:end[i]/m[i]} if end[i] else {}
        for b,j in V[i].items():
            a=b,canon(Q[j])
            if a not in H:H[a]=len(B);B.append(b);rows.append(Q[j])
            add(p,H[a],m[j]/m[i])
        Q[i]=p
    return Kernel(B,rows,Q[0]).trim()[0]
