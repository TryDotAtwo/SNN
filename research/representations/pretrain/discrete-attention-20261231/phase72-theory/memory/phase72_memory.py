"""Standalone exact finite semantic algebra/forest, recursive resource
moment certificates and fixed-grammar raw likelihood proof witness.
Python standard library only. No corpus or model training."""
from fractions import Fraction as F
from dataclasses import dataclass
from itertools import product
from math import prod
from collections import defaultdict,Counter
from heapq import heappush,heappop
from time import perf_counter
class Refused(RuntimeError):pass
def uv(x):
    if type(x)!=int or x<0:raise ValueError("unsigned")
    b=bytearray()
    while x>=128:b.append((x&127)|128);x>>=7
    b.append(x);return bytes(b)
def frac(x):
    if type(x)==int or isinstance(x,F):return F(x)
    raise ValueError("explicit rational")
def pq(q):
    q=frac(q)
    if q<0:raise ValueError("nonnegative")
    return uv(q.numerator)+uv(q.denominator)
class Decode:
    def __init__(self,w,i=0):self.w=w;self.i=i
    def byte(self):
        if self.i>=len(self.w):raise ValueError("truncated")
        q=self.w[self.i];self.i+=1;return q
    def u(self):
        b=self.i;x=0;k=0
        while True:
            q=self.byte();x|=(q&127)<<k
            if q<128:break
            k+=7
        if uv(x)!=self.w[b:self.i]:raise ValueError("canonical unsigned")
        return x
    def count(self):
        n=self.u()
        if n>len(self.w):raise ValueError("record count")
        return n
    def field(self):
        n=self.count();i=self.i;self.i+=n
        if self.i>len(self.w):raise ValueError("field")
        return self.w[i:self.i]
    def q(self):
        a,b=self.u(),self.u()
        if not b:raise ValueError("denominator")
        f=F(a,b)
        if f.numerator!=a or f.denominator!=b:raise ValueError("primitive rational")
        return f
class Limit(RuntimeError):pass
def width(x):return abs(x.numerator).bit_length()+x.denominator.bit_length()

@dataclass(frozen=True)
class Valuation:
    circuit:object
    data:tuple
    def __len__(self):return len(self.data)
    def __getitem__(self,i):return self.data[i]

class Circuit:
    def __init__(self,max_nodes=None):
        if max_nodes is not None and (type(max_nodes)is not int or max_nodes<2):raise ValueError('circuit node cap')
        self.max_nodes=max_nodes;self.nodes=[];self.parents=[];self.index={};self.vars={};self.hits=0;self.zero=self.const(F(0));self.one=self.const(F(1))
    def intern(self,k):
        if k in self.index:self.hits+=1;return self.index[k]
        if self.max_nodes is not None and len(self.nodes)>=self.max_nodes:raise Limit('positive circuit node cap')
        i=len(self.nodes);self.nodes.append(k);self.parents.append([]);self.index[k]=i
        if k[0] in ('+','*'):
            a,b=k[1:];self.parents[a].append(i)
            if a!=b:self.parents[b].append(i)
        return i
    def const(self,x):
        x=frac(x)
        if x<0:raise ValueError('nonnegative circuit constant')
        return self.intern(('c',x))
    def var(self,k):
        if k not in self.vars:self.vars[k]=self.intern(('v',k))
        return self.vars[k]
    def add(self,a,b):
        if a==self.zero:return b
        if b==self.zero:return a
        x,y=self.nodes[a],self.nodes[b]
        if x[0]==y[0]=='c':return self.const(x[1]+y[1])
        return self.intern(('+',min(a,b),max(a,b)))
    def mul(self,a,b):
        if a==self.zero or b==self.zero:return self.zero
        if a==self.one:return b
        if b==self.one:return a
        x,y=self.nodes[a],self.nodes[b]
        if x[0]==y[0]=='c':return self.const(x[1]*y[1])
        return self.intern(('*',min(a,b),max(a,b)))
    def sum(self,V):
        z=self.zero
        for x in V:z=self.add(z,x)
        return z
    def validate(self,weights):
        if set(weights)!=set(self.vars):raise ValueError('primitive union weight domain')
        V={k:frac(x) for k,x in weights.items()}
        if any(x<0 for x in V.values()):raise ValueError('nonnegative primitive weights')
        return V
    def values(self,weights):
        t=perf_counter();W=self.validate(weights);V=[];ops=0
        for k in self.nodes:
            a=k[0]
            if a=='c':z=k[1]
            elif a=='v':z=W[k[1]]
            elif a=='+':z=V[k[1]]+V[k[2]];ops+=1
            else:z=V[k[1]]*V[k[2]];ops+=1
            V.append(z)
        return Valuation(self,tuple(V)),dict(scalar_ops=ops,value_payload_bits=sum(map(width,V)),seconds=perf_counter()-t)
    def edit(self,base,weights,max_changed_records=None):
        """Exact sparse parent-cone replay; candidate support union kept
        even with zero baseline coefficient. Equal-value reconvergence
        halts propagation. No division by old weights."""
        t=perf_counter();W=self.validate(weights)
        if not isinstance(base,Valuation) or base.circuit is not self or len(base)!=len(self.nodes):raise ValueError('base circuit value identity')
        if max_changed_records is not None and (type(max_changed_records)is not int or max_changed_records<0):raise ValueError('overlay cap')
        O={};Q=[];pending=set();tests=0;ops=0;equal=0;edges=0
        def get(i):return O.get(i,base[i])
        def changed(i,v):
            nonlocal edges
            if max_changed_records is not None and len(O)>=max_changed_records:raise Limit('edit overlay cap')
            O[i]=v
            for j in self.parents[i]:
                edges+=1
                if j not in pending:pending.add(j);heappush(Q,j)
        for k,i in self.vars.items():
            if W[k]!=base[i]:changed(i,W[k])
        while Q:
            i=heappop(Q);pending.remove(i);a,b,c=self.nodes[i];tests+=1;ops+=1
            v=get(b)+get(c) if a=='+' else get(b)*get(c)
            if v!=base[i]:changed(i,v)
            else:equal+=1
        return O,dict(changed_records=len(O),recomputed_nodes=tests,scalar_ops=ops,reconvergence=equal,parent_edges=edges,
            overlay_payload_bits=sum(max(1,i.bit_length())+width(v) for i,v in O.items()),seconds=perf_counter()-t)
    def reverse(self,values,seeds):
        """Adjoint of finite arithmetic DAG. Positive seeds mark
        successful path occurrences; arbitrary signed seeds algebraic.
        Multiplication derivative exact without division/zero issue."""
        t=perf_counter();A=defaultdict(F);ops=0;touched=0
        for i,a in seeds.items():
            if not 0<=i<len(self.nodes):raise ValueError('adjoint output')
            A[i]+=frac(a)
        for i in range(len(self.nodes)-1,-1,-1):
            x=A.get(i)
            if not x:continue
            touched+=1;k=self.nodes[i];a=k[0]
            if a=='+':A[k[1]]+=x;A[k[2]]+=x;ops+=2
            elif a=='*':A[k[1]]+=x*values(k[2]);A[k[2]]+=x*values(k[1]);ops+=4
        out={k:A[i] for k,i in self.vars.items() if A.get(i)}
        return out,dict(touched=touched,scalar_ops=ops,adjoint_payload_bits=sum(max(1,i.bit_length())+width(v) for i,v in A.items()),seconds=perf_counter()-t)
    def restrict(self,roots):
        """Exact ancestor circuit of declared outputs, no numerical
        baseline-zero pruning. Unused successful-law primitive marks
        are globally zero across the declared topology."""
        t=perf_counter();live=set();todo=list(roots)
        while todo:
            i=todo.pop()
            if i in live:continue
            live.add(i);k=self.nodes[i]
            if k[0] in ('+','*'):todo.extend(k[1:])
        N=Circuit();at={}
        for i in sorted(live):
            k=self.nodes[i];a=k[0]
            if a=='c':j=N.const(k[1])
            elif a=='v':j=N.var(k[1])
            elif a=='+':j=N.add(at[k[1]],at[k[2]])
            else:j=N.mul(at[k[1]],at[k[2]])
            at[i]=j
        return N,tuple(at[i] for i in roots),dict(original_nodes=len(self.nodes),ancestor_nodes=len(live),retained_nodes=len(N.nodes),seconds=perf_counter()-t)
    def report(self):
        # Recipe/source topology numeric/index payload proxy, separately
        # actual coefficient values and adjoints, not Python RSS.
        p=sum(width(k[1]) if k[0]=='c' else sum(max(1,j.bit_length()) for j in k[1]) if k[0]=='v' else sum(max(1,j.bit_length()) for j in k[1:]) for k in self.nodes)
        edges=sum(len(v) for v in self.parents);idx=sum(max(1,i.bit_length()) for v in self.parents for i in v)
        return dict(nodes=len(self.nodes),variables=len(self.vars),constants=sum(k[0]=='c' for k in self.nodes),add_nodes=sum(k[0]=='+' for k in self.nodes),
          mul_nodes=sum(k[0]=='*' for k in self.nodes),hash_cons_hits=self.hits,parent_edges=edges,opcode_operand_numeric_bits_proxy=p,
          parent_index_bits_proxy=idx)

def cap(x):
    if x is not None and(type(x)!=int or x<0):raise ValueError("cap")
    return x
def group(V):
    D={};return tuple(D.setdefault(v,len(D))for v in V)
def allvals(S,ins):return product(*(range(S[a])for a in ins))
@dataclass(frozen=True)
class Kernel:
    ins:tuple
    out:int
    rows:tuple
    def __post_init__(self):
        object.__setattr__(self,'ins',tuple(self.ins))
        object.__setattr__(self,'rows',tuple(tuple(map(frac,R))for R in self.rows))
    def check(self,S):
        if any(type(a)!=int or not 0<=a<len(S)for a in self.ins+(self.out,))or len(self.rows)!=prod(S[a]for a in self.ins)or any(len(R)!=S[self.out]or any(p<0 for p in R)or sum(R)!=1 for R in self.rows):raise ValueError("normalized typed kernel")
    def row(self,S,x):
        if len(x)!=len(self.ins):raise ValueError("kernel argument")
        i=0
        for a,v in zip(self.ins,x):
            if type(v)!=int or not 0<=v<S[a]:raise ValueError("kernel value")
            i=i*S[a]+v
        return self.rows[i]
def rowwire(R):
    V=[(i,p)for i,p in enumerate(R)if p]
    opts=[b'\x02'+b''.join(map(pq,R)),b'\x01'+uv(len(V))+b''.join(uv(i)+pq(p)for i,p in V)]
    if len(V)==1 and V[0][1]==1:opts.append(b'\x00'+uv(V[0][0]))
    return min(opts,key=lambda w:(len(w),w))
def readrow(D,n):
    k=D.byte()
    if k==0:
        i=D.u()
        if i>=n:raise ValueError("point kernel index")
        return tuple(F(j==i)for j in range(n))
    if k==2:return tuple(D.q()for i in range(n))
    if k!=1:raise ValueError("row code")
    V=[F(0)]*n;last=-1
    for _ in range(D.count()):
        i=D.u();p=D.q()
        if not last<i<n or not p:raise ValueError("sparse row")
        V[i]=p;last=i
    return tuple(V)
class Bank:
    def __init__(self,sizes,ops,weights=()):
        self.S=tuple(sizes);self.O=tuple(ops);self.W=tuple(map(frac,weights))
        if not self.S or any(type(n)!=int or n<1 for n in self.S)or not self.O or any(not 0<=w<=1 for w in self.W):raise ValueError("finite bank")
        for op in self.O:op.check(self.S)
        self.signature=(self.S,tuple((op.ins,op.out)for op in self.O),len(self.W))
    def wire(self):
        w=bytearray(b'FSB1'+uv(len(self.S))+b''.join(map(uv,self.S))+uv(len(self.O)))
        for op in self.O:
            w+=uv(len(op.ins))+b''.join(map(uv,op.ins))+uv(op.out)
            w+=b''.join(map(rowwire,op.rows))
        w+=uv(len(self.W))+b''.join(map(pq,self.W))
        return bytes(w)
    @classmethod
    def load(cls,w):
        if w[:4]!=b'FSB1':raise ValueError("bank tag")
        D=Decode(w,4);S=tuple(D.count()for _ in range(D.count()));O=[]
        if not S or any(n<1 for n in S):raise ValueError("carrier")
        for _ in range(D.count()):
            ins=tuple(D.u()for _ in range(D.count()));a=D.u()
            if any(i>=len(S)for i in ins+(a,)):raise ValueError("type index")
            O.append(Kernel(ins,a,tuple(readrow(D,S[a])for _ in range(prod(S[i]for i in ins)))))
        W=tuple(D.q()for _ in range(D.count()));B=cls(S,O,W)
        if D.i!=len(w)or B.wire()!=w:raise ValueError("canonical bank")
        return B
def checkmenu(menu):
    M=tuple(menu)
    if not M or any(m.signature!=M[0].signature for m in M):raise ValueError("common finite operator signature")
    return M
def partition(S,P=None):
    if P is None:return tuple((0,)*n for n in S)
    P=tuple(tuple(p)for p in P)
    if len(P)!=len(S)or any(len(p)!=n for p,n in zip(P,S)):raise ValueError("typed partition")
    return tuple(group(p)for p in P)
def singleton(S):return tuple(tuple(range(n))for n in S)
def push(R,P):
    V=[F(0)]*(max(P)+1)
    for x,j in zip(R,P):V[j]+=x
    return tuple(V)
def coarsest(menu,P=None,max_entries=None):
    """Coarsest common strong stochastic congruence refining P if
    complete. One-hole contexts range over all concrete siblings;
    split until stable. Cap returns current sound partition only."""
    M=checkmenu(menu);S=M[0].S;P=partition(S,P);cap(max_entries);used=steps=0
    # identical operation tables need not be scanned repeatedly
    O=tuple(dict.fromkeys(op for m in M for op in m.O))
    cost=sum(len(op.rows)*S[op.out]for op in O)
    while True:
        if max_entries is not None and used+cost>max_entries:return P,dict(complete=False,entries=used,iterations=steps)
        V=[[[j]for j in p]for p in P]
        for k,op in enumerate(O):
            if not op.ins:continue
            for x,R in zip(allvals(S,op.ins),op.rows):
                q=push(R,P[op.out])
                for i,(a,v)in enumerate(zip(op.ins,x)):
                    V[a][v].append((k,i,x[:i]+x[i+1:],q))
        used+=cost;steps+=1
        Q=tuple(group(tuple((x[0],tuple(sorted(x[1:])))for x in A))for A in V)
        if Q==P:return P,dict(complete=True,entries=used,iterations=steps)
        P=Q
class Abstraction:
    """On any nonempty subset of quotient classes, compute maximal
    universally shared singleton subkernel m_z=min concrete row_z,
    and one coupled residual set. The probability of each abstract
    branch is input-independent within those asserted sets."""
    def __init__(self,menu,P,max_entries=None):
        self.M=checkmenu(menu);self.S=self.M[0].S;self.P=partition(self.S,P);self.N=tuple(max(p)+1 for p in self.P);self.FULL=tuple((1<<n)-1 for n in self.N)
        self.cap=cap(max_entries);self.used=self.queries=self.hits=self.refused=self.concrete_rows=0;self.cache={};self.pcache={}
    def members(self,a,s):
        if type(s)!=int or not 0<s<=self.FULL[a]:raise ValueError("abstract mask")
        k=(a,s)
        if k not in self.pcache:self.pcache[k]=tuple(i for i,p in enumerate(self.P[a])if s>>p&1)
        return self.pcache[k]
    def row(self,j,types,uses,sets):
        # types/sets one per distinct USED slot; uses maps kernel args
        # to slot index and may repeat (diagonal, not redraw).
        key=(j,types,uses,sets)
        if key in self.cache:self.hits+=1;return self.cache[key]
        self.queries+=1;ops=tuple(m.O[j]for m in self.M);a=ops[0].out
        if tuple(types[i]for i in uses)!=ops[0].ins or len(types)!=len(sets)or set(uses)!=set(range(len(types))):raise ValueError("alias argument layout")
        A=tuple(self.members(a,s)for a,s in zip(types,sets));O=tuple(dict.fromkeys(ops));count=prod(map(len,A))
        cost=len(O)*count*self.S[a]
        if self.cap is not None and self.used+cost>self.cap:
            self.refused+=1;return tuple({self.FULL[a]:F(1)}for _ in self.M)
        out={}
        for op in O:
            lo=[F(1)]*self.N[a];hi=[F(0)]*self.N[a]
            for x in product(*A):
                q=push(op.row(self.S,tuple(x[i]for i in uses)),self.P[a]);self.concrete_rows+=1
                for i,p in enumerate(q):lo[i]=min(lo[i],p);hi[i]=max(hi[i],p)
            D={1<<i:p for i,p in enumerate(lo)if p};delta=1-sum(lo)
            if delta:
                z=sum(1<<i for i in range(len(lo))if hi[i]>lo[i])
                if not z:raise RuntimeError("residual support")
                D[z]=D.get(z,F(0))+delta
            if sum(D.values())!=1:raise RuntimeError("normalized abstract row")
            out[op]=D
        self.used+=cost;R=tuple(out[op]for op in ops);self.cache[key]=R;return R
    def bounds(self,a,s,readout):
        V=tuple(readout[i]for i in self.members(a,s));return min(V),max(V)
    def report(self):
        return dict(partition_sizes=self.N,row_queries=self.queries,row_cache_hits=self.hits,refused_rows=self.refused,concrete_rows=self.concrete_rows,
            concrete_row_entries=self.used,cached_requests=len(self.cache),abstract_lane_records=sum(sum(map(len,R))for R in self.cache.values()),preimage_records=sum(map(len,self.pcache.values())))

def quotient_bank(B,P):
    """Exact executable quotient CP; verifies entire stochastic table
    congruence, not merely observed paths. Caller readout congruence
    separately checked by quotient_forest."""
    P=partition(B.S,P);N=tuple(max(p)+1 for p in P);O=[]
    for op in B.O:
        D={}
        for x,R in zip(allvals(B.S,op.ins),op.rows):
            k=tuple(P[a][v]for a,v in zip(op.ins,x));q=push(R,P[op.out])
            if k in D and D[k]!=q:raise ValueError("not a stochastic congruence")
            D[k]=q
        O.append(Kernel(op.ins,op.out,tuple(D[k]for k in allvals(N,op.ins))))
    return Bank(N,O,B.W)

@dataclass(frozen=True)
class Edge:
    children:tuple # sampled slot cell IDs; repeated cell ID here still independent
    uses:tuple # operation argument->sampled slot index; repeating here aliases
    op:int
    weight:object=None # bank primitive coefficient ID or None=1
    def __post_init__(self):
        object.__setattr__(self,'children',tuple(self.children));object.__setattr__(self,'uses',tuple(self.uses))
@dataclass(frozen=True)
class Cell:
    type:int
    edges:tuple
    def __post_init__(self):object.__setattr__(self,'edges',tuple(self.edges))
@dataclass(frozen=True)
class Root:
    cell:int
    readout:tuple # conditional event probability of concrete semantic value
    weight:object=None # shared-world prior OR scalar source prefactor; once
    def __post_init__(self):object.__setattr__(self,'readout',tuple(map(frac,self.readout)))
class Forest:
    """Typed acyclic packed latent derivation forest. Trusted source
    contract: edges and event root alternatives denote disjoint latent
    choices with actual weights, distinct slots conditionally independent.
    General crossing aliases require conditioning on their joint world
    or lifting shared state in each cell; not independent replay."""
    def __init__(self,cells,events):
        self.C=tuple(cells);self.E=tuple(tuple(x)for x in events)
        if not self.C or not self.E:raise ValueError("forest/events")
    def check(self,M):
        S=M.S
        def coeff(k):return k is None or type(k)==int and 0<=k<len(M.W)
        for i,C in enumerate(self.C):
            if type(C.type)!=int or not 0<=C.type<len(S):raise ValueError("cell type")
            for e in C.edges:
                if any(type(j)!=int or not 0<=j<i for j in e.children)or any(type(k)!=int or not 0<=k<len(e.children)for k in e.uses)or type(e.op)!=int or not 0<=e.op<len(M.O)or not coeff(e.weight):raise ValueError("edge ABI")
                op=M.O[e.op]
                if op.out!=C.type or op.ins!=tuple(self.C[e.children[k]].type for k in e.uses):raise ValueError("typed operation edge")
        for E in self.E:
            for r in E:
                if type(r.cell)!=int or not 0<=r.cell<len(self.C)or not coeff(r.weight)or len(r.readout)!=S[self.C[r.cell].type]or any(not 0<=x<=1 for x in r.readout):raise ValueError("event root ABI")
    def observed(self,M):
        # Complete common readout signature of every offered event,
        # exact partition refinement then handles all future operation contexts.
        self.check(M);V=[[[]for _ in range(n)]for n in M.S]
        for E in self.E:
            for r in E:
                for j,x in enumerate(r.readout):V[self.C[r.cell].type][j].append(x)
        return tuple(group(tuple(tuple(x)for x in A))for A in V)
    def original(self,M):
        """Strong direct exact finite concrete-state DP, independent
        numeric evaluation, no common circuit. Used as affordable fallback."""
        self.check(M);V=[];tot=[];terms=0
        def w(i):return F(1)if i is None else M.W[i]
        for C in self.C:
            Q=defaultdict(F)
            for e in C.edges:
                if not w(e.weight):continue
                used=tuple(sorted(set(e.uses)));at={k:i for i,k in enumerate(used)}
                p=w(e.weight)*prod((tot[j]for k,j in enumerate(e.children)if k not in at),start=F(1))
                for row in product(*(V[e.children[k]].items()for k in used)):
                    x=tuple(q[0]for q in row);z=p*prod((q[1]for q in row),start=F(1))
                    if not z:continue
                    terms+=1
                    R=M.O[e.op].row(M.S,tuple(x[at[k]]for k in e.uses))
                    for j,m in enumerate(R):
                        if m:Q[j]+=z*m
            V.append(dict(Q));tot.append(sum(Q.values(),F(0)))
        out=[];T=[]
        for E in self.E:
            T.append(sum((w(r.weight)*tot[r.cell]for r in E),F(0)))
            out.append(sum((w(r.weight)*sum((r.readout[j]*p for j,p in V[r.cell].items()),F(0))for r in E),F(0)))
        if any(not 0<=p<=q<=1 for p,q in zip(out,T)):raise ValueError("source forest event mass")
        return tuple(out),dict(semantic_tuples=terms,state_records=sum(map(len,V)),syntax_mass=tuple(T))
class Compiler:
    def __init__(self,Fst,menu,P,max_row_entries=None,max_tuples=None,max_nodes=None):
        t=perf_counter();self.M=checkmenu(menu);self.F=Fst;Fst.check(self.M[0]);self.A=Abstraction(self.M,P,max_row_entries);self.C=Circuit(max_nodes)
        self.W=[{}for _ in self.M];self.lanes={};self.rows={};self.tcap=cap(max_tuples);self.tuples=self.unknown_edges=0
        c=self.C
        def weight(k):
            if k is None:return c.one
            return self.mark((0,k),tuple(M.W[k]for M in self.M))
        self.weight=weight;V=[];T=[]
        for X in Fst.C:
            D={};total=c.zero
            def add(s,v):
                if v!=c.zero:D[s]=c.add(D.get(s,c.zero),v)
            for e in X.edges:
                w=weight(e.weight)
                if w==c.zero:continue
                allmass=self.multiply(w,(T[j]for j in e.children));total=c.add(total,allmass)
                if allmass==c.zero:continue
                used=tuple(sorted(set(e.uses)));at={k:i for i,k in enumerate(used)};uses=tuple(at[k]for k in e.uses)
                types=tuple(Fst.C[e.children[k]].type for k in used)
                p=self.multiply(w,(T[j]for k,j in enumerate(e.children)if k not in at))
                cells=tuple(V[e.children[k]]for k in used);n=prod(map(len,cells))
                if self.tcap is not None and self.tuples+n>self.tcap:
                    self.unknown_edges+=1;add(self.A.FULL[X.type],allmass);continue
                for Q in product(*(v.items()for v in cells)):
                    self.tuples+=1
                    sets=tuple(q[0]for q in Q);z=self.multiply(p,(q[1]for q in Q))
                    if z==c.zero:continue
                    # all concrete input combinations incl diagonal aliases
                    for s,k in self.row(e.op,types,uses,sets).items():add(s,c.mul(z,k))
            V.append(D);T.append(total)
        self.state_records=sum(map(len,V));L=[];U=[];N=[]
        for E in Fst.E:
            l=u=n=c.zero
            for r in E:
                w=weight(r.weight);a=Fst.C[r.cell].type;n=c.add(n,c.mul(w,T[r.cell]))
                for s,j in V[r.cell].items():
                    x,y=self.A.bounds(a,s,r.readout);q=c.mul(w,j)
                    l=c.add(l,c.mul(c.const(x),q));u=c.add(u,c.mul(c.const(y),q))
            L.append(l);U.append(u);N.append(n)
        # Keep normalization roots and both evidence endpoints. Drop only
        # structural unused nodes, not zeros at some candidate valuation.
        roots=tuple(L+U+N);R,ids,self.restriction=c.restrict(roots);self.C=R
        q=len(L);self.L=ids[:q];self.U=ids[q:2*q];self.N=ids[2*q:]
        self.W=tuple({k:D[k]for k in R.vars}for D in self.W)
        self.prep=perf_counter()-t
        self.abstract_report=self.A.report();self.A=None;self.rows=None;self.lanes=None;self.weight=None
    def mark(self,k,V):
        # Keep all varying coefficients incl zero-support birth. Same
        # coefficients across supplied menu can be fixed constants.
        if all(v==V[0]for v in V):return self.C.const(V[0])
        i=self.C.var(k)
        for D,v in zip(self.W,V):
            if k in D and D[k]!=v:raise RuntimeError("tied mark conflict")
            D[k]=v
        return i
    def row(self,j,types,uses,sets):
        key=(j,types,uses,sets)
        if key in self.rows:return self.rows[key]
        V=self.A.row(*key);i=len(self.rows);R={}
        for s in sorted(set().union(*(set(D)for D in V))):
            k=self.mark((1,i,s),tuple(D.get(s,F(0))for D in V))
            if k!=self.C.zero:R[s]=k
        self.rows[key]=R;return R
    def multiply(self,x,V):
        for v in V:x=self.C.mul(x,v)
        return x
    def outputs(self,get):
        L=tuple(map(get,self.L));U=tuple(map(get,self.U));N=tuple(map(get,self.N))
        if any(not 0<=l<=u<=n<=1 for l,u,n in zip(L,U,N)):raise ValueError("event mass/forest contract")
        return L,U,N
    def evaluate(self,m):
        V,work=self.C.values(self.W[m]);return V,self.outputs(V.__getitem__),work
    def edit(self,old,m,max_changed_records=None):
        D,work=self.C.edit(old,self.W[m],max_changed_records);return D,self.outputs(lambda i:D.get(i,old[i])),work
    def adjoint(self,get,which='lower',seeds=None):
        # Exact derivative in marked EFFECTIVE abstract coefficient
        # coordinates. For min/union rows, not a differentiable concrete
        # kernel parameterization. Tied repeated use summed by DAG.
        I=self.L if which=='lower'else self.U if which=='upper'else self.N if which=='total'else None
        if I is None:raise ValueError("output")
        V=(F(1),)*len(I)if seeds is None else tuple(map(frac,seeds))
        if len(V)!=len(I):raise ValueError("seed")
        D=defaultdict(F)
        for i,v in zip(I,V):D[i]+=v
        return self.C.reverse(get,D)
    def report(self):
        return dict(prep_seconds=self.prep,positive_state_records=self.state_records,tuple_extensions=self.tuples,unknown_whole_edges=self.unknown_edges,
            abstraction=self.abstract_report,circuit=self.C.report(),restriction=self.restriction,
            wire_bytes=tuple(len(M.wire())for M in self.M),primitive_valuation_records=sum(map(len,self.W)))

def quotient_forest(Fst,B,P):
    """Preserve every declared root emission/event readout exactly."""
    P=partition(B.S,P);Fst.check(B);E=[]
    for roots in Fst.E:
        R=[]
        for r in roots:
            a=Fst.C[r.cell].type;D={}
            for z,x in zip(P[a],r.readout):
                if z in D and D[z]!=x:raise ValueError("not readout congruence")
                D[z]=x
            R.append(Root(r.cell,tuple(D[z]for z in range(max(P[a])+1)),r.weight))
        E.append(tuple(R))
    return Forest(Fst.C,E)

@dataclass(frozen=True)
class Event:
    raw:bytes
    stopped:bool=True
    count:int=1
    def __post_init__(self):
        if type(self.raw)!=bytes or type(self.stopped)!=bool or type(self.count)!=int or self.count<=0:raise ValueError("event")
def factors(V,D,fee):
    if any(not v for v in V):return None # product zero
    S=Counter({2:-8*fee})
    for v,d in zip(V,D):
        if not 0<v<=1:raise ValueError("event mass")
        S[v.numerator]+=d.count;S[v.denominator]-=d.count
    return {n:k for n,k in S.items()if n>1 and k}
def compare(A,B,max_ratio_bits=None):
    """Exact integer ratio fallback, width preflight; None is unknown,
    not tie. Named integer width bound, not Python memory/wall bound."""
    if A is None:return (0 if B is None else -1),0
    if B is None:return 1,0
    S=Counter(A);S.subtract(B)
    p=sum(n.bit_length()*k for n,k in S.items()if k>0)+1
    q=sum(n.bit_length()*-k for n,k in S.items()if k<0)+1
    z=max(p,q)
    if max_ratio_bits is not None and z>max_ratio_bits:return None,z
    a=b=1
    for n,k in S.items():
        if k>0:a*=n**k
        elif k<0:b*=n**(-k)
    return (a>b)-(a<b),z

def certified_menu(bounds,wires,counts,max_ratio_bits=None,extra_bytes=None):
    """Choose an attained finite-menu maximum of exact raw likelihood
    times 2^-codebits if interval endpoints certify it; otherwise defer.
    Each arm's lower and upper tuple must refer to the SAME model and
    common events. Additional per-arm source CP bytes must be charged
    if not shared. No winner-by-marginal-event splicing."""
    cap(max_ratio_bits);W=tuple(wires);B=tuple(bounds);counts=tuple(counts)
    if not W or len(W)!=len(B)or any(type(x)!=int or x<=0 for x in counts):raise ValueError("finite menu/counts")
    X=(0,)*len(W)if extra_bytes is None else tuple(extra_bytes)
    if len(X)!=len(W)or any(type(x)!=int or x<0 for x in X):raise ValueError("extra code fee")
    D=tuple(Event(b'',True,c)for c in counts);L=[];U=[]
    for (l,u),w,b in zip(B,W,X):
        if len(l)!=len(D)or len(u)!=len(D)or any(not 0<=a<=z<=1 for a,z in zip(l,u)):raise ValueError("likelihood bounds")
        L.append(factors(l,D,len(w)+b));U.append(factors(u,D,len(w)+b))
    checks=[];width=0
    for i,a in enumerate(L):
        if a is None:continue
        ok=True
        for j,b in enumerate(U):
            if i==j:continue
            s,k=compare(a,b,max_ratio_bits);width=max(width,k);checks.append((i,j,s,k))
            if s is None or s<0 or s==0 and j<i:ok=False;break
        if ok:return i,dict(comparisons=checks,ratio_width_upper=width,status="certified menu maximum")
    return None,dict(comparisons=checks,ratio_width_upper=width,status="all zero"if all(b is None for b in U)else"unresolved")

@dataclass(frozen=True)
class MomentRule:
    """Fixed stationary syntax rule. X=toll+sum_i gain_i X_child_i.
    Each child coordinate is a separate sampled slot. A repeated use
    of one slot belongs in its gain, not a second independent child."""
    out:int
    probability:F
    children:tuple
    toll:F
    gains:tuple
    def __post_init__(self):
        object.__setattr__(self,'probability',frac(self.probability))
        object.__setattr__(self,'children',tuple(self.children))
        object.__setattr__(self,'toll',frac(self.toll))
        object.__setattr__(self,'gains',tuple(map(frac,self.gains)))
        if not 0<=self.probability<=1 or self.toll<0 or len(self.gains)!=len(self.children)or any(g<0 for g in self.gains):raise ValueError("weighted rule")
def solve(A,b):
    """Exact rational elimination; returns None for singular system."""
    n=len(b);V=[list(map(frac,row))+[frac(z)]for row,z in zip(A,b)]
    for i in range(n):
        j=next((j for j in range(i,n)if V[j][i]),None)
        if j is None:return None
        V[i],V[j]=V[j],V[i];h=V[i][i];V[i]=[z/h for z in V[i]]
        for j in range(n):
            if j==i:continue
            h=V[j][i]
            if h:V[j]=[x-h*y for x,y in zip(V[j],V[i])]
    return tuple(row[-1]for row in V)
def matdot(A,x):return tuple(sum((a*b for a,b in zip(row,x)),F(0))for row in A)
def stable_solve(M,b):
    """Finite nonnegative matrix sufficient-and-necessary certificate
    for spectral radius<1 on the whole supplied matrix. If absent,
    return unresolved for moment bounds (zero-source components etc.).
    """
    n=len(M);A=tuple(tuple(F(i==j)-v for j,v in enumerate(row))for i,row in enumerate(M))
    h=solve(A,(F(1),)*n)
    if h is None or any(v<1 for v in h)or any(x!=y-1 for x,y in zip(matdot(M,h),h)):return None,None
    x=solve(A,b)
    if x is None or any(v<0 for v in x)or any(v!=u+w for v,u,w in zip(x,b,matdot(M,x))):raise RuntimeError("positive resolvent")
    return x,h
def resource_moments(n,rules):
    """Exact first/second moments of a stationary nonnegative linear
    recursive reward on the proper syntax law, if the associated full
    matrix is subcritical. All types checked; failure not claimed as
    divergence. For general history-adapted rows use common positive
    supersolutions, not this stationary equality."""
    rules=tuple(rules)
    if type(n)!=int or n<1 or any(type(r.out)!=int or not 0<=r.out<n or any(type(a)!=int or not 0<=a<n for a in r.children)for r in rules):raise ValueError("typed rules")
    if any(sum(r.probability for r in rules if r.out==i)!=1 for i in range(n)):raise ValueError("normalized syntax")
    def matrix(k):
        M=[[F(0)]*n for _ in range(n)]
        for r in rules:
            for a,g in zip(r.children,r.gains):M[r.out][a]+=r.probability*(g**k if k else 1)
        return tuple(map(tuple,M))
    calls,h=stable_solve(matrix(0),(F(1),)*n)
    if calls is None:return dict(calls=None,first=None,second=None)
    b=[F(0)]*n
    for r in rules:b[r.out]+=r.probability*r.toll
    M1=matrix(1);x,h1=stable_solve(M1,b)
    result=dict(calls=calls,call_potential=h,first=x,first_potential=h1,second=None,M1=M1)
    if x is None:return result
    b=[F(0)]*n
    for r in rules:
        z=[g*x[a]for a,g in zip(r.children,r.gains)]
        b[r.out]+=r.probability*(r.toll**2+2*r.toll*sum(z)+2*sum(z[i]*z[j]for i in range(len(z))for j in range(i+1,len(z))))
    M2=matrix(2);y,h2=stable_solve(M2,b)
    # In scalar case positive forcing and M2>=1 proves infinity if
    # real second moment finite would satisfy impossible balance.
    second="infinite"if n==1 and b[0]>0 and M2[0][0]>=1 else y
    return dict(result,second=second,second_potential=h2,M2=M2,second_forcing=tuple(b))

def fixed_subset_mass(raw,modulus=None,max_states=None):
    """Exact complete raw likelihood for ONE fixed proper grammar:
    A -> '+' B A / '!' (half); B -> '*' N, hidden include/exclude
    (half each); N -> '0' N / '1' N / '.' (third each).
    The root returns a sum, N returns little-endian positional value.
    Output then emits 'Z'+canonical binary numeral. Modulus mode is
    a same-latent-subset upper bound, NOT exact integer mass.
    Refusal is [0,syntax mass], never treating omitted paths as zero.
    This is a proof witness for fixed-model #P hardness, not a learned
    natural raw parser or a benchmark."""
    if type(raw)!=bytes or modulus is not None and(type(modulus)!=int or modulus<2):raise ValueError("raw/modulus")
    cap(max_states);i=digits=0;weights=[]
    while raw.startswith(b'+*',i):
        i+=2;start=i;a=0;place=1
        while i<len(raw)and raw[i]in(48,49):
            a+=(raw[i]-48)*place;place*=2;i+=1
        if not raw.startswith(b'.',i):return F(0),F(0)
        digits+=i-start+1;weights.append(a);i+=1
    if not raw.startswith(b'!Z',i):return F(0),F(0)
    v=raw[i+2:];neg=v.startswith(b'-')
    if neg:v=v[1:]
    if not v or any(b not in(48,49)for b in v)or len(v)>1 and v[0]==48 or neg:return F(0),F(0)
    y=0
    for b in v:y=2*y+b-48
    n=len(weights);unit=F(1,(1<<(2*n+1))*3**digits);total=unit*(1<<n)
    W={0:1}
    if max_states==0:return F(0),total
    for a in weights:
        D=defaultdict(int)
        for x,c in W.items():
            z=x+a;z=z if modulus is None else z%modulus;D[x]+=c;D[z]+=c
            if max_states is not None and len(D)>max_states:return F(0),total
        W=dict(D)
    z=unit*W.get(y if modulus is None else y%modulus,0)
    return (z,z)if modulus is None else(F(0),z)
