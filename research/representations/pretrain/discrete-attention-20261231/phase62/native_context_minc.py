"""Exact native deterministic context+launch-gate machine quotient.
Works from frozen QCompiled and actual causal gate output, not data.
Compare phase-blind Moore quotient and reachable phase-specific
quotient against strong direct compact tables; no hidden raw fit.
"""
from collections import deque,defaultdict,Counter
from dataclasses import dataclass
from bisect import bisect_left
from fractions import Fraction as F
from math import gcd
from time import perf_counter
from hashlib import sha256
import json
from ctw_mdl import uv,vi
from ctw_quant_joint import QModel
from ctw_quant_ac import QCompiled
from causal_gate_codec import unpack as gate_unpack,odds as gate_odds

def norm(row):
    a,b=row;g=gcd(a,b)
    if min(a,b)<=0:raise ValueError('positive base odds')
    return a//g,b//g

@dataclass
class Graph:
    trans:tuple
    colors:tuple
    mode:int #0 full phase-vector, 1 reachable product phase
    def __post_init__(self):
        n=len(self.trans)
        if not n or len(self.colors)!=n or any(len(x)!=2 or any(not 0<=j<n for j in x) for x in self.trans):raise ValueError('reachable deterministic graph')

def source_graph(A,prob_ids,gate_ids,mode):
    """BFS reachable causal AC graph; no target corpus. Phase-aware
    graph includes actual phase, phase-blind conservatively preserves
    all eight rows at every reachable AC state."""
    start=A.state if mode==0 else (A.state,0)
    Q=[start];ids={start:0};T=[];C=[]
    for v in Q:
        if mode==0:
            s=v;dest=tuple(A.ch[b][s] for b in (0,1))
            C.append(tuple(prob_ids[A.out[8*s+p]] for p in range(8))+(gate_ids[A.out[8*s]],))
        else:
            s,p=v;dest=tuple((A.ch[b][s],(p+1)%8) for b in (0,1))
            C.append((p,prob_ids[A.out[8*s+p]],gate_ids[A.out[8*s]] if p==0 else -1))
        out=[]
        for w in dest:
            if w not in ids:ids[w]=len(Q);Q.append(w)
            out.append(ids[w])
        T.append(tuple(out))
    return Graph(tuple(T),tuple(C),mode),len(Q)

def moore(G):
    """Hopcroft split refinement with output colors. Keep larger
    original block, update only smaller new block. Exact certificate
    verifies every source transition/class and output at completion."""
    t=perf_counter();n=len(G.trans);groups=defaultdict(set)
    for i,c in enumerate(G.colors):groups[c].add(i)
    B=[groups[c] for c in sorted(groups)];at=[0]*n
    for j,x in enumerate(B):
        for i in x:at[i]=j
    inv=[[[] for _ in range(n)] for _ in range(2)]
    for i,row in enumerate(G.trans):
        for a,d in enumerate(row):inv[a][d].append(i)
    queue=deque((j,a) for j in range(len(B)) for a in range(2));active=set(queue);splits=pred=0
    while queue:
        j,a=queue.popleft();active.discard((j,a));X=defaultdict(list)
        for d in B[j]:
            for i in inv[a][d]:X[at[i]].append(i);pred+=1
        for k,row in X.items():
            if len(row)==len(B[k]):continue
            left=set(row);right=B[k]-left
            if len(left)>len(right):left,right=right,left
            # Original worklist entry refers to retained larger part;
            # the new smaller part must be scheduled either way.
            B[k]=right;l=len(B);B.append(left);splits+=1
            for i in left:at[i]=l
            for a1 in (0,1):
                key=l,a1
                if key not in active:active.add(key);queue.append(key)
    rep=tuple(min(x) for x in B)
    Q=[at[0]];canon={Q[0]:0};T=[];C=[]
    for j in Q:
        i=rep[j];C.append(G.colors[i]);row=[]
        for d in G.trans[i]:
            k=at[d]
            if k not in canon:canon[k]=len(Q);Q.append(k)
            row.append(canon[k])
        T.append(tuple(row))
    if len(Q)!=len(B):raise ArithmeticError('reachable quotient')
    M=Graph(tuple(T),tuple(C),G.mode);phi=tuple(canon[at[i]] for i in range(n))
    for i,k in enumerate(phi):
        if G.colors[i]!=M.colors[k] or tuple(phi[j] for j in G.trans[i])!=M.trans[k]:raise ArithmeticError('Moore congruence')
    return M,phi,dict(original_states=n,quotient_states=len(T),partition_splits=splits,inverse_edge_visits=pred,proof_checks=n,seconds=perf_counter()-t)

def width(n):
    if n<1:raise ValueError('positive finite alphabet')
    return (n-1).bit_length()
def bitpack(V,n):
    b=width(n);out=bytearray();z=k=0
    for v in V:
        if not 0<=v<n:raise ValueError('table alphabet')
        z|=v<<k;k+=b
        while k>=8:out.append(z&255);z>>=8;k-=8
    if k:out.append(z&255)
    return bytes(out)

class Col:
    def __init__(self,w,p,m,n):
        self.m=m;self.n=n;self.b=width(n);z=(m*self.b+7)//8
        if p+z>len(w):raise ValueError('truncated packed column')
        self.data=memoryview(w)[p:p+z];self.end=p+z
        if z and m*self.b%8 and self.data[-1]>>(m*self.b%8):raise ValueError('nonzero column padding')
        for i in range(m):
            if self.get(i)>=n:raise ValueError('packed column value')
    def get(self,i):
        if not 0<=i<self.m:raise IndexError('column')
        if not self.b:return 0
        q=i*self.b;j,k=divmod(q,8);z=(self.b+k+7)//8
        return (int.from_bytes(self.data[j:j+z],'little')>>k)&((1<<self.b)-1)

def mapwire(V,n):
    V=tuple(V);dense=b'\0'+bitpack(V,n);C=Counter(V);omit=Counter();total=0
    for i,a in enumerate(V):
        b=len(uv(i))+len(uv(a));omit[a]+=b;total+=b
    r=min(C,key=lambda a:(len(uv(a))+len(uv(len(V)-C[a]))+total-omit[a],uv(a)))
    D=tuple((i,a) for i,a in enumerate(V) if a!=r)
    sparse=b'\1'+uv(r)+uv(len(D))+b''.join(uv(i)+uv(a) for i,a in D)
    return min(dense,sparse,key=lambda w:(len(w),w))

class Map:
    def __init__(self,w,p,m,n):
        self.m=m;self.n=n;self.c=None;self.pos=self.refs=();self.default=0
        if p>=len(w):raise ValueError('map tag')
        tag=w[p];p+=1;self.mode=tag
        if tag==0:self.c=Col(w,p,m,n);p=self.c.end
        elif tag==1:
            r,p=vi(w,p);k,p=vi(w,p);P=[];R=[];old=-1
            if r>=n:raise ValueError('map default')
            for _ in range(k):
                i,p=vi(w,p);a,p=vi(w,p)
                if not old<i<m or not 0<=a<n or a==r:raise ValueError('sparse map')
                P.append(i);R.append(a);old=i
            self.default=r;self.pos=tuple(P);self.refs=tuple(R)
        else:raise ValueError('map tag')
        self.end=p
    def get(self,i):
        if not 0<=i<self.m:raise IndexError('map')
        if self.c is not None:return self.c.get(i)
        j=bisect_left(self.pos,i);return self.refs[j] if j<len(self.pos) and self.pos[j]==i else self.default

def tablewire(rows,limits):
    rows=tuple(rows);lim=tuple(limits)
    if not rows or any(len(r)!=len(lim) for r in rows):raise ValueError('nonempty actual table')
    direct=b'\0'+b''.join(bitpack((r[j] for r in rows),n) for j,n in enumerate(lim))
    D=tuple(sorted(set(rows)));at={r:i for i,r in enumerate(D)}
    pooled=b'\1'+uv(len(D))+b''.join(bitpack((r[j] for r in D),n) for j,n in enumerate(lim))+mapwire(tuple(at[r] for r in rows),len(D))
    return min(direct,pooled,key=lambda w:(len(w),w))

class Table:
    def __init__(self,w,p,m,limits):
        self.m=m;self.limits=tuple(limits);self.map=None;self.cols=[]
        if p>=len(w):raise ValueError('table tag')
        start=p;tag=w[p];p+=1;self.mode=tag
        n=m
        if tag==1:
            n,p=vi(w,p)
            if not 1<=n<=m:raise ValueError('row dictionary')
        elif tag!=0:raise ValueError('table tag')
        for z in self.limits:
            q=Col(w,p,n,z);self.cols.append(q);p=q.end
        if tag==1:
            self.map=Map(w,p,m,n);p=self.map.end
        self.n=n;self.end=p;self.bytes=p-start
    def get(self,i,j):
        if self.map is not None:i=self.map.get(i)
        return self.cols[j].get(i)
    def row(self,i):return tuple(self.get(i,j) for j in range(len(self.cols)))
    def report(self):return dict(rows=self.m,dictionary_rows=self.n,mode=self.mode,map_mode=None if self.map is None else self.map.mode,
        sparse_records=0 if self.map is None else len(self.map.pos),bytes=self.bytes)

def layout(G):
    """Encode reachable graph in global or phase-local IDs. Phase
    marker is external during raw bit observation; no guessed phase."""
    n=len(G.trans)
    if G.mode==0:return (n,),0,(G.trans,),(G.colors,),tuple(range(n))
    groups=tuple(tuple(i for i,c in enumerate(G.colors) if c[0]==p) for p in range(8))
    if any(not q for q in groups):raise ArithmeticError('all phases reachable')
    ids=[0]*n
    for q in groups:
        for j,i in enumerate(q):ids[i]=j
    T=[];C=[]
    for p,q in enumerate(groups):
        for i in q:
            if any(G.colors[j][0]!=(p+1)%8 for j in G.trans[i]):raise ArithmeticError('phase transition')
        T.append(tuple(tuple(ids[j] for j in G.trans[i]) for i in q))
        C.append(tuple(G.colors[i][1:] if p==0 else (G.colors[i][1],) for i in q))
    return tuple(map(len,groups)),ids[0],tuple(T),tuple(C),tuple(ids)

def pack_machine(G,rows,gates,K,digest):
    counts,start,T,C,ids=layout(G);r=len(rows);g=len(gates);mode=G.mode
    if len(digest)!=32 or K<0:raise ValueError('frozen model identity')
    out=bytearray(b'NCM1'+bytes([mode])+digest+uv(K)+uv(r)+uv(g))
    for a,b in rows+gates:out+=uv(a)+uv(b)
    for n in counts:out+=uv(n)
    out+=uv(start)
    for p,n in enumerate(counts):
        dest=counts[(p+1)%len(counts)];out+=tablewire(T[p],(dest,dest))
        limit=(r,)*8+(g,) if mode==0 else (r,g) if p==0 else (r,)
        out+=tablewire(C[p],limit)
    return bytes(out),ids

class Machine:
    """Packed executable exact raw bit probability + phase0 gate.
    No original base graph required at runtime, frozen provenance ID."""
    def __init__(self,w,expected=None):
        self.w=bytes(w);w=self.w
        if w[:4]!=b'NCM1' or len(w)<37 or w[4] not in (0,1):raise ValueError('NCM1')
        self.mode=w[4];self.digest=w[5:37];p=37
        if expected is not None and self.digest.hex()!=expected:raise ValueError('model identity')
        self.K,p=vi(w,p);nr,p=vi(w,p);ng,p=vi(w,p)
        if not nr or not ng:raise ValueError('odds/gates')
        R=[]
        for _ in range(nr+ng):
            a,p=vi(w,p);b,p=vi(w,p);R.append((a,b))
        self.rows=tuple(R[:nr]);self.gates=tuple(R[nr:])
        if self.rows!=tuple(sorted(set(map(norm,self.rows)))) or self.gates!=tuple(sorted(set(map(gate_odds,self.gates)))):raise ValueError('canonical tickets')
        counts=[]
        for _ in range(8 if self.mode else 1):n,p=vi(w,p);counts.append(n)
        if any(not n for n in counts):raise ValueError('state groups')
        self.counts=tuple(counts);self.start,p=vi(w,p)
        if self.start>=counts[0]:raise ValueError('initial')
        self.T=[];self.O=[]
        for i,n in enumerate(counts):
            dest=counts[(i+1)%len(counts)];a=Table(w,p,n,(dest,dest));p=a.end;self.T.append(a)
            lim=(nr,)*8+(ng,) if not self.mode else (nr,ng) if i==0 else (nr,)
            b=Table(w,p,n,lim);p=b.end;self.O.append(b)
        if p!=len(w):raise ValueError('machine trailing bytes')
        self.reset()
    def reset(self):self.state=self.start;self.phase=0
    def probid(self,s,p):return self.O[p if self.mode else 0].get(s,0 if self.mode else p)
    def gateid(self,s):return self.O[0].get(s,1 if self.mode else 8)
    def gate(self):
        if self.phase:raise ValueError('launch only at byte boundary')
        return self.gates[self.gateid(self.state)]
    def bitrow(self):return self.rows[self.probid(self.state,self.phase)]
    def predict_bit(self,b):
        if b not in (0,1):raise ValueError('bit')
        r=self.bitrow();return F(r[b],sum(r))
    def advance(self,s,p,b):return self.T[p if self.mode else 0].get(s,b)
    def observe_bit(self,b):
        if b not in (0,1):raise ValueError('bit')
        self.state=self.advance(self.state,self.phase,b);self.phase=(self.phase+1)%8
    def observe(self,c):
        if self.phase or not 0<=c<256:raise ValueError('raw byte boundary')
        z=F(1)
        for p in range(7,-1,-1):
            b=c>>p&1;z*=self.predict_bit(b);self.observe_bit(b)
        return z
    def report(self):
        return dict(mode='phase-local' if self.mode else 'shared AC state',states=sum(self.counts),groups=self.counts,bytes=len(self.w),
            odds_rows=len(self.rows),gate_rows=len(self.gates),transition_tables=[x.report() for x in self.T],output_tables=[x.report() for x in self.O],
            sha=sha256(self.w).hexdigest())

def certify(G,phi,Q,ids,M):
    """Exact all reachable states, not trace sampling. phi maps source
    graph to quotient graph; ids maps quotient graph to local IDs."""
    n=len(G.trans)
    for i in range(n):
        j=phi[i];s=ids[j];c=G.colors[i]
        if not G.mode:
            if tuple(M.probid(s,p) for p in range(8))+(M.gateid(s),)!=c:raise ArithmeticError('decoded vector color')
            for b,k in enumerate(G.trans[i]):
                if M.advance(s,0,b)!=ids[phi[k]]:raise ArithmeticError('decoded transition')
        else:
            p,r,g=c
            if M.probid(s,p)!=r or p==0 and M.gateid(s)!=g:raise ArithmeticError('decoded phase color')
            for b,k in enumerate(G.trans[i]):
                if M.advance(s,p,b)!=ids[phi[k]]:raise ArithmeticError('decoded phase transition')
    if M.start!=ids[phi[0]]:raise ArithmeticError('initial quotient')
    return n

def compile(w,expected=None):
    t=perf_counter();w=bytes(w);d=sha256(w).digest()
    if expected is not None and d.hex()!=expected:raise ValueError('frozen CP')
    C=gate_unpack(w);B=QModel(C.base);A=QCompiled(B)
    R=tuple(sorted(set(norm(r) for r in A.rows.values())));G=tuple(sorted(set(gate_odds(C.gate(q)) for q in A.rows)))
    rr={r:i for i,r in enumerate(R)};gg={g:i for i,g in enumerate(G)}
    pm={q:rr[norm(r)] for q,r in A.rows.items()};gm={q:gg[gate_odds(C.gate(q))] for q in A.rows}
    prep=perf_counter()-t;Wires={};stats=[]
    for mode in (0,1):
        t0=perf_counter();X,n=source_graph(A,pm,gm,mode);reach=perf_counter()-t0
        t0=perf_counter();Q,phi,M=moore(X)
        for tag,Y,P in [('direct',X,tuple(range(n))),('minimal',Q,phi)]:
            q0=perf_counter();b,ids=pack_machine(Y,R,G,C.K,d);D=Machine(b,expected)
            checked=certify(X,P,Y,ids,D);v=D.report();v.update(kind=tag,reachable_states=n,source_graph_seconds=reach,
                minimize=M if tag=='minimal' else None,pack_decode_certify_seconds=perf_counter()-q0,proof_checks=checked)
            key=(mode,tag);Wires[key]=b;stats.append(v)
    return Wires,dict(model_bytes=len(w),model_SHA=d.hex(),base_bytes=len(C.base),K=C.K,default_gate=C.default,
        overrides=len(C.overrides()),ac=A.log,context_compile_seconds=prep,candidates=stats,total_seconds=perf_counter()-t)

def compile_direct(w,expected=None):
    """Regenerate strongest already-priced direct global table for
    native comparator, without repeating actual minimization."""
    t=perf_counter();w=bytes(w);d=sha256(w).digest()
    if expected is not None and d.hex()!=expected:raise ValueError('frozen CP')
    C=gate_unpack(w);B=QModel(C.base);A=QCompiled(B)
    R=tuple(sorted(set(norm(r) for r in A.rows.values())));G=tuple(sorted(set(gate_odds(C.gate(q)) for q in A.rows)))
    rr={r:i for i,r in enumerate(R)};gg={g:i for i,g in enumerate(G)}
    pm={q:rr[norm(r)] for q,r in A.rows.items()};gm={q:gg[gate_odds(C.gate(q))] for q in A.rows}
    X,n=source_graph(A,pm,gm,0);b,ids=pack_machine(X,R,G,C.K,d);M=Machine(b,expected)
    certify(X,tuple(range(n)),X,ids,M)
    return b,dict(bytes=len(b),sha=sha256(b).hexdigest(),proof_checks=n,seconds=perf_counter()-t)
if __name__=='__main__':
    from pathlib import Path
    import sys
    p,h,o=sys.argv[1:]
    b,r=compile_direct(Path(p).read_bytes(),h);Path(o).write_bytes(b);print(json.dumps(r))

