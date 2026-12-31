"""KWR1 joint structural public writer/read memory acquisition.

Common protocol: externally reset byte documents; LF completed record,
TAB observed launch marker. No task names, statement types, supporting
facts, target extent, entity/relation dictionary or hand-coded simulator.
Lexer is a generic byte-run convention (word byte runs, individual
punctuation, TAB retained; spaces ignored). Actual learned literal guard
patterns and capture projections in CP. Initial finite offers: one token
key and one distinct token value in writer, one token key in reader; all
other tokens literal, variable observed record lengths. General runtime
supports arbitrary tuple projections and multiwriter unions.

Writer updates occur at actual LF completion, regardless of latent origin.
Stored nonempty byte tokens joined by space and terminated LF, no TAB/LF
inside. Reads launch only after TAB. Any compatible native emission bypasses
no other active launch; exact whole raw marginal factorizes over launch
onsets against any causal positive singleton byte base. Mismatch debits,
strict final censor included. Source-only color predecessor join computes
matching pair support WITHOUT assuming gold semantic facts. Multiple
writers share last-write map, actual overwrite effects recompiled jointly.

Finite structural/odds proposals; no global optimum, no heldout tuning.
"""
from pathlib import Path
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,Counter
from time import perf_counter
from bisect import bisect_left,bisect_right
import argparse,hashlib,json,resource
from reward_transducer_search import uv,blob,Reader,Meter,Refuse
from frozen_context_native import ExactFrozen
from morphology_raw_prequential import log_ticks,ceil,root_neighbor,width_caps
from anchored_lexical_fresh import Grouped,geometric_bin

def wordbyte(x):return x>=128 or 48<=x<=57 or 65<=x<=90 or 97<=x<=122 or x==95
def lex(w):
    w=bytes(w);A=[];i=0
    while i<len(w):
        c=w[i]
        if c in (9,10):A.append(bytes([c]));i+=1;continue
        if c in (11,12,13,32):i+=1;continue
        j=i+1
        if wordbyte(c):
            while j<len(w)and wordbyte(w[j]):j+=1
        A.append(w[i:j]);i=j
    return tuple(A)

@dataclass(frozen=True)
class Schema:
    guard:tuple # bytes or None capture positions
    key:tuple # selected token indices
    value:tuple=()
    def __post_init__(self):
        if not self.guard or not self.key or any(not 0<=i<len(self.guard)for i in self.key+self.value)or len(set(self.key))!=len(self.key)or any(x is not None and not x for x in self.guard):raise ValueError('schema')
    def wire(self):
        return uv(len(self.guard))+b''.join(b'\0'if x is None else b'\1'+blob(x)for x in self.guard)+uv(len(self.key))+b''.join(uv(i)for i in self.key)+uv(len(self.value))+b''.join(uv(i)for i in self.value)
    @classmethod
    def read(cls,z):
        R=Reader(z);A=[]
        for _ in range(R.uint()):
            t=R.raw(1)[0]
            if t not in (0,1):raise ValueError('guard tag')
            A.append(R.word()if t else None)
        K=tuple(R.uint()for _ in range(R.uint()));V=tuple(R.uint()for _ in range(R.uint()));S=cls(tuple(A),K,V)
        if R.i!=len(R.b)or S.wire()!=z:raise ValueError('canonical schema')
        return S
    def match(self,X):
        if len(X)!=len(self.guard)or any(a is not None and a!=x for a,x in zip(self.guard,X)):return None
        k=tuple(X[i]for i in self.key);v=tuple(X[i]for i in self.value)
        if any(b'\t'in x or b'\n'in x for x in k):return None
        return k,v

def emit(v):
    return b' '.join(v)+b'\n' if v and all(x and b'\t'not in x and b'\n'not in x for x in v)else None

@dataclass(frozen=True)
class Module:
    reader:Schema
    writers:tuple
    rate:F
    def __post_init__(self):
        W=tuple(sorted(set(self.writers),key=lambda w:w.wire()));r=F(self.rate)
        if self.reader.value or not W or any(len(w.key)!=len(self.reader.key)or not w.value for w in W)or r<=0:raise ValueError('writer/read module')
        object.__setattr__(self,'writers',W);object.__setattr__(self,'rate',r)
    def key(self):return (self.reader.wire(),tuple(w.wire()for w in self.writers))
class Model:
    def __init__(self,base,modules=()):
        self.base=bytes(base);self.modules=tuple(sorted(modules,key=lambda m:m.key()))
        if len({m.key()for m in self.modules})!=len(self.modules):raise ValueError('duplicate module')
    def wire(self):
        if not self.modules:return self.base
        A=b'KWR1'+blob(self.base);M=self.modules
        s=A+b'\0'+uv(len(M))+b''.join(blob(m.reader.wire())+uv(len(m.writers))+b''.join(blob(w.wire())for w in m.writers)+uv(m.rate.numerator)+uv(m.rate.denominator)for m in M)
        D=tuple(sorted({w.wire()for m in M for w in m.writers+(m.reader,)}));I={w:i for i,w in enumerate(D)}
        t=A+b'\1'+uv(len(D))+b''.join(blob(w)for w in D)+uv(len(M))+b''.join(uv(I[m.reader.wire()])+uv(len(m.writers))+b''.join(uv(I[w.wire()])for w in m.writers)+uv(m.rate.numerator)+uv(m.rate.denominator)for m in M)
        return min((s,t),key=lambda z:(len(z),z))
    @classmethod
    def read(cls,z):
        if not z.startswith(b'KWR1'):return cls(z)
        R=Reader(z);R.raw(4);B=R.word();k=R.raw(1)[0]
        if k not in (0,1):raise ValueError('code mode')
        D=tuple(Schema.read(R.word())for _ in range(R.uint()))if k else ()
        def get():return D[R.uint()]if k else Schema.read(R.word())
        M=[]
        for _ in range(R.uint()):
            r=get();W=tuple(get()for _ in range(R.uint()));M.append(Module(r,W,F(R.uint(),R.uint())))
        X=cls(B,M)
        if R.i!=len(R.b)or X.wire()!=z:raise ValueError('canonical KWR1')
        return X

@dataclass(frozen=True)
class Query:
    doc:int
    at:int
    pattern:int
    residual:bytes # actual raw prefix through first LF or external censor
    inverse:F
    upper_ticks:int

class Source:
    def __init__(self,raw,offsets,base,C,inverse_ledger=None):
        self.raw=raw;self.offsets=tuple(offsets);self.base=base;self.C=C;self.N=len(raw);self.Q=[];self.L=[];self.line_types=[];self.query_types=[];self.lid={};self.qid={}
        if self.offsets[0]or self.offsets[-1]!=len(raw)or any(a>b for a,b in zip(self.offsets,self.offsets[1:])):raise ValueError('offsets')
        self.bits=(8*max(1,len(raw))).bit_length()+8
        B=ExactFrozen(base);cache={};named=0;used=set()
        for d,(a,b)in enumerate(zip(self.offsets,self.offsets[1:])):
            p=a
            while p<b:
                C.charge();e=raw.find(b'\n',p,b);h=b if e<0 else e+1;line=raw[p:e if e>=0 else b]
                # Each actual TAB onset, including multiple markers in one
                # record. Complete/strict compatibility is raw, not a gold
                # target annotation. Matching emitted words contain no TAB.
                j=0
                while True:
                    t=line.find(b'\t',j)
                    if t<0:break
                    i=p+t+1;X=lex(line[:t]);q=self.qid.get(X)
                    if q is None:q=len(self.query_types);self.qid[X]=q;self.query_types.append(X);named+=len(X)+1
                    rem=raw[i:h];P=F(1)
                    if inverse_ledger is not None:
                        item=inverse_ledger[i]
                        if len(item)==3:
                            d0,end,inv=item
                            if d0!=d:raise ValueError('inverse ledger document')
                        else:end,inv=item
                        if end!=h or inv<1:raise ValueError('exact inverse ledger extent/mass')
                        used.add(i)
                    else:
                        for k in range(i,h):
                            C.charge();l=B.leaf(raw[max(a,k-B.D):k]);key=(l,raw[k]);v=cache.get(key)
                            if v is None:v=B.probability(*key);cache[key]=v
                            P*=v
                        inv=1/P
                    u=log_ticks(inv,self.bits)[1];z=len(self.Q);self.Q.append(Query(d,i,q,rem,inv,u));named+=1;C.charge(0,named+len(cache));j=t+1
                if e>=0:
                    X=lex(line);n=self.lid.get(X)
                    if n is None:n=len(self.line_types);self.lid[X]=n;self.line_types.append(X);named+=len(X)+1
                    self.L.append((d,h,n));named+=1;C.charge(0,named+len(cache))
                p=h
        if inverse_ledger is not None and used!=set(inverse_ledger):raise ValueError('inverse ledger unmatched onset')
        self.named=named;self.base_cache=len(cache)
    def bank(self):
        """Distinct observed record types; all literal guards and capture
        layouts in declared minimal one-key/one-value family. Writer pieces may have one observed key (joint
        union can give cross-key support); reader needs >=2 distinct
        observed keys. Final module must match across >=2 distinct keys.
        No imposed semantic label or individual writer support threshold."""
        C=self.C
        def build(types,writer):
            schemas={};keys=[];R=[];key_records=event_records=0
            for X in types:
                A=[]
                for k in range(len(X)):
                    if X[k] in (b'\t',b'\n'):continue # invalid key literal frame markers excluded in this offered family
                    for v in (range(len(X))if writer else(-1,)):
                        C.charge()
                        if writer and (v==k or not emit((X[v],))):continue
                        G=tuple(None if i in(k,v)else x for i,x in enumerate(X));S=Schema(G,(k,),(v,)if writer else());w=S.wire();j=schemas.get(w)
                        if j is None:j=len(keys);schemas[w]=j;keys.append(set())
                        K=(X[k],)
                        if K not in keys[j]:key_records+=1;keys[j].add(K)
                        A.append((j,K,emit((X[v],))if writer else None));event_records+=1
                        C.charge(0,self.named+len(schemas)+key_records+event_records)
                R.append(tuple(A))
            W=tuple(w for w,j in sorted(schemas.items(),key=lambda z:z[1])if len(keys[j])>=(1 if writer else 2));I={w:i for i,w in enumerate(W)};J={j:I[w]for w,j in schemas.items()if w in I}
            return tuple(Schema.read(w)for w in W),tuple(tuple((J[j],k,v)for j,k,v in A if j in J)for A in R)
        self.W,self.Wtypes=build(self.line_types,True);self.R,self.Rtypes=build(self.query_types,False);self.Wwire=tuple(w.wire()for w in self.W);self.Rwire=tuple(r.wire()for r in self.R)
        self.named+=sum(map(len,self.Wtypes))+sum(map(len,self.Rtypes))+len(self.W)+len(self.R)
        self.Wocc=[defaultdict(list)for _ in self.W];self.Rocc=[[]for _ in self.R];n=0
        # Store chronological per-writer key occurrences for exact union replay.
        for d,t,j in self.L:
            for w,k,v in self.Wtypes[j]:
                C.charge();n+=1;C.charge(0,self.named+n);self.Wocc[w][d,k].append((t,v))
        for z,q in enumerate(self.Q):
            for r,k,v in self.Rtypes[q.pattern]:
                C.charge();n+=1;C.charge(0,self.named+n);self.Rocc[r].append((z,k))
        self.named+=n;self.writes=sum(sum(map(len,E.values()))for E in self.Wocc);self.reads=sum(map(len,self.Rocc))
    def pair_upper(self):
        """Colored causal predecessor join. Only actual positive compatible
        output buckets are visited; all mismatches retained later in union
        replay. Match-only pays an optimistic all-rate row upper, priority
        only after other modules change incumbent."""
        C=self.C;U={};i=j=0;cur=-1;latest={};byval={};emitted=live=0
        # L lines and Q onsets are chronological within each reset doc.
        while i<len(self.L)or j<len(self.Q):
            C.charge()
            write=j==len(self.Q)or i<len(self.L)and self.L[i][:2]<=(self.Q[j].doc,self.Q[j].at)
            if write:d,t,g=self.L[i];i+=1
            else:q=self.Q[j];d=q.doc
            if d!=cur:latest.clear();byval.clear();cur=d;live=0
            if write:
                for w,k,v in self.Wtypes[g]:
                    C.charge();D=latest.setdefault(k,{});B=byval.setdefault(k,defaultdict(set));old=D.get(w)
                    if old is not None:
                        B[old].discard(w)
                        if not B[old]:del B[old]
                    if old is None:live+=1
                    D[w]=v;B[v].add(w);C.charge(0,self.named+len(U)+3*live)
            else:
                for r,k,_ in self.Rtypes[q.pattern]:
                    B=byval.get(k,{})
                    W=(B.get(q.residual,())if q.residual.endswith(b'\n')else tuple(w for v,S in B.items()if v.startswith(q.residual)for w in S))
                    for w in W:
                        C.charge();z=(r,w)
                        if z not in U:C.charge(0,self.named+len(U)+3*live+1);U[z]=[0,0,k,False]
                        v=U[z];v[0]+=q.upper_ticks;v[1]+=1;v[3]|=k!=v[2];emitted+=1
                j+=1
        self.pair_emitted=emitted
        # Reusable pair evidence across >=2 observed distinct keys, not a
        # guaranteed semantic correspondence. Explicit finite proposal menu.
        return {z:(u,n,multi)for z,(u,n,k,multi)in U.items()}
    def effects(self,r,W):
        """Whole source all-use latest writer selected union. Exact tie:
        lexicographically last writer wire wins at same raw completion.
        Adaptive direct lookup vs merged actual occurrence index."""
        C=self.C;W=tuple(sorted(set(W),key=lambda w:self.Wwire[w]));Q=self.Rocc[r];R=[]
        direct=len(W)*len(Q);merge=sum(sum(map(len,self.Wocc[w].values()))for w in W)
        # Sorting cost proxy from actual count, no guessed candidate tariff.
        merged=merge*max(1,merge.bit_length())+len(Q)<direct
        if merged:
            D=defaultdict(list);K={(self.Q[z].doc,k)for z,k in Q}
            for w in W:
                for k,A in self.Wocc[w].items():
                    if k in K:
                        C.charge(len(A));D[k].extend((t,self.Wwire[w],v)for t,v in A)
            C.charge(0,self.named+sum(map(len,D.values())))
            for A in D.values():A.sort()
            for z,k in Q:
                C.charge();q=self.Q[z];A=D.get((q.doc,k),());i=bisect_right(A,q.at,key=lambda z:z[0])-1
                if i>=0:v=A[i][2];R.append((z,match(v,q.residual)))
        else:
            for z,k in Q:
                q=self.Q[z];best=None
                for w in W:
                    C.charge();A=self.Wocc[w].get((q.doc,k),());i=bisect_right(A,q.at,key=lambda z:z[0])-1
                    if i>=0:
                        t,v=A[i];k0=(t,self.Wwire[w],v)
                        if best is None or k0>best:best=k0
                if best is not None:R.append((z,match(best[2],q.residual)))
        return tuple(R)
    def reusable(self,r,A):
        m={z for z,y in A if y};first=None
        for z,k in self.Rocc[r]:
            if z in m:
                if first is None:first=k
                elif k!=first:return True
        return False
    def validate(self,r,W,M):
        # Actual decoded executable type-level all-use incidence, independent
        # of source schema construction. Only shortlisted module.
        D={w.wire():w for w in M.writers};rr=M.reader
        for j,X in enumerate(self.line_types):
            A=[]
            for w in W:
                self.C.charge();z=D[self.Wwire[w]].match(X)
                if z is not None:
                    k,v=z;v=emit(v)
                    if v:A.append((w,k,v))
            B=[z for z in self.Wtypes[j]if z[0]in W]
            if sorted(A)!=sorted(B):raise AssertionError('decoded writer incidence')
        for j,X in enumerate(self.query_types):
            self.C.charge();z=rr.match(X);A=[]if z is None else[(r,z[0],None)];B=[z for z in self.Rtypes[j]if z[0]==r]
            if A!=B:raise AssertionError('decoded reader incidence')
def match(v,residual):
    return v==residual if residual.endswith(b'\n')else v.startswith(residual)

class Fit:
    def __init__(self,S):
        self.S=S;self.M=Model(S.base);self.N=[F(1)]*len(S.Q);self.Z=self.N.copy();self.lo=F(0);self.hi=F(0);self.bits=S.bits;self.accepted=[]
    def module(self,r,W,q):return Module(self.S.R[r],tuple(self.S.W[w]for w in W),q)
    def fee(self,r,W,q):return 8*(len(Model(self.M.base,self.M.modules+(self.module(r,W,q),)).wire())-len(self.M.wire()))
    def offer(self,r,W,A):
        J=[z for z,m in A if m];M=len(A)
        if not J or not M:return None
        B=1<<self.bits;f0=self.fee(r,W,F(1));U=0
        for z in J:
            x=self.S.Q[z].inverse*self.Z[z]/self.N[z]
            if x>1:U+=log_ticks(x,self.bits)[1]
        if F(U,B)<=f0:return None # exact all-rate birth upper against current
        G={}
        for z in J:
            x=self.N[z]/self.S.Q[z].inverse;k,V=geometric_bin(x);n,S=G.get(k,(0,0));q=x/V;G[k]=(n+1,S+ceil(q.numerator*B,q.denominator))
        P=[]
        for k,(n,S)in sorted(G.items()):
            V=F(1<<(k+1))if k+1>=0 else F(1,1<<(-k-1));P.append((n,V*F(S,B*n)))
        E=sum(ceil(B*self.Z[z].denominator,self.Z[z].numerator)for z,m in A);H=Grouped(tuple(P),M,F(M*B,E),self.bits)
        if H.H(F(0))<=0:return None
        C=self.S.C;cap=width_caps()[-1];l=F(0);h=F(1)
        while h<cap and H.H(h)>0:C.charge();l=h;h=min(F(cap),2*h)
        if H.H(h)>=0:l=h
        seen=set();best=None
        for _,d,n in sorted((i+j,d,n)for i,d in enumerate(width_caps())for j,n in enumerate(width_caps())):
            C.charge();fee=f0+8*(len(uv(d))+len(uv(n))-2)
            if H.bound(l,h)<=fee:continue
            while h-l>=F(1,d*d+1):
                C.charge();x=(l+h)/2;s=H.H(x)
                if not s:l=h=x;break
                if s>0:l=x
                else:h=x
            if H.bound(l,h)<=fee:continue
            Q={F(1,d),F(n)}
            for x in(l,h):
                if x>0:Q.update(root_neighbor(x,d,n))
            for q in Q:
                if q in seen or q<=0 or q.denominator>d or q.numerator>n:continue
                seen.add(q);f=self.fee(r,W,q);v=H.lower(q)-f
                if v>0 and(best is None or v>best[0]):best=(v,q,f)
            if best:return best
        return None
    def raw(self,A,q):
        lo=hi=0;B=1<<self.bits
        for z,m in A:
            self.S.C.charge();a,b=log_ticks(1+q/self.Z[z],self.bits);lo-=b;hi-=a
            if m:
                a,b=log_ticks(1+q*self.S.Q[z].inverse/self.N[z],self.bits);lo+=a;hi+=b
        return F(lo,B),F(hi,B)
    def accept(self,r,W,A,P):
        _,q,f=P;lo,hi=self.raw(A,q)
        if lo<=f:return None
        M=Model(self.M.base,self.M.modules+(self.module(r,W,q),));assert 8*(len(M.wire())-len(self.M.wire()))==f
        decoded=Model.read(M.wire());candidate=next(m for m in decoded.modules if m.key()==self.module(r,W,q).key());self.S.validate(r,W,candidate);self.M=decoded;self.lo+=lo;self.hi+=hi
        for z,m in A:
            self.Z[z]+=q
            if m:self.N[z]+=q*self.S.Q[z].inverse
        R=dict(writers=len(W),reader_bytes=len(self.S.R[r].wire()),rate=str(q),fee_delta_bits=f,available=len(A),matches=sum(m for z,m in A),raw_gain_lo=float(lo),raw_gain_hi=float(hi),paid_gain_lo=float(lo-f));self.accepted.append(R);return R

class Online:
    """Exact proper byte law with pending direct arms, public observed
    updates. No observed target length in prediction."""
    def __init__(self,M):
        self.M=M;self.B=ExactFrozen(M.base);self.cache={};self.reset()
    def reset(self):
        self.hist=b'';self.line=b'';self.boundary=F(1);self.pending={};self.LA=[];self.mem=[{}for _ in self.M.modules]
    def arms(self):
        return self.LA
    def row(self):
        D=F(1)+sum((r for w,r in self.LA),F(0));b=self.boundary/D;P=defaultdict(F)
        for w,r in self.pending.items():P[w]+=r
        for w,r in self.LA:P[w]+=self.boundary*r/D
        return b,P
    def prob(self,l,y):
        k=l,y;v=self.cache.get(k)
        if v is None:v=self.B.probability(l,y);self.cache[k]=v
        return v
    def mass(self,y):
        b,P=self.row();return b*self.prob(self.B.leaf(self.hist),y)+sum((r for w,r in P.items()if w[0]==y),F(0))
    def observe(self,y):
        b,P=self.row();g=b*self.prob(self.B.leaf(self.hist),y);N=defaultdict(F)
        for w,r in P.items():
            if w[0]==y:
                if len(w)==1:g+=r
                else:N[w[1:]]+=r
        q=g+sum(N.values(),F(0));self.boundary=g/q;self.pending={w:r/q for w,r in N.items()};self.LA=[]
        self.hist=(self.hist+bytes([y]))[-self.B.D:]if self.B.D else b''
        if y==10:
            X=lex(self.line)
            for m,D in zip(self.M.modules,self.mem):
                for w in m.writers:
                    z=w.match(X)
                    if z is not None:
                        k,v=z;v=emit(v)
                        if v:D[k]=v
            self.line=b''
        elif y==9:
            X=lex(self.line)
            for m,D in zip(self.M.modules,self.mem):
                z=m.reader.match(X)
                if z is not None:
                    k,v=z;w=D.get(k)
                    if w:self.LA.append((w,m.rate))
            self.line+=bytes([y])
        else:self.line+=bytes([y])
        return q
    def greedy(self):
        b,P=self.row();l=self.B.leaf(self.hist);D=defaultdict(F)
        for w,r in P.items():D[w[0]]+=r
        return min(range(256),key=lambda y:(-(b*self.prob(l,y)+D[y]),y))

def load_inverse_ledger(path,sha,base):
    if not path:return None
    D=json.loads(Path(path).read_text())
    if D['source_sha']!=sha or D['base_sha']!=hashlib.sha256(base).hexdigest():raise ValueError('inverse ledger binding')
    def integer(x):
        if isinstance(x,int):return x
        return int(x,16)if x.lower().startswith('0x')else int(x)
    L={}
    for row in D['rows']:
        if isinstance(row,dict):
            i=integer(row['onset']);x=(integer(row['doc']),integer(row['end']),F(integer(row['inverse_num']),integer(row['inverse_den'])))
        else:
            i,h,n,d=map(integer,row);x=(h,F(n,d))
        if i in L:raise ValueError('duplicate ledger onset')
        L[i]=x
    return L

def run(a):
    st=perf_counter();end=st+a.seconds;raw=Path(a.raw).read_bytes();meta=json.loads(Path(a.metadata).read_text());off=meta['offsets'];base=Path(a.base).read_bytes();sha=hashlib.sha256(raw).hexdigest()
    if meta.get('sha',sha)!=sha:raise ValueError('source metadata hash')
    L=load_inverse_ledger(getattr(a,'ledger',None),sha,base)
    Path(a.out+'.bin').write_bytes(base);C=Meter(a.work,a.records,max(0,end-perf_counter()));S=None;F0=None;counts=Counter()
    def save(status):
        z=F0.M.wire()if F0 else base;Path(a.out+'.bin').write_bytes(z);R=dict(status=status,source_bytes=len(raw),source_sha=sha,docs=len(off)-1,base_bytes=len(base),cp_bytes=len(z),cp_sha=hashlib.sha256(z).hexdigest(),counts=dict(counts),named_work=C.work,peak_named=C.peak,seconds=perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='declared raw TAB/LF framing; finite one-key/one-value capture proposals, all-use latest overwrite union and strict whole raw source, no gold/task labels/global optimum')
        if S:R.update(launches=len(S.Q),completed_lines=len(S.L),line_types=len(S.line_types),query_types=len(S.query_types),writer_schemas=len(getattr(S,'W',())),reader_schemas=len(getattr(S,'R',())),write_events=getattr(S,'writes',None),read_events=getattr(S,'reads',None),matching_pair_events=getattr(S,'pair_emitted',None))
        if F0:R.update(accepted=F0.accepted,raw_gain_lo=float(F0.lo),raw_gain_hi=float(F0.hi),paid_gain_lo=float(F0.lo-8*(len(z)-len(base))))
        Path(a.out+'.json').write_text(json.dumps(R,indent=2));return R
    try:
        S=Source(raw,off,base,C,L);print(json.dumps({'prep_s':perf_counter()-st,'queries':len(S.Q),'line_types':len(S.line_types)}),flush=True);S.bank();U=S.pair_upper();F0=Fit(S);counts['compatible_pairs']=len(U);counts['individually_cross_key_pairs']=sum(m for u,n,m in U.values())
        print(json.dumps({'pair_s':perf_counter()-st,'pairs':len(U),'writer_schemas':len(S.W),'reader_schemas':len(S.R)}),flush=True)
        G=defaultdict(list);B=1<<S.bits
        for(r,w),(u,n,multi)in U.items():G[r].append((F(u,B)-8*len(S.Wwire[w]),w,u,multi))
        # Reader groups by optimistic code-paid reusable support; evaluate
        # strongest minimal singleton and joint shared reader union. This is
        # a finite proposal policy, not pruning all other writer subsets.
        R=sorted(G,key=lambda r:(-sum(max(F(0),v)for v,w,u,m in G[r]),S.Rwire[r]))
        save('structural menu prepared')
        for r in R:
            C.charge();A=sorted(G[r],reverse=True);W=tuple(w for v,w,u,m in A if v>0)
            if not W:counts['nonpositive_inline_priority_deferred']+=1;continue
            menu={tuple(sorted(W))};single=next((w for v,w,u,m in A if v>0 and m),None)
            if single is not None:menu.add((single,))
            best=None
            for V in menu:
                counts['module_offers']+=1;E=S.effects(r,V)
                if not S.reusable(r,E):counts['distinct_key_deferred']+=1;continue
                P=F0.offer(r,V,E)
                if P:
                    lo,hi=F0.raw(E,P[1]);value=lo-P[2]
                    if value>0 and(best is None or value>best[0]):best=(value,V,E,P)
            if best:
                _,V,E,P=best;Y=F0.accept(r,V,E,P)
                if Y:save('strict source increment; further modules unresolved');print(json.dumps({'accepted':len(F0.accepted),'paid':float(F0.lo-8*(len(F0.M.wire())-len(base)))}),flush=True)
        return save('finite structural proposal pass exhausted; writer subset combinations unresolved')
    except (Refuse,MemoryError)as ex:return save('resource refusal/partial: '+str(ex))
if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True);q=sub.add_parser('fit')
    for k in ('raw','metadata','base','out'):q.add_argument('--'+k,required=True)
    q.add_argument('--ledger');q.add_argument('--seconds',type=float,required=True);q.add_argument('--records',type=int,required=True);q.add_argument('--work',type=int,required=True)
    q=sub.add_parser('predict');q.add_argument('--cp',required=True);q.add_argument('--raw',required=True);q.add_argument('--metadata',required=True);q.add_argument('--out',required=True);q.add_argument('--cap',type=int,required=True)
    a=p.parse_args()
    if a.cmd=='fit':print(json.dumps(run(a),default=str),flush=True)
    else:
        X=Model.read(Path(a.cp).read_bytes());raw=Path(a.raw).read_bytes();O=json.loads(Path(a.metadata).read_text())['offsets'];R=[];P=Online(X)
        for i,j in zip(O,O[1:]):
            P.reset()
            for y in raw[i:j]:P.observe(y)
            Y=bytearray()
            for _ in range(a.cap):
                y=P.greedy();P.observe(y);Y.append(y)
                if y==10:break
            R.append({'output_hex':Y.hex(),'terminated':bool(Y and Y[-1]==10)})
        Path(a.out).write_text('\n'.join(json.dumps(x)for x in R)+'\n')
