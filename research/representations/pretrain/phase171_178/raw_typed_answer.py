"""Proper raw source/query→answer typed algebra. No task-specific
answer labels or generator structure. Anonymous internal results
learned on actual public computation DAG. Exact full stopped answer
law, actual portable code, source replay and saturated upper.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from fractions import Fraction as F
from functools import reduce
from math import gcd,prod
from causal_native_package import u,blob,Reader as Code,finish,index
from leaf_role_policy import deltas,read_deltas,pack,unpack
from predictive_state_operations import Refused,ticks
from typed_confidence_quotient import Atom,Call,Effect,Trace,Fit
from typed_confidence_bank import LiteralTypes,Bank,Interface,table_wire,table_read,mixed_index,mixed_decode
from raw_typed_grammar import Scheme,Grammar,Template,Tok,GraphCap,VALUE,OP,REL
from raw_typed_core import CoreBank

def raw_base(w):
    if type(w)is not bytes:raise ValueError('actual raw answer string')
    # Stop probability1/2; each byte probability1/512.
    # Sum over all finite strings = (1/2) sum_n(1/2)^n=1.
    return F(1,1<<(9*len(w)+1))

@dataclass(frozen=True)
class AnswerStats:
    counts:tuple # (actual raw answer bytes,count)
    bits:int
    old:tuple=(0,0) # old source NLL tick interval, or zero absolute
    certified_raw_evidence=True
    def __post_init__(self):
        A=tuple(self.counts);z=tuple(self.old)
        if type(self.bits)is not int or self.bits<2 or len(z)!=2 or any(type(x)is not int for x in z)or not 0<=z[0]<=z[1]or any(type(w)is not bytes or type(n)is not int or n<1 for w,n in A)or tuple(sorted(set(A)))!=A or len({w for w,n in A})!=len(A):
            raise ValueError('actual unique raw answer counts/old score')
        object.__setattr__(self,'counts',A);object.__setattr__(self,'old',z)
    @classmethod
    def one(cls,w,bits,old=None):
        if old is None:r=(0,0)
        else:
            a,b=old if isinstance(old,tuple)else(old,old)
            a,b=F(a),F(b)
            if not 0<a<=b<=1:raise ValueError('actual positive incumbent answer mass')
            r=(-ticks(b,bits)[1],-ticks(a,bits)[0])
        return cls(((w,1),),bits,r)
    @property
    def N(self):return sum(n for w,n in self.counts)
    @property
    def scale(self):return 1<<self.bits
    @property
    def records(self):return 4+sum(2+len(w)for w,n in self.counts)
    def __add__(self,b):
        if not isinstance(b,AnswerStats)or b.bits!=self.bits:raise ValueError('actual common answer evidence')
        D=Counter(dict(self.counts));D.update(dict(b.counts))
        return AnswerStats(tuple(sorted(D.items())),self.bits,(self.old[0]+b.old[0],self.old[1]+b.old[1]))
    def upper(self,unused,bits):
        if bits!=self.bits:raise ValueError('actual answer evidence tick grid')
        N=self.N
        if not N:return self.old[1]
        # Any fixed proper complete string distribution in this row
        # cannot outperform empirical categorical MLE on observed
        # support. Reserve mixture is a subset, even if incumbent
        # depends arbitrarily on raw query/history (old NLL constant).
        return self.old[1]+sum(n*ticks(F(n,N),bits)[1]for w,n in self.counts)
    def score(self,row,answers):
        a,b=self.old
        for w,n in self.counts:
            l,h=ticks(row.prob(answers,w),self.bits);a+=n*l;b+=n*h
        return a,b

@dataclass(frozen=True)
class AnswerRow:
    reserve:int # positive raw_base ticket
    extra:tuple # (actual answer literal ID,positive tickets)
    def __post_init__(self):
        A=tuple(sorted(self.extra));r=self.reserve
        if type(r)is not int or r<1 or any(type(i)is not int or i<0 or type(v)is not int or v<1 for i,v in A)or len({i for i,v in A})!=len(A):
            raise ValueError('actual proper stopped answer tickets')
        g=reduce(gcd,(v for i,v in A),r)
        object.__setattr__(self,'reserve',r//g);object.__setattr__(self,'extra',tuple((i,v//g)for i,v in A))
    @property
    def total(self):return self.reserve+sum(v for i,v in self.extra)
    def wire(self):
        return u(self.reserve)+u(len(self.extra))+deltas(tuple(i for i,v in self.extra))+b''.join(u(v)for i,v in self.extra)
    @classmethod
    def read(cls,w):
        R=Code(w);r,n=R.uint(),R.uint();A=read_deltas(R,n);V=tuple(R.uint()for _ in A);X=cls(r,tuple(zip(A,V)));finish(R,X.wire());return X
    @classmethod
    def counts(cls,stats,answers):
        I={w:i for i,w in enumerate(answers)}
        return cls(1,tuple((I[w],n)for w,n in stats.counts))
    @classmethod
    def scaled(cls,stats,answers,s):
        """Actual integer ceil(s empirical p), positive reserve1.
        Loss vs unconstrained MLE ≤N log2(1+#observed/s)."""
        if type(s)is not int or s<1:raise ValueError('actual positive row scale')
        I={w:i for i,w in enumerate(answers)};N=stats.N
        return cls(1,tuple((I[w],-((-s*n)//N))for w,n in stats.counts))if N else cls(1,())
    def prob(self,answers,w):
        from bisect import bisect_left
        j=bisect_left(answers,w);x=0
        if j<len(answers)and answers[j]==w:x=dict(self.extra).get(j,0)
        return (self.reserve*raw_base(w)+x)/self.total
    def prefix_law(self,answers,prefix):
        """Exact next byte or STOP (index256) under entire proper
        answer law, conditional on emitted prefix. No gold length."""
        z=F(self.reserve,1<<(9*len(prefix)));A=[z/512]*256+[z/2]
        for i,v in self.extra:
            w=answers[i]
            if w.startswith(prefix):
                A[256 if len(w)==len(prefix)else w[len(prefix)]]+=v
        q=sum(A)
        return tuple(x/q for x in A)
    def map(self,answers):
        """Exact MAP over ALL finite raw strings. Unseen fallback
        maximized at shortest absent string, lex tie. No gold length."""
        D=defaultdict(list)
        for w in answers:D[len(w)].append(int.from_bytes(w,'big'))
        k=0
        while True:
            z=0
            for v in sorted(D[k]):
                if v==z:z+=1
                elif v>z:break
            if z<(1<<(8*k)):unknown=z.to_bytes(k,'big');break
            k+=1
        # Source dictionary may contain longer strings not in row;
        # all are valid comparison candidates; finite support.
        A=set(answers);A.add(unknown)
        return min(A,key=lambda w:(-self.prob(answers,w),len(w),w))

class Planner:
    """Local actual immutable graph recipe, public inputs before
    answer; effects source order. On structural cap discard ALL
    intermediate plan before deterministic query-only fallback."""
    def __init__(self):
        self.P=[];self.E=[];self.D={};self.sort=[];self.terminal=None;self.fallback=False
    def public(self,s,w):
        k=s,w
        if k not in self.D:
            i=len(self.sort);self.D[k]=i;self.sort.append(s);self.P.append((i,s,w))
        return self.D[k]
    def effect(self,sig,ctx,args,out):
        if any(not 0<=v<len(self.sort)for v in args)or tuple(self.sort[v]for v in args)!=sig[1]:
            raise ValueError('actual typed structural effect input')
        o=self.public(OP,ctx);i=len(self.sort);self.sort.append(out);self.E.append((i,sig,o,tuple(args),out));return i
    @classmethod
    def build(cls,S,source,query,W=None):
        P=cls()
        try:sig,ctx,args=S.graph(source,query,P,W)
        except GraphCap:
            P=cls();P.fallback=True;Q=Scheme(S.G,0,S.max_nodes,S.max_scope,S.value_mode,S.core_map)
            sig,ctx,args=Q.graph(source,query,P,W)
        if tuple(P.sort[i]for i in args)!=sig[1]:raise ValueError('actual terminal argument sorts')
        P.terminal=(sig,P.public(OP,ctx),tuple(args))
        # Pure unused computations/public features need no type code.
        need={P.terminal[1],*P.terminal[2]};E=[]
        for r in reversed(P.E):
            i,s,o,A,out=r
            if i in need:E.append(r);need.update((o,*A))
        P.E=list(reversed(E));P.P=[r for r in P.P if r[0]in need]
        return P

class Builder:
    """Hash-cons exact deterministic *terms* across source frames.
    Term equality is forced by any shared deterministic operation,
    not teacher result labels or cross-frame stored state. Runtime
    recomputes on each actual frame. Anonymous result IDs only search.
    """
    def __init__(self):
        self.atoms=[];self.A={};self.terms={};self.calls=[];self.effects=[];self.events=[];self.fallback=0;self.frames=0;self.nodes=0;self.records=0
    def public(self,s,w):
        k=s,w
        if k not in self.A:
            self.A[k]=len(self.atoms);self.atoms.append(Atom(s,w));self.records+=2+len(w)
        return self.A[k]
    def frame(self,P,stats):
        D={i:self.public(s,w)for i,s,w in P.P};self.fallback+=P.fallback;self.nodes+=len(P.E)
        for i,sig,o,args,out in P.E:
            op=D[o];A=tuple(D[x]for x in args);k=(sig,op,A,out)
            if k not in self.terms:
                v=len(self.atoms);self.terms[k]=v;self.atoms.append(Atom(out,('computed',v),True))
                self.events.append((1,len(self.effects)));self.effects.append(Effect(sig,op,A,(v,)));self.records+=8+len(A)
            D[i]=self.terms[k]
        sig,o,args=P.terminal;self.events.append((0,len(self.calls)));self.calls.append(Call(sig,D[o],tuple(D[i]for i in args),stats));self.frames+=1;self.records+=4+len(args)+stats.records
    def trace(self):return Trace(tuple(self.atoms),tuple(self.calls),tuple(self.effects),tuple(self.events))
    def report(self):return dict(frames=self.frames,actual_effect_invocations=self.nodes,unique_deterministic_terms=len(self.effects),public_atoms=len(self.A),anonymous_atoms=len(self.terms),structural_fallbacks=self.fallback)

def build_trace(frames,scheme,W,bits,records,old_prob=None):
    """Frames=(source raw,query raw,answer raw), structure only first
    two fields. old_prob(a,b,y) optional actual independent incumbent
    target mass. If omitted, absolute source log likelihood."""
    B=Builder();A=set()
    for source,query,answer in frames:
        P=Planner.build(scheme,source,query,W);old=None if old_prob is None else old_prob(source,query,answer)
        B.frame(P,AnswerStats.one(answer,bits,old));A.add(answer)
        r=B.records
        if r>records:raise Refused('actual complete typed raw source trace records')
        W.charge(len(source)+len(query)+len(P.E),r,'actual raw frame term trace')
    return B.trace(),tuple(sorted(A)),B.report()

def sig_wire(s):
    t,A=s;return u(t)+u(len(A))+b''.join(map(u,A))
def sig_read(R):
    t=R.uint();A=tuple(R.uint()for _ in range(R.uint()));return t,A
def table_sig_order(s):return sig_wire(s)


# Contextual portable encoding. Every omitted header/field is fixed
# by the enclosing typed schema, not by the observed training rows.
# Same decoded grammar, unseen fallback and complete answer law.
def shortwire(*A):return min(A,key=lambda x:(len(x),x))

def compact_scheme_wire(S):
    G=S.G;T=G.templates[1:]
    shared=G.source_delims==G.query_delims
    plain=all(v==0 for t in T for v in t.namespaces)
    flags=S.mode|(S.value_mode<<2)|(int(shared)<<3)|(int(plain)<<4)|(int(bool(G.tok.merges))<<5)|(int(bool(S.core_map))<<6)
    w=bytes((flags,))+u(S.max_nodes)+u(S.max_scope)
    if G.tok.merges:w+=u(len(G.tok.merges))+b''.join(u(a)+u(b)for a,b in G.tok.merges)
    w+=u(len(G.source_delims))+deltas(G.source_delims)
    if not shared:w+=u(len(G.query_delims))+deltas(G.query_delims)
    w+=u(len(T))
    for t in T:
        w+=u(len(t.anchors))+b''.join(blob(a)for a in t.anchors)
        if not plain:w+=b''.join(u(0 if x is None else x+1)for x in t.namespaces)
    return w+(S.core_map.wire()if S.core_map else b'')

def compact_scheme_read(R):
    t=R.raw(1)[0]
    if t>>7:raise ValueError('actual contextual grammar flags')
    n,k=R.uint(),R.uint();tok=Tok(tuple((R.uint(),R.uint())for _ in range(R.uint())))if t&32 else Tok()
    A=read_deltas(R,R.uint());B=A if t&8 else read_deltas(R,R.uint());T=[]
    for _ in range(R.uint()):
        Z=tuple(R.blob()for _ in range(R.uint()))
        if not Z:raise ValueError('actual nonempty template anchor list')
        V=(0,)*(len(Z)-1)if t&16 else tuple(x-1 if x else None for x in(R.uint()for _ in range(len(Z)-1)))
        T.append(Template(Z,V))
    C=CoreBank.read(R)if t&64 else None
    return Scheme(Grammar(tok,A,B,T),t&3,n,k,(t>>2)&1,C)

def compact_sig(s):
    t,A=s;k=len(A)
    if t==0 and A==(VALUE,)*k:return u(8*k)
    if t==1 and A==(REL,REL):return u(1)
    if t==2 and A==(REL,VALUE):return u(2)
    if t==3 and not A:return u(3)
    if t==4 and A==(VALUE,)*k:return u(8*k+4)
    if t==4 and k and A==(REL,)+(VALUE,)*(k-1):return u(8*(k-1)+5)
    return u(6)+sig_wire(s)
def compact_sig_read(R):
    k,t=divmod(R.uint(),8)
    if t==0:return 0,(VALUE,)*k
    if t==4:return 4,(VALUE,)*k
    if t==5:return 4,(REL,)+(VALUE,)*k
    if k or t==7:raise ValueError('actual contextual signature')
    if t==1:return 1,(REL,REL)
    if t==2:return 2,(REL,VALUE)
    if t==3:return 3,()
    return sig_read(R)

def _str_keys(A):
    p=b'\0'+b''.join(blob(w)for w in A);q=b'\1';old=b''
    for w in A:
        j=0
        while j<min(len(w),len(old))and w[j]==old[j]:j+=1
        q+=u(j)+blob(w[j:]);old=w
    return shortwire(p,q)
def _str_read(R,n):
    t=R.raw(1)[0]
    if t==0:return tuple(R.blob()for _ in range(n))
    if t!=1:raise ValueError('actual literal key layout')
    A=[];old=b''
    for _ in range(n):
        j=R.uint()
        if j>len(old):raise ValueError('actual literal front code')
        old=old[:j]+R.blob();A.append(old)
    return tuple(A)
def _value_inner(w,mode):
    # Exact schema inverse for the actual Scheme VALUE port only.
    try:
        R=Code(w)
        if R.raw(1)!=bytes((mode,)):return None
        v=R.uint()if mode else R.blob()
        if w!=bytes((mode,))+(u(v)if mode else blob(v)):return None
        return v
    except (ValueError,IndexError):return None
def compact_types_wire(C,mode=None):
    if C.K==1:return b''
    n=len(C.rows);h=u(C.default)+u(n)
    if not n:return h
    A=tuple(w for w,v in C.rows);V=tuple(v for w,v in C.rows);z=pack(V,(C.K-1).bit_length())
    P=[_str_keys(A)+z]
    if mode is not None:
        B=tuple(_value_inner(w,mode)for w in A)
        if all(v is not None for v in B):
            # Retain same row order, arbitrary raw inner bytes.
            P.append(b'\2'+b''.join(u(v)if mode else blob(v)for v in B)+z)
    return h+shortwire(*P)
def compact_types_read(R,K,mode=None):
    if K==1:return LiteralTypes(1,0,())
    d,n=R.uint(),R.uint()
    if not n:return LiteralTypes(K,d,())
    t=R.raw(1)[0];A=[]
    if t==2:
        if mode is None:raise ValueError('actual contextual value port')
        A=[bytes((mode,))+(u(R.uint())if mode else blob(R.blob()))for _ in range(n)]
    elif t==0:A=[R.blob()for _ in range(n)]
    elif t==1:
        old=b''
        for _ in range(n):
            j=R.uint()
            if j>len(old):raise ValueError('actual literal front code')
            old=old[:j]+R.blob();A.append(old)
    else:raise ValueError('actual contextual classifier layout')
    V=unpack(R,n,(K-1).bit_length())
    return LiteralTypes(K,d,zip(A,V))

def compact_table_wire(A,K,k,d):
    # Context fixes single output and default (actual effect class0
    # or shared proper answer row d). Dense alternate materialized
    # only when its exact byte count can match current best.
    A=tuple(A);I=tuple(mixed_index(a,K)for a,v in A);V=tuple(v[0]for a,v in A);w=(k-1).bit_length()
    p=b'\0'+u(len(A))+deltas(I)+pack(V,w)
    q=b'\2'+table_wire(A,K);best=shortwire(p,q)
    N=prod(K)
    if w and 1+(N*w+7)//8<=len(best):
        D=dict(zip(I,V));best=shortwire(best,b'\1'+pack((D.get(i,d)for i in range(N)),w))
    return best
def compact_table_read(R,K,k,d):
    t=R.raw(1)[0];w=(k-1).bit_length()
    if t==0:
        n=R.uint();I=read_deltas(R,n);V=unpack(R,n,w)
        return tuple((mixed_decode(i,K),(v,))for i,v in zip(I,V))
    if t==1:
        if not w:raise ValueError('actual dense single-result table')
        V=unpack(R,prod(K),w)
        return tuple((mixed_decode(i,K),(v,))for i,v in enumerate(V)if v!=d)
    if t==2:return table_read(R,K,1)
    raise ValueError('actual contextual table layout')

def compact_answer_wire(r,n):
    A=r.extra;w=u(2*r.reserve)+u(len(A))+deltas(tuple(i for i,v in A))+b''.join(u(v)for i,v in A)
    D=dict(A);z=u(2*r.reserve+1)+b''.join(u(D.get(i,0))for i in range(n))
    return shortwire(w,z)
def compact_answer_read(R,n):
    r,t=divmod(R.uint(),2)
    if t:
        A=tuple((i,v)for i,v in enumerate(R.uint()for _ in range(n))if v)
    else:
        I=read_deltas(R,R.uint());A=tuple((i,R.uint())for i in I)
    return AnswerRow(r,A)

def compact_bare_wire(A,d):
    return b'RAB2'+u(len(A))+b''.join(blob(w)for w in A)+compact_answer_wire(d,len(A))
def compact_body_wire(M,K,I):
    S=M.scheme;E=M.effects;A=M.answers;d=I[M.default]
    z=b'RTA2'+compact_scheme_wire(S)+b''.join(map(u,E.K))
    z+=compact_types_wire(M.value_types,S.value_mode)+compact_types_wire(M.op_types)
    z+=u(len(M.esigs))
    for s,T,J in zip(M.esigs,E.I,E.rows):
        z+=compact_sig(s)+compact_table_wire(J,tuple(E.K[i]for i in T.inputs),E.K[REL],0)
    z+=u(len(A))+b''.join(blob(w)for w in A)+u(len(K))+b''.join(compact_answer_wire(r,len(A))for r in K)+u(d)+u(len(M.readouts))
    for s,R in M.readouts:
        z+=compact_sig(s)+compact_table_wire(tuple((a,(I[r],))for a,r in R),tuple(E.K[i]for i in (OP,*s[1])),len(K),d)
    return z
def compact_body_read(R,cls):
    S=compact_scheme_read(R);K=tuple(R.uint()for _ in range(3));V=compact_types_read(R,K[VALUE],S.value_mode);O=compact_types_read(R,K[OP]);A=[];T=[];E=[]
    for _ in range(R.uint()):
        s=compact_sig_read(R);j=Interface(1,(OP,*s[1]),(REL,),0,(0,));A.append(s);T.append(j)
        E.append(compact_table_read(R,tuple(K[index(i,3)]for i in j.inputs),K[REL],0))
    B=Bank(K,T,E);A0=tuple(R.blob()for _ in range(R.uint()));L=tuple(compact_answer_read(R,len(A0))for _ in range(R.uint()));d=index(R.uint(),len(L));Q=[]
    for _ in range(R.uint()):
        s=compact_sig_read(R);Z=compact_table_read(R,tuple(K[index(i,3)]for i in (OP,*s[1])),len(L),d)
        Q.append((s,tuple((a,L[index(v[0],len(L))])for a,v in Z)))
    return cls(S,V,O,B,tuple(A),A0,L[d],Q)

class Bare:
    """Exact all-history collapse when no input-conditioned answer row."""
    def __init__(self,answers,default):
        A=tuple(answers)
        if tuple(sorted(set(A)))!=A or any(type(w)is not bytes for w in A)or not isinstance(default,AnswerRow)or any(not 0<=i<len(A)for i,v in default.extra):
            raise ValueError('actual proper bare answer row')
        self.answers=A;self.default=default
    def legacy_wire(self):return b'RAB1'+u(len(self.answers))+b''.join(blob(w)for w in self.answers)+blob(self.default.wire())
    def wire(self):return shortwire(self.legacy_wire(),compact_bare_wire(self.answers,self.default))
    @classmethod
    def read(cls,w):
        R=Code(w);t=R.raw(4)
        if t not in (b'RAB1',b'RAB2'):raise ValueError('actual bare answer CP')
        A=tuple(R.blob()for _ in range(R.uint()));d=AnswerRow.read(R.blob())if t==b'RAB1'else compact_answer_read(R,len(A));X=cls(A,d)
        finish(R,X.legacy_wire()if t==b'RAB1'else compact_bare_wire(A,d));return X
    def row(self,source,query,W=None):return self.default
    def probability(self,source,query,answer,W=None):return self.default.prob(self.answers,answer)
    def map(self,source,query,W=None):return self.default.map(self.answers)
    def prefix_law(self,source,query,prefix,W=None):return self.default.prefix_law(self.answers,prefix)

class Model:
    """Actual portable raw conditional answer model. Grammar/scheme,
    public classifiers, typed deterministic effects, shared normalized
    answer rows, and explicit global fallback. Whole raw input is
    source/query conditioning only. Proper all finite answer strings."""
    def __init__(self,scheme,value_types,op_types,effects,esigs,answers,default,readouts):
        if not isinstance(scheme,Scheme)or not isinstance(value_types,LiteralTypes)or not isinstance(op_types,LiteralTypes)or not isinstance(effects,Bank)or len(effects.K)!=3 or effects.K[:2]!=(value_types.K,op_types.K):
            raise ValueError('actual typed raw model ABI')
        E=tuple(esigs);A=tuple(answers)
        if tuple(sorted(set(E),key=sig_wire))!=E or len(E)!=len(effects.I)or tuple(sorted(set(A)))!=A or any(type(w)is not bytes for w in A)or not isinstance(default,AnswerRow):
            raise ValueError('actual canonical raw answer dictionary/interfaces')
        for s,i in zip(E,effects.I):
            if i.kind!=1 or i.inputs!=(OP,*s[1])or i.outputs!=(REL,)or i.fallback!=(0,):raise ValueError('actual typed structural effect table')
        def row(r):
            if not isinstance(r,AnswerRow)or any(not 0<=i<len(A)for i,v in r.extra):raise ValueError('actual answer dictionary references')
            return r
        row(default);D={};K=effects.K
        for sig,R in readouts:
            if sig in D:raise ValueError('actual unique terminal signature')
            F0={};dims=tuple(K[index(s,3)]for s in (OP,*sig[1]))
            for a,r in R:
                a=tuple(a);row(r)
                if len(a)!=len(dims)or any(type(i)is not int or not 0<=i<k for i,k in zip(a,dims))or a in F0:raise ValueError('actual typed terminal argument tuple')
                F0[a]=r
            F0={a:r for a,r in F0.items()if r!=default}
            if F0:D[sig]=F0
        self.scheme=scheme;self.value_types=value_types;self.op_types=op_types;self.effects=effects;self.esigs=E;self.eids={s:i for i,s in enumerate(E)}
        self.answers=A;self.default=default;self.readouts=tuple((s,tuple(sorted(D[s].items())))for s in sorted(D,key=sig_wire));self.R=D
    def _rows(self):return tuple(sorted({self.default,*[r for s,A in self.readouts for a,r in A]},key=AnswerRow.wire))
    def legacy_wire(self):
        if not self.readouts:return Bare(self.answers,self.default).legacy_wire()
        K=self._rows();I={r:i for i,r in enumerate(K)}
        z=b'RTA1'+blob(self.scheme.wire())+blob(self.value_types.wire())+blob(self.op_types.wire())+blob(self.effects.wire())+u(len(self.esigs))+b''.join(sig_wire(s)for s in self.esigs)
        z+=u(len(self.answers))+b''.join(blob(w)for w in self.answers)+u(len(K))+b''.join(blob(r.wire())for r in K)+u(I[self.default])+u(len(self.readouts))
        for s,A in self.readouts:
            dims=tuple(self.effects.K[i]for i in (OP,*s[1]))
            z+=sig_wire(s)+blob(table_wire(tuple((a,(I[r],))for a,r in A),dims))
        return z
    def wire(self):
        if not self.readouts:return Bare(self.answers,self.default).wire()
        K=self._rows();I={r:i for i,r in enumerate(K)}
        return shortwire(self.legacy_wire(),compact_body_wire(self,K,I))
    @classmethod
    def read(cls,w):
        if w.startswith((b'RAB1',b'RAB2')):return Bare.read(w)
        R=Code(w);t=R.raw(4)
        if t==b'RTA2':
            X=compact_body_read(R,cls);K=X._rows();I={r:i for i,r in enumerate(K)}
            if not X.readouts:raise ValueError('actual active raw conditional CP')
            finish(R,compact_body_wire(X,K,I));return X
        if t!=b'RTA1':raise ValueError('actual raw conditional CP')
        S=Scheme.read(R.blob());V=LiteralTypes.read(R.blob());O=LiteralTypes.read(R.blob());E=Bank.read(R.blob());T=tuple(sig_read(R)for _ in range(R.uint()));A=tuple(R.blob()for _ in range(R.uint()));K=tuple(AnswerRow.read(R.blob())for _ in range(R.uint()));d=K[index(R.uint(),len(K))];B=[]
        for _ in range(R.uint()):
            s=sig_read(R);dims=tuple(E.K[index(i,3)]for i in (OP,*s[1]));Q=Code(R.blob());Z=table_read(Q,dims,1)
            B.append((s,tuple((a,K[index(r[0],len(K))])for a,r in Z)))
        X=cls(S,V,O,E,T,A,d,B);finish(R,X.legacy_wire());return X
    def readout(self,s,args):return self.R.get(s,{}).get(tuple(args),self.default)
    def row(self,source,query,W=None):
        P=Planner.build(self.scheme,source,query,W);D={}
        for i,s,w in P.P:
            D[i]=(self.value_types if s==VALUE else self.op_types).type(w)
        for i,s,o,A,out in P.E:
            a=(D[o],*tuple(D[v]for v in A));j=self.eids.get(s)
            D[i]=0 if j is None else self.effects.effect(j,a)[0]
        s,o,A=P.terminal;return self.readout(s,(D[o],*tuple(D[v]for v in A)))
    def probability(self,source,query,answer,W=None):return self.row(source,query,W).prob(self.answers,answer)
    def map(self,source,query,W=None):return self.row(source,query,W).map(self.answers)
    def prefix_law(self,source,query,prefix,W=None):return self.row(source,query,W).prefix_law(self.answers,prefix)

def literal_default_menu(K,rows,mode=None):
    """Same actual source type assignment for every offered fallback;
    unseen input type is an explicit different candidate, not a
    semantic equivalence. For each codec, independent type-classifier
    fields have exact minimum byte length over ALL actual observed
    default classes plus zero. Fixed class IDs, no gauge optimum."""
    A=tuple(rows);D=tuple(sorted({0,*[v for w,v in A]}))
    L=C=None
    for d in D:
        x=LiteralTypes(K,d,A);a=x.wire();b=compact_types_wire(x,mode);l=(len(a),a,x);c=(len(b),b,x)
        if L is None or l[:2]<L[:2]:L=l
        if C is None or c[:2]<C[:2]:C=c
    return L[2],C[2]

def choose_source_model(scheme,K,public,effects,esigs,answers,global_default,readouts,W=None):
    """Actual source-equivalent observed row assignments, explicit
    proper unseen fallback selection. Every distinct observed answer
    row may be the shared global default, removing redundant rows
    and any unused separate global count row. Legacy/compact type
    fallback minima separate exactly. Actual complete physical wire
    priced, no additive approximation. Does NOT optimize over other
    numerical odds, classifiers, type gauges or unobserved outputs.
    W can defer optional fallback choices; keep best actual wire.
    """
    P=tuple(public[VALUE]);O=tuple(public[OP]);R=tuple((s,tuple(A))for s,A in readouts)
    D=Counter(r for s,A in R for a,r in A);order=(global_default,*sorted((r for r in D if r!=global_default),key=lambda r:(-D[r],AnswerRow.wire(r))))
    # The original legacy-optimal source classifiers are always a
    # valid general fallback. Each compact-field choice independent
    # of the shared answer bank under fixed type IDs.
    V=LiteralTypes.from_source(K[VALUE],P);U=LiteralTypes.from_source(K[OP],O)
    M=Model(scheme,V,U,effects,esigs,answers,global_default,R);best=M.wire();winner=M;visited=1;complete=True
    # Named logical constructor scan proxy, not a wall/RSS proof.
    forecast=len(P)*len({0,*[v for w,v in P]})+len(O)*len({0,*[v for w,v in O]})
    if W is None or forecast<=max(0,W.cap-W.n):
        if W is not None:W.charge(forecast,kind='actual source classifier fallback offers')
        VL,VC=literal_default_menu(K[VALUE],P,scheme.value_mode);UL,UC=literal_default_menu(K[OP],O)
    else:
        VL=VC=V;UL=UC=U;complete=False
    # Fixed physical codec minima over independent classifier fields
    # and shared default law. No need cross-product of classifier
    # alternatives: min over codecs commutes with min over choices.
    local=1+sum(len(A)for s,A in R)+len(P)+len(O)+sum(len(A)for A in effects.rows)
    for d in order:
        if W is not None:
            if 2*local>max(0,W.cap-W.n):complete=False;break
            W.charge(2*local,kind='actual observed answer fallback physical offers')
        for X,Y,tag in ((VL,UL,0),(VC,UC,1)):
            A=Model(scheme,X,Y,effects,esigs,answers,d,R)
            if not A.readouts:z=Bare(answers,d).wire()
            elif not tag:z=A.legacy_wire()
            else:
                B=A._rows();I={r:i for i,r in enumerate(B)};z=compact_body_wire(A,B,I)
            if (len(z),z)<(len(best),best):best=z;winner=A
            visited+=1
    cp=winner.wire()
    # The chosen model selects its own actual shortest portable
    # codec; can only improve the selected forced-code bytes.
    if len(cp)>len(best):raise ArithmeticError('actual physical source fallback pricing')
    return Model.read(cp),dict(visited=visited,complete=complete,bytes=len(cp),default_rows=len(order),scope='same source row laws, actual finite literal/default menu; unseen explicit')

def compile_model(T,V,scheme,answers,row_factory=None,W=None):
    """Actual type quotient -> portable raw answer CP. Only public
    observable atom bytes enter type maps; anonymous output results
    realized by shared deterministic effect rows. Default count
    source row reserve1 within <1.443 bits of each row MLE;
    caller can supply full code-aware fitted row proposals."""
    K=[];D={};P={}
    for s in (VALUE,OP,REL):
        R=sorted({V.partition[i]for i,a in enumerate(T.atoms)if a.sort==s})
        K.append(max(1,len(R)));D.update((v,j)for j,v in enumerate(R))
        P[s]=tuple((a.observable,D[V.partition[i]])for i,a in enumerate(T.atoms)if a.sort==s and not a.anonymous)
    E=defaultdict(list)
    for (sig,a),v in V.effects:
        z=tuple(D[i]for i in v)
        if z!=(0,):E[sig].append((tuple(D[i]for i in a),z))
    S=tuple(sorted(E,key=sig_wire));I=tuple(Interface(1,(OP,*s[1]),(REL,),0,(0,))for s in S);B=Bank(K,I,tuple(E[s]for s in S))
    Z=None
    for k,x in V.readouts:Z=x if Z is None else Z+x
    if Z is None:raise ValueError('actual nonempty raw answer source')
    d=AnswerRow.counts(Z,answers)
    if row_factory is None:row_factory=lambda e,default:AnswerRow.counts(e,answers)
    R=defaultdict(list);raw=[0,0]
    for (s,a),e in V.readouts:
        q=row_factory(e,d);R[s].append((tuple(D[i]for i in a),q))
        l,h=e.score(q,answers);raw[0]+=l;raw[1]+=h
    M,pricing=choose_source_model(scheme,K,P,B,S,answers,d,tuple(R.items()),W)
    if isinstance(M,Model):
        for (s,a),v in V.effects:
            expected=tuple(D[i]for i in v)
            actual=(0,)if s not in M.eids else M.effects.effect(M.eids[s],tuple(D[i]for i in a))
            if actual!=expected:raise ArithmeticError('actual decoded deterministic source quotient')
    return M,tuple(raw)

def verify(M,frames,bits,W,old_prob=None):
    """Independent decoded full actual raw source replay; no teacher
    internal result or answer length passed to predictor."""
    M=Model.read(M.wire());l=h=hit=n=0
    for s,q,y in frames:
        r=M.row(s,q,W);p=r.prob(M.answers,y);a,b=ticks(p,bits)
        if old_prob is not None:
            z=old_prob(s,q,y);u,v=z if isinstance(z,tuple)else(z,z)
            a-=ticks(F(v),bits)[1];b-=ticks(F(u),bits)[0]
        l+=a;h+=b;hit+=r.map(M.answers)==y;n+=1;W.charge(1,kind='actual verified raw answer law')
    return dict(raw=(l,h),hits=hit,N=n,bytes=len(M.wire()))

def materializer(T,scheme,answers,frames,bits,W,old_prob=None,row_factory=None):
    """Actual source-aware quotient callback, complete verified
    candidate CP/score per admitted partition. No declaration of
    global row/codec optimum by count witness alone."""
    frames=tuple(frames)
    def fit(V):
        M,z=compile_model(T,V,scheme,answers,row_factory,W);R=verify(M,frames,bits,W,old_prob)
        a,b=R['raw']
        if max(a,z[0])>min(b,z[1]):raise ArithmeticError('actual aggregate vs independent replay disagree')
        return Fit(M.wire(),(max(a,z[0]),min(b,z[1])))
    return fit

def code_floor(scheme,answers,active=False):
    """Rigorous whole CP lower for declared answer dictionary/model
    family. Active typed CP minimum header+literal classifier slots+
    empty effect bank+one answer row; no assumption all descendants
    active (constant all-history collapse cheaper)."""
    q=AnswerRow(1,());A=tuple(answers)
    z=len(Bare(A,q).wire())
    if not active:return z
    C=LiteralTypes(1,0,()).wire();B=Bank((1,1,1),(),()).wire()
    b=4+len(blob(scheme.wire()))+2*len(blob(C))+len(blob(B))+len(u(0))
    b+=len(u(len(A)))+sum(len(blob(w))for w in A)+len(u(1))+len(blob(q.wire()))+len(u(0))+len(u(0))
    # Compact contextual active floor: three positive cardinalities,
    # effect count (zero permitted), complete actual answer dictionary,
    # at least one proper row, default reference, readout count. Table
    # and nonconstant classifiers omitted only from this optimistic fee.
    c=4+len(compact_scheme_wire(scheme))+3+1+len(u(len(A)))+sum(len(blob(w))for w in A)+1+len(compact_answer_wire(q,len(A)))+1+1
    if A:
        # Active readout requires at least two distinct answer rows,
        # hence at least one nonempty ticket row, and a nonempty table.
        r=AnswerRow(1,((0,1),))
        b+=len(blob(r.wire()))+8 # signature>=2 + table>=5 + blob>=1
        c+=len(compact_answer_wire(r,len(A)))+3 # signature>=1 + dense/table>=2
    return min(b,c)

def fit_scheme(frames,scheme,W,bits,records,max_classes,incumbent,*,old_bytes=0,old_prob=None,required_pairs=(),greedy=True,exact_search=False,row_factory=None):
    """Root-runnable actual source scheme selector. incumbent is
    paid LOWER in same absolute/relative tick convention as evidence.
    Type caps from actual storage/CP contract; no magic cardinality.
    All complete candidates decoded/replayed. Proper bare control
    first; active code floor only after globally ruling out bare
    under this exact dictionary family. No raw data in source."""
    from typed_confidence_quotient import Search
    X=tuple(frames);counts=Counter();L=H=0;A=tuple(sorted(set(y for s,q,y in X)));cache={}
    if not X:raise ValueError('actual nonempty raw source')
    # Same immutable incumbent target masses reusable across every
    # candidate; absolute source convention needs no extra query.
    def old(s,q,y):
        k=s,q,y
        if k not in cache:cache[k]=old_prob(s,q,y)
        return cache[k]
    P=None if old_prob is None else old
    count_records=4+sum(2+len(w)for w in A)
    for s,q,y in X:
        e=AnswerStats.one(y,bits,None if P is None else P(s,q,y));counts[y]+=1;L+=e.old[0];H+=e.old[1]
        W.charge(1,count_records+len(cache),'actual shared bare answer counts')
    allstats=AnswerStats(tuple(sorted(counts.items())),bits,(L,H))
    bare=Bare(A,AnswerRow.counts(allstats,A));z=verify(bare,X,bits,W,P);fee=8*(len(bare.wire())-old_bytes)*(1<<bits);best=incumbent;winner=None
    y=z['raw'][0]-fee
    if y>best:best=y;winner=bare.wire()
    U=allstats.upper(1,bits)-8*(code_floor(scheme,A)-old_bytes)*(1<<bits)
    active=U<=best;floor_ticks=8*(code_floor(scheme,A,active)-old_bytes)*(1<<bits)
    def floor(V):return floor_ticks
    # Complete raw probability <=1; active minimal physical framing
    # can exclude the expensive graph BEFORE all source construction.
    Ua=allstats.old[1]-8*(code_floor(scheme,A,True)-old_bytes)*(1<<bits)
    if Ua<=best:
        return dict(best=best,winner=winner,trace=None,bare=z,bare_upper=U,active_upper=Ua,greedy=None,search=None,
                    scope='active typed scheme excluded by mandatory whole CP; bare alternatives only as upper')
    G=None;R=None
    try:
        T,A2,report=build_trace(X,scheme,W,bits,records,P)
        if A2!=A:raise ArithmeticError('actual complete frame answer dictionary')
        solver=Search(T,W,bits,1,records,old_bytes,retained_old=False,mandatory_pairs=required_pairs)
    except (Refused,MemoryError,RecursionError)as e:
        return dict(best=best,winner=winner,trace=None,bare=z,bare_upper=U,active_upper=Ua,greedy=None,search=None,
                    reason=type(e).__name__+': '+str(e),scope='actual source structural preparation refused; bare witness retained')
    fit=materializer(T,scheme,A,X,bits,W,P,row_factory)
    if greedy:
        G=solver.greedy(max_classes,fit,best)
        if G['winner'] is not None and G['best']>best:best=G['best'];winner=G['winner'][0]
    if exact_search:
        def active_fit(V):
            x=fit(V)
            if active and x.wire is not None and x.wire.startswith((b'RAB1',b'RAB2')):return Fit() # other active rows unresolved
            return x
        R=solver.solve(max_classes,active_fit,incumbent=best,fee_floor=floor)
        if R['winner'] is not None and R['best']>best:best=R['best'];winner=R['winner'][0]
    return dict(best=best,winner=winner,trace=report,bare=z,bare_upper=U,greedy=G,search=R,
                scope='fixed actual raw scheme, complete source conditional terminated answer score')

