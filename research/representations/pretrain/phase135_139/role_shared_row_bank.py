"""Shared conditional scalar rows across actual causal context programs.

Physical RLL FunctionBank already has reduced numeric ADD leaves: use
them as a common rational row-value dictionary, without duplicating
common-denominator Op.table parameters. Any sparse finite actual row
table has an exact ADD with fair default on unlisted rows. Scalar
row-rate proposals from weighted adjacent Bregman merges of actual
posterior row counts; source expected-log surrogate ONLY.

A general max-closure layout compiler chooses direct bank definitions
or their exact ADD roots without enumerating 2^F representation choices.
Pointer-width one-byte regime exact; otherwise safe physical lower
and actual priced witness. No source/corpus execution.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from functools import lru_cache
from heapq import heappush,heappop
from math import lcm
from causal_native_package import u,blob
from latent_role_program import Op,signed
from role_operator_library import Function,FunctionBank,compact_bank
from conditional_affine_support import from_op
from role_table_fit import optimum,row_value,coeffs,field_ok
from role_library_fit import denominator_menu
from joint_program_library import maxclosure
from predictive_state_operations import Refused
from reward_transducer_search import Refuse

def plus(A,B):return tuple(tuple(x+y for x,y in zip(a,b))for a,b in zip(A,B))
def leaf_bytes(q):return 1+len(signed(q.numerator))+len(u(q.denominator))

def scalar_menu(C,field_bits,bits,W):
    """Actual strict rational coefficient proposals across physical
    leaf widths; optimal robust continuous row sign from counts."""
    t,N=optimum(C)
    V={F(0)}
    if t:
        for d in denominator_menu((t,),(N,),field_bits):
            for a in coeffs(t,d,field_bits):
                if abs(a)<d:V.add(F(a,d))
    best={}
    for v in V:
        z=leaf_bytes(v);s=row_value(C,v,bits)
        key=(z, -1 if v<0 else int(v>0))
        if key not in best or(s[0],-abs(v),v)>(best[key][0],-abs(best[key][1]),best[key][1]):best[key]=s[0],v
        W.charge(1,len(V),'actual scalar conditional leaf proposals')
    return tuple(sorted({q for x,q in best.values()}|{F(0)}))

def row_codebook(Fams,field_bits,bits,W):
    """Shared scalar codeword proposal hierarchy from actual row
    occupancies. Sort robust conditional mean t; for each sign,
    adjacent pooling is weighted Bernoulli Bregman geometry. Greedy
    merge loss ranks possible reusable codewords, not exclusion.
    Pooled families must not be presented as simultaneous evidence
    when contexts overlap; caller uses actual disjoint selected
    assignments for final all-use score.
    """
    R=[];seen=set();E={F(0)};reason=None
    for f in Fams:
        for j,C in f.fractions().items():
            key=f.context,f.interface,f.provider,j
            if key in seen:raise ValueError('unique actual source row identity')
            seen.add(key);t,n=optimum(C)
            if t:R.append((t,key,C))
            W.charge(1,len(R)+len(seen),'actual shared row source evidence')
    def offer(C):
        for q in scalar_menu(C,field_bits,bits,W):
            if q not in E:E.add(q);W.charge(1,len(E),'actual shared rational row codeword')
    try:
        for sign in(1,-1):
            A=sorted((x for x in R if x[0]*sign>0),key=lambda z:z[0]);n=len(A)
            if not n:continue
            B={i:(x[2],i,i+1)for i,x in enumerate(A)};L={i:i-1 for i in B};N={i:i+1 for i in B};N[n-1]=-1;H=[]
            def peak(C):
                t,_=optimum(C)
                if abs(t)==1:
                    # supremum: one cell zero robust negative weight;
                    # choose exact endpoint count, avoid log(0).
                    return (C[0][0]if t>0 else C[1][0])*(1<<bits)
                return row_value(C,t,bits)[0]
            def edge(i):
                j=N.get(i,-1)
                if i not in B or j not in B:return
                a,l,r=B[i];b,s,t=B[j];v=peak(a)+peak(b)-peak(plus(a,b))
                heappush(H,(v,i,j,l,r,s,t))
            for i in B:offer(B[i][0]);edge(i)
            while H:
                _,i,j,l,r,s,t=heappop(H)
                if i not in B or j not in B or N[i]!=j or B[i][1:]!=(l,r)or B[j][1:]!=(s,t):continue
                C=plus(B[i][0],B[j][0]);B[i]=(C,l,t);del B[j]
                k=N[j];N[i]=k
                if k>=0:L[k]=i
                offer(C);edge(L[i]);edge(i)
                W.charge(1,len(B)+len(H)+len(E),'actual shared row adjacent pooling')
    except (Refused,Refuse,MemoryError)as e:reason=type(e).__name__+': '+str(e)
    return tuple(sorted(E)),dict(rows=len(R),rates=len(E),reason=reason,scope='pooled scalar source surrogate proposal menu, not global latent likelihood optimum')

@dataclass(frozen=True)
class Table:
    n:int
    rows:tuple
    def __post_init__(self):
        A=tuple(sorted((i,F(v))for i,v in self.rows if v))
        if type(self.n)is not int or self.n<0 or len({i for i,v in A})!=len(A)or any(type(i)is not int or i<0 or i.bit_length()>self.n or abs(v)>=1 for i,v in A):raise ValueError('actual strict sparse conditional table')
        object.__setattr__(self,'rows',A)
    def root(self,A):
        # Sparse observed row trie, unknown rows fair. No 2**n scan.
        def go(j,L):
            if not L:return A.zero
            if j==self.n:
                if len(L)!=1:raise ArithmeticError('actual table input alias')
                return A.leaf(L[0][1])
            R=[];S=[]
            for i,v in L:(S if i>>j&1 else R).append((i,v))
            A.work(len(L),len(L),'actual sparse row codebook ADD')
            return A.node(j,go(j+1,R),go(j+1,S))
        return go(0,self.rows)
    def direct(self,field_bits,records):
        # Optional actual direct Op.table fallback; ADD avoids common
        # denominator and unobserved row expansion.
        if self.n>=records.bit_length()or 1<<self.n>records:return None
        d=1
        for i,v in self.rows:
            d=lcm(d,v.denominator)
            if d.bit_length()>field_bits:return None
        R=dict(self.rows);O=Op.table(self.n,tuple(R.get(i,F(0))for i in range(1<<self.n)))
        return O if field_ok(O,field_bits)else None

def table_for_family(f,rates,bits,W):
    """Row-wise best actual shared coefficient. Other codebook
    combinations remain available to the caller's tree/library solver."""
    V=tuple(map(F,rates));A=[];l=h=0
    if not V or any(abs(x)>=1 for x in V):raise ValueError('actual strict row codebook')
    for j,C in f.fractions().items():
        W.charge(len(V),len(A)+1,'actual row codebook full conditional assignment')
        q,z=max(((q,row_value(C,q,bits))for q in V),key=lambda x:(x[1][0],-leaf_bytes(x[0]),-abs(x[0]),x[0]))
        l+=z[0];h+=z[1];A.append((j,q))
    return Table(f.n,tuple(A)),(l,h)

def bank_for_tables(T,A,W=None):
    """Actual common reduced ADD bank across arbitrary sparse finite
    conditional tables, no common denominator and no new format."""
    T=tuple(T);F0=tuple(Function(t.n,1,t.root(A))for t in T)
    if W is not None:W.charge(len(T),len(A.N),'actual shared conditional bank')
    return compact_bank(A,F0)

def closure_layout(functions,roots,A,W):
    """Choose per function direct or one exact ADD root with shared
    mandatory dependencies. functions: direct Function or None
    (must use ADD); roots: actual (arity, rootID) or None.

    Root choice law equivalence is caller's trusted exact construction
    (from_op or sparse Table.root). All live nodes preserved.
    Max closure with optimistic 1-byte pointers supplies rigorous
    PHYSICAL byte lower; every actual canonical candidate priced.
    If all possible indices/count fit one ULEB byte, exact optimum.
    No 2^F representation enumeration.
    """
    D=tuple(functions);R=tuple(roots)
    if not D or len(D)!=len(R)or any(d is None and r is None for d,r in zip(D,R))or any(d is not None and (not isinstance(d,Function)or d.tag!=0)for d in D):raise ValueError('actual direct/ADD representation menu')
    live=set()
    for r in R:
        if r is not None:live.update(A.validate_scope(r[1],r[0]))
    J=tuple(sorted(live));I={j:i for i,j in enumerate(J)}
    m=len(D);n=len(J)
    # Direct baseline price per function. Forced ADD entries have
    # zero direct placeholder, so their weight is negative ADD fee.
    base=1+len(u(m))+sum(len(blob(d.wire()))for d in D if d is not None)
    if all(d is not None for d in D):best=FunctionBank((),D)
    else:best=compact_bank(A,tuple(Function(r[0],1,r[1])if d is None else d for d,r in zip(D,R)))
    lower=0;details=[];reason=None;on=tuple(i for i,d in enumerate(D)if d is None);off=tuple(i for i,r in enumerate(R)if r is None)
    try:
        for w in range(1,len(u(max(0,n-1)))+1):
            weights=[];deps=[]
            for i,(d,r)in enumerate(zip(D,R)):
                old=0 if d is None else len(blob(d.wire()))
                k=1+len(u(r[0]))+w if r is not None else 0
                weights.append(old-(len(u(k))+k)if r is not None else 0)
                if r is not None:deps.append((i,m+I[r[1]]))
            for j in J:
                X=A.N[j]
                if not X[0]:
                    if any(i!=0 for i,v in X[1]):raise ValueError('actual numeric leaf')
                    q=F(0)if not X[1]else F(X[1][0][1]);weights.append(-leaf_bytes(q))
                else:
                    weights.append(-(1+len(u(X[1]))+2*w))
                    deps.extend((m+I[j],m+I[k])for k in X[2:])
            X,v=maxclosure(weights,deps,W,on=on,off=off)
            if v.denominator!=1:raise ArithmeticError('integer physical bank tariff')
            if w==1:lower=base-int(v)
            B=compact_bank(A,tuple(Function(r[0],1,r[1])if i in X else d for i,(d,r)in enumerate(zip(D,R))))
            a=len(B.wire());details.append((w,a,len(B.nodes)))
            if (a,B.wire())<(len(best.wire()),best.wire()):best=B
    except (Refused,Refuse,MemoryError)as e:reason=type(e).__name__+': '+str(e)
    z=len(best.wire())
    if lower and z<lower:raise ArithmeticError('actual physical bank price lower violated')
    return best,dict(physical_bytes=z,lower_bytes=lower,complete=lower==z,layouts=tuple(details),reason=reason,scope='direct vs one supplied exact ADD root per function; variable pointer order relaxed by actual min width')

def compact_ops(ops,A,W):
    """Actual law-preserving scalable alternative to exhaustive
    role_operator_library.select_bank. Direct fallback retained."""
    O=tuple(ops);D=tuple(Function(q.n,0,q)for q in O);R=[];deferred=0
    for q in O:
        try:R.append((q.n,from_op(A,q)))
        except (Refused,Refuse,MemoryError,RecursionError):R.append(None);deferred+=1
    B,z=closure_layout(D,R,A,W);z['root_compile_deferred']=deferred
    if deferred:z['complete']=False;z['lower_bytes']=None
    return B,z
