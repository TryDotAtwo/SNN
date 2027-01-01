"""Physical RTA1/RTA2 partial assignment and proper row-cardinality bounds.

No source data. Actual codec lower derived by deletion monotonicity of
literal key/direct/front/contextual layouts and typed table sparse/dense/
legacy layouts. Shared readout bank paid once; unknown code cannot be
excluded. All-history RAB1/RAB2 collapse separated from active typed law.
Finite source-specific grammar/carrier, no broad model-class exclusion.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from math import prod
from fractions import Fraction as F
from predictive_state_operations import Refused,ticks
from causal_native_package import u,blob
from typed_confidence_bank import LiteralTypes,Bank,Interface
from raw_typed_grammar import VALUE,OP,REL
from raw_typed_answer import (AnswerRow,AnswerStats,Model,code_floor,sig_wire,
    compact_scheme_wire,compact_types_wire,compact_sig,compact_table_wire,
    compact_answer_wire)
from weak_answer_witness import DiagramLimit
from answer_cardinality_bound import categorical,full_mle


def blen(n):return n+len(u(n))
def ceildiv(n,d):return -(-n//d)

def defaults(rows,K):
    """All forced used labels, plus the cheapest not-forced default.
    Other unseen defaults have identical forced override set and no
    smaller ULEB width. K=1 implicit compact map."""
    A=set(v for w,v in rows);B=set(A);i=0
    while i in A:i+=1
    if i<K:B.add(i)
    return tuple(sorted(B))

class PriceLower:
    """Actual fixed Scheme, type cardinalities, answer dictionary and
    deterministic physical effect row carrier from RTA materializer.
    Active typed CP includes any forced nondefault row, except empty
    effect signatures (all fallback0). A codec that omits arbitrary
    unreachable nonzero rows must not reuse their prices. Default
    classifier chosen freely (can differ across completions).
    """
    def __init__(self,T,K,scheme,answers,W,bits,old_bytes=0,cp_cap=None):
        self.T=T;self.K=tuple(K);self.scheme=scheme;self.answers=tuple(answers);self.W=W;self.bits=bits;self.old_bytes=old_bytes;self.cap=cp_cap
        if len(K)!=3 or min(K)<1 or not self.answers or type(bits)is not int or bits<2:raise ValueError('actual fixed RTA price family')
        self.ansbytes=len(u(len(self.answers)))+sum(len(blob(w))for w in self.answers)
        self.legacy_s=4+len(blob(scheme.wire()));self.compact_s=4+len(compact_scheme_wire(scheme))+sum(len(u(k))for k in K)
        self.bare=code_floor(scheme,answers,False)
        self.n=self.total_rows=len(T.calls)
    def classifier(self,rows,sort):
        r=tuple(rows);k=self.K[sort];A=[];B=[]
        for d in defaults(r,k):
            C=LiteralTypes(k,d,r);A.append(len(C.wire()));B.append(len(compact_types_wire(C,self.scheme.value_mode if sort==VALUE else None)))
            self.W.charge(len(r)+1,kind='actual forced classifier lower')
        return min(A),min(B)
    def fields(self,assignment):
        P=defaultdict(list);R=defaultdict(list)
        for (kind,key),v in assignment.items():
            if kind=='public':
                a=self.T.atoms[key];s=a.sort
                if a.anonymous or s not in(VALUE,OP)or type(v)is not int or not 0<=v<self.K[s]:raise ValueError('actual forced public label')
                P[s].append((a.observable,v))
            elif kind=='effect':
                s,a=key;dims=tuple(self.K[t]for t in(OP,*s[1]))
                if type(v)is not int or not 0<=v<self.K[REL]or len(a)!=len(dims)or any(type(z)is not int or not 0<=z<d for z,d in zip(a,dims)):raise ValueError('actual forced effect row')
                if v:R[s].append((a,(v,)))
            else:raise ValueError('actual physical partial cell family')
        A=[];B=[]
        for s in(VALUE,OP):a,b=self.classifier(P[s],s);A.append(a);B.append(b)
        S=tuple(sorted(R,key=sig_wire));I=tuple(Interface(1,(OP,*s[1]),(REL,),0,(0,))for s in S);rows=tuple(tuple(sorted(R[s]))for s in S)
        legacy=Bank(self.K,I,rows).wire();L=self.legacy_s+sum(blen(x)for x in A)+len(blob(legacy))+len(u(len(S)))+sum(len(sig_wire(s))for s in S)
        C=self.compact_s+sum(B)+len(u(len(S)))
        for s,J in zip(S,rows):C+=len(compact_sig(s))+len(compact_table_wire(J,tuple(self.K[t]for t in(OP,*s[1])),self.K[REL],0))
        self.W.charge(sum(1+len(a)for s in S for a,v in R[s]),kind='actual forced typed table lower')
        return L,C
    def active_fields(self,fields,m):
        """Actual distinct answer row bank size m>=2 for nonempty active
        Model. At most one empty reserve-only primitive row. Every other
        row has a nonzero literal ticket. Distinct nondefault row IDs
        appear in compiled readout maps; field lower includes their slots.
        """
        if type(m)is not int or m<2:raise ValueError('actual active bank cardinality')
        L,C=fields;n=len(self.answers);d=m-1
        # RTA1 rows are blobs: empty min2+1, nonempty min4+1.
        # Each nondefault distinct row reference needs a key and a value
        # field somewhere across the legacy tables; >=6B shared overhead
        # for one nonempty readout signature and its blob.
        L+=self.ansbytes+len(u(m))+3+5*d+1+1+6+2*d
        # RTA2 sparse: nonempty row min4; dense min1+n. Empty min2.
        # Across all compact/dense/legacy tables, every distinct nondefault
        # ID needs >=min(bit width,8) bits (actual nonzero ref or dictionary).
        # At least one contextual signature + table tag.
        C+=self.ansbytes+len(u(m))+2+min(4,1+n)*d+1+1+2+ceildiv(d*min(8,d.bit_length()),8)
        return min(L,C)
    def active(self,assignment,m):return self.active_fields(self.fields(assignment),m)
    def ticks(self,size):return 8*(size-self.old_bytes)*(1<<self.bits)
    def max_bank(self,fields,key_cap):
        """Physical cap bounds m monotonically; no arbitrary row count.
        A default row may be unused on source so allow one EXTRA row.
        """
        M=max(1,key_cap+1)
        if self.cap is None:return M
        lo=1;hi=M
        while lo<hi:
            m=(lo+hi+1)//2
            if m==1 or self.active_fields(fields,m)<=self.cap:lo=m
            else:hi=m-1
        return lo
    def keys(self,sig):return prod(self.K[t]for t in(OP,*sig[1]))
    def mapping(self,C,p):
        if C.trace is not self.T or C.carrier!=self.K:raise ValueError('same actual physical diagram carrier')
        D=C.diagram;M={D.keys[v]:D.options[v][j]for v,j in p.items()}
        if C.public_fixed is not None:M.update({('public',i):v for i,v in C.public_fixed})
        return M

@dataclass(frozen=True)
class PaidBound:
    upper:int
    active:object
    bare:int
    bank_cap:int
    routes:tuple

class CardinalityPaid:
    """Cofactor exact unavoidable terminal class + possible key count.
    Independently allocate <=m shared proper rows globally AND per
    actual signature (relax allocation coupling, take min). Charge
    actual mandatory physical fields for EACH m, not max raw at min fee.
    Bare all-history constant branch bounded separately.
    """
    def __init__(self,P,C,W,records,bit_cap):
        self.P=P;self.C=C;self.W=W;self.cap=records;self.bit_cap=bit_cap;self.T=P.T;self.order=()
        if C.trace is not P.T or C.carrier!=P.K or not C.complete:raise ValueError('complete same-source row diagram contract')
        A=Counter();o=0
        for x in self.T.calls:A.update(dict(x.moments.counts));o+=x.moments.old[1]
        self.old=o;self.bare=o+full_mle((A,),P.bits)[1]-P.ticks(P.bare)
    def groups(self,p):
        D=self.C.diagram;A={};roots=[];memo={};V=Counter();S=defaultdict(set);exact=True
        try:
            for r in self.C.calls:roots.append(D.restrict(r,p,memo))
        except (DiagramLimit,Refused,MemoryError,RecursionError):roots=list(self.C.calls);memo.clear();exact=False
        for x,r in zip(self.T.calls,roots):
            k=x.signature,r
            if k not in A:A[k]=Counter()
            A[k].update(dict(x.moments.counts))
            if D.A[r] is not None:V[D.A[r].v]+=x.moments.N
            S[x.signature].add(r)
        self.order=tuple(v for v,n in V.most_common());G=defaultdict(list)
        for (s,r),a in A.items():G[s].append(dict(a))
        K={s:min(len(G[s]),self.P.keys(s))for s in G}
        # Potential key inventory tighter when exact cofactor roots available.
        # Optional: if enough named records, union actual terminal values.
        if exact:
            try:
                for s,R in S.items():
                    # At most #group rows capacity anyway. Stop as soon as
                    # key union proves no stricter cardinality cap exists.
                    Q=set()
                    for r in R:
                        Z,_=D.nodes(r,{})
                        for z in Z:
                            Q.add(D.value[z]);D.check(len(Q)+len(roots)+len(memo),1,'actual possible terminal key support')
                            if len(Q)>=K[s]:break
                        if len(Q)>=K[s]:break
                    K[s]=min(K[s],len(Q))
            except (DiagramLimit,Refused,MemoryError,RecursionError):pass
        return G,K
    def __call__(self,p):
        P=self.P;G,K=self.groups(p);F0=P.fields(P.mapping(self.C,p));M=P.max_bank(F0,sum(K.values()))
        if M<2:return PaidBound(self.bare,None,self.bare,M,('active physical impossible',))
        A=[g for R in G.values()for g in R];base=sum(1+len(a)for a in A);actual=full_mle(A,P.bits)[1]
        U=[actual]*M;routes=[]
        # Joint global distinct row bank bound.
        try:
            C=categorical(A,M,P.bits,self.W,self.cap,self.bit_cap);routes.extend(C.routes)
            for m in range(1,M+1):U[m-1]=min(U[m-1],C.at(m))
        except (Refused,MemoryError):pass
        # Separate actual signatures: m shared rows globally relaxed to m
        # rows per signature, additionally limited by actual key support.
        V=[0]*M
        try:
            for s,R in G.items():
                m=min(M,K[s]);C=categorical(R,m,P.bits,self.W,self.cap,self.bit_cap);routes.extend(C.routes)
                for j in range(1,M+1):V[j-1]+=C.at(min(j,K[s]))
            U=[min(a,b)for a,b in zip(U,V)]
        except (Refused,MemoryError):pass
        active=max(self.old+U[m-1]-P.ticks(P.active_fields(F0,m))for m in range(2,M+1))
        return PaidBound(max(self.bare,active),active,self.bare,M,tuple(routes))


def cofactor_price_bound(C,P,W,records,bit_cap):
    B=CardinalityPaid(P,C,W,records,bit_cap)
    return B,lambda p:B(p).upper


def fit_priced_compiled(E,C,old_bytes,source_token,old_token,required_paid,verify,*,records,conflict_records,bit_cap,accept=None,physical=None,active_only=False):
    """Exact finite joint source cell search with actual partial physical
    code bound. When active_only, consider only nonconstant RTA1/RTA2 CPs;
    caller must keep/evaluate independent actual bare model separately.
    Late row fitter is actual deterministic menu, not all proper rates.
    """
    from weak_answer_witness import Frame,Priced,fit
    from rta_all_use import Edit
    D=C.diagram
    if not C.complete or C.trace is not E.T or C.carrier!=E.K or C.public_fixed is not None and dict(C.public_fixed)!=E.public:raise Refused('actual complete same-layout source diagram required')
    if any(x.moments.N!=1 for x in E.T.calls):raise Refused('actual one-frame terminal receipt scope')
    P=PriceLower(E.T,E.K,E.scheme,E.answers,E.W,E.bits,old_bytes,physical);B=CardinalityPaid(P,C,E.W,records,bit_cap)
    Fm=tuple(Frame(None,x.moments.upper(None,E.bits))for x in E.T.calls);default=[]
    for key,A in zip(D.keys,D.options):
        q,v=key;z=E.public[v]if q=='public'else E.cells.get(v,0);default.append(A.index(z))
    def build(M):
        X=[];Y=[]
        for (kind,k),v in M.items():
            if kind=='public':
                if v!=E.public[k]:X.append((k,v))
            elif kind=='effect':
                if v!=E.cells.get(k,0):Y.append((k,v))
            else:raise ValueError('actual tied RTA materializer domain')
        J=E.trial(Edit(tuple(X),tuple(Y)));cp=E.wire(J,require_price_complete=True)
        if active_only and cp[:4] in (b'RAB1',b'RAB2'):return None
        return Priced(cp,J.raw)
    def fee(p):
        if active_only:return P.ticks(P.active(P.mapping(C,p),2))
        return P.ticks(P.bare)
    def paid(p):
        q=B(p)
        if active_only:return required_paid if q.active is None else q.active
        return q.upper
    return fit(D,Fm,old_bytes,E.bits,source_token,old_token,build,verify,fee,required_paid,
        records=records,conflict_records=conflict_records,default=default,price_cap=physical,
        accept=accept,pack=False,paid_upper=paid,variable_order=lambda p:B.order)
