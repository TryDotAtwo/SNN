"""Exact definition-only acquisition for the actual independently guarded
dynamic constructor family.  No proof witness products are needed by
that family.  Complete C.defs has precisely the owner's first-intern
order; C.witness is deliberately empty, NOT a proof exclusion.

The owner enumerates every fact/transport definition BEFORE its local
minimal-proof closure, which never interns a definition.  Optional
complete-role rectangle and body-index covers skip only previously
interned definitions.  Refusal can discard these covers and replay
the SAME frame's extracted definitions, never a partial family.
"""
from collections import defaultdict,Counter
from itertools import product,permutations,combinations
from dynamic_clause_acquire import Catalog,Input,goal,fact,transport
from dynamic_acquire_reuse import RowExecution
from joint_latent_parse import Refused as ParseRefused
from predictive_state_operations import Refused

REFUSALS=(Refused,ParseRefused,RecursionError)

def ibytes(n):return max(1,(n.bit_length()+7)//8)

def supported_orders(C,available,n,charge):
    """First occurrences of actual supported X in owner lex J order.
    Equal copy values use their smallest unused source-copy index;
    choosing another identical index makes no new X (nor goal)."""
    I=tuple(i for i,x in enumerate(C)if x in available)
    charge(1+len(C))
    if n>len(I):return
    if len({C[i]for i in I})==len(I):
        for J in permutations(I,n):
            charge(1+n);yield tuple(C[j]for j in J)
        return
    used=set();X=[]
    def visit():
        if len(X)==n:
            yield tuple(X);return
        seen=set()
        for i in I:
            charge()
            x=C[i]
            if i in used or x in seen:continue
            seen.add(x);used.add(i);X.append(x)
            yield from visit()
            X.pop();used.remove(i)
    yield from visit()

def index(V):
    D=defaultdict(list)
    for i,v in enumerate(V):D[v].append(i)
    return {v:tuple(I)for v,I in D.items()}

def bitset(I):
    z=0
    for i in I:z|=1<<i
    return z

def contained(A,B):
    return all(a&~b==0 for a,b in zip(A,B))

class DefinitionCatalog(Catalog):
    """Same complete offered physical definition set AND first IDs
    as Catalog; distinct acquisition contract: no witness-mask catalog.
    Exact guarded family source replay remains required for scoring.
    Holds conservative named payload for optional covers + frame data;
    physical Python allocator and hard process AS remain external.
    """
    definition_only=True
    witnesses_complete=False
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self._outer=0;self._held=0;self._cover={}
    def charge(self,n=0,w=1):
        super().charge(self._outer+self._held+n,w)
    def _drop(self):
        self._cover.clear();self._held=0
    def _new(self,p,x):
        # Actual owner physical definition identity and order.
        if (p,x)not in self.ids:
            self.charge(w=1);self.intern(p,x)
    def _mask_admissible(self,N):
        return self.L.bits is None or N<=self.L.bits
    def _covered(self,k,A):
        R=self._cover.get(k,())
        self.charge(w=1+len(A)*len(R))
        return any(contained(A,B)for B,n in R)
    def _retain(self,k,A):
        # The associated full rectangle/subset already interned.
        # Never cache a partial emission.
        R=self._cover.get(k,())
        self.charge(w=1+len(A)*len(R))
        if any(contained(A,B)for B,n in R):return
        z=5+len(A)+sum(map(ibytes,A))
        try:self.charge(z,w=1)
        except REFUSALS:return
        Q=[(B,n)for B,n in R if not contained(B,A)]
        # Both old and replacement lists coexist only for this update.
        try:self.charge(z+2*len(Q)+2,w=1+len(Q))
        except REFUSALS:return
        self._cover[k]=Q+[(A,z)]
        self._held+=z-sum(n for B,n in R if contained(B,A))
    def _facts(self,p,N,J,*,covers):
        if any(not a for a in J):return
        k=(0,p,len(J));A=None
        if covers and self._mask_admissible(len(N)):
            self.charge(len(J)+sum(map(len,J)),w=1+sum(map(len,J)))
            A=tuple(bitset(x)for x in J)
            if self._covered(k,A):
                self.stats['covered_fact_rectangles']+=1;return
        for I in product(*J):
            args=tuple(N[j]for j in I)
            for h in range(len(N)):
                self.charge(w=1+len(I));self._new(p,fact(N[h],args))
        if A is not None:self._retain(k,A)
    def _transports(self,p,N,V,n,*,covers):
        # Original owner combinations over all j!=h, then rejects
        # any body containing head VALUE. Restrict eligible indices
        # first: identical passing combination sequence.
        kmax=(self.clause_cap-1)//(2+n)-1
        if kmax<=0:return
        for h,a in enumerate(V):
            self.charge(len(V),w=1+len(V))
            I=tuple(j for j,v in enumerate(V)if v!=a)
            m=min(kmax,len(I))
            if not m:continue
            k=(1,p,n,h,kmax);A=None
            if covers and self._mask_admissible(len(N)):
                A=(bitset(I),)
                if self._covered(k,A):
                    self.stats['covered_transport_families']+=1;continue
            for d in range(1,m+1):
                for J in combinations(I,d):
                    self.charge(w=1+d);self._new(p,transport(N[h],tuple(N[j]for j in J),n))
            if A is not None:self._retain(k,A)
    def _prepare(self,S):
        # Complete observed row incidence: a later fact offer only
        # from rows containing every requested actual argument value.
        I=[];P=defaultdict(list);z=0
        for i,(p,N,V)in enumerate(S):
            self.charge(z+3+5*len(V)+sum(map(len,V)),w=1+len(V))
            D=index(V);k=3+len(V)+sum(2+len(v)for v in D)
            z+=k;I.append(D)
            for v in D:
                self.charge(z+2,w=1);P[v].append(i);z+=2
        return tuple(I),P,z
    def _source(self,args,S,I,P,first,covers):
        n=len(args)
        if first or not args or I is None:
            rows=range(len(S))
        else:
            Q=tuple(P.get(x,())for x in args)
            self.charge(w=1+n)
            rows=min(Q,key=len)
        for i in rows:
            p,N,V=S[i]
            self.charge(n,w=1+n)
            if I is None:
                A=tuple(tuple(j for j,v in enumerate(V)if v==x)for x in args)
                self.charge(n+n*len(V),w=1+n*len(V))
            else:A=tuple(I[i].get(x,())for x in args)
            self._facts(p,N,A,covers=covers)
            if first:self._transports(p,N,V,n,covers=covers)
    def _enumerate(self,Q,C,sizes,allow_nullary,S,*,fast):
        I=P=None;extra=0
        original=self._outer
        if fast:I,P,extra=self._prepare(S);self._outer+=extra
        done_args=set();done_n=set()
        try:
            for p,N,V in Q:
                if fast:self.charge(3+5*len(V)+sum(map(len,V)),w=1+len(V))
                q=index(V)if fast else None
                z=0 if q is None else 3+len(V)+sum(2+len(v)for v in q)
                self.charge(z,w=1+len(V));self._outer+=z
                try:
                    for n in sizes:
                        if n==0 or n==1 and not allow_nullary:continue
                        if fast:Xs=supported_orders(C,q,n,lambda w=1:self.charge(w=w))
                        else:Xs=(tuple(C[j]for j in J)for J in permutations(range(len(C)),n))
                        for X in Xs:
                            A=tuple(q.get(x,())for x in X)if fast else tuple(tuple(j for j,v in enumerate(V)if v==x)for x in X)
                            if any(not a for a in A):continue
                            args=X[1:]
                            # All K in actual owner product order.
                            for K in product(*A):
                                self.charge(w=1+n)
                                self._new(p,goal(N[K[0]],tuple(N[j]for j in K[1:])))
                                if not fast:
                                    self._source(args,S,None,None,True,False);continue
                                if args not in done_args:
                                    self._source(args,S,I,P,len(args)not in done_n,True)
                                    k=3+len(args)+sum(map(len,args))
                                    self.charge(k);self._outer+=k;done_args.add(args);done_n.add(len(args))
                finally:self._outer-=z
        finally:self._outer=original
    def observe(self,I,*,source_fields,query_fields,all_subsets=False,allow_nullary=False):
        if not isinstance(I,Input)or len(I.DB)!=len(self.refs):raise ValueError('actual canonical input frame')
        if not self.complete:raise Refused('incomplete acquisition is fail-stop')
        S=[];Q=[];C=I.copies;k=len(C);sizes=range(1,k+1)if all_subsets else (k,)
        self._outer=0
        try:
            self.charge(1);self.rec+=1;self.frames.append(I.token);self.stats['frames']+=1
            sf=set(source_fields);qf=set(query_fields)
            for p,(rows,R,F0)in enumerate(zip(I.DB,self.refs,self.fields)):
                if not R:continue
                src=bool(F0&sf);qry=bool(F0&qf)
                if src and qry:raise ValueError('actual distinct source/query occurrence routes')
                if not(src or qry):continue
                for row in rows:
                    B=RowExecution(self.M.span,I.context,R,row,self.L)
                    try:v=tuple(r.value(row,B,self.L)for r in R)
                    finally:self.stats['raw_read_memo_hits']+=B.hits;B.close()
                    z=3+len(v)+sum(map(len,v));self.charge(z,w=1+sum(map(len,v)));self._outer+=z
                    (S if src else Q).append((p,R,v))
            failed=False
            try:self._enumerate(Q,C,sizes,allow_nullary,S,fast=True)
            except REFUSALS:failed=True
            if failed:
                # Optional caches only. All completed new definitions
                # are exactly the canonical prefix; replay from the
                # actual extracted S/Q cannot change their prior IDs.
                self._drop();self.stats['definition_route_refusals']+=1
                self._enumerate(Q,C,sizes,allow_nullary,S,fast=False)
            self.stats['complete_definition_frames']+=1
        except BaseException:self.complete=False;raise
        finally:self._outer=0
    def masks(self,*a,**kw):
        raise Refused('definition-only acquisition has no complete witness mask catalog')
    def offers(self,*a,**kw):
        raise Refused('use actual independently guarded definition family, not witness masks')

