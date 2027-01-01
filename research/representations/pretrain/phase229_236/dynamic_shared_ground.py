"""Exact shared grounding for actual independent no-Match definition unions.

Every original definition bit is retained, with the same ground Clause/
Goal and shared guard. Pure successful Ref/Atom values are reused only
within their same immutable row and exact context/SpanBank/max_output.
Equal complete ground terms collect physical definition IDs; their OR is
an ordered binary MDD chain, no repeated quadratic incremental OR.

Optional source hook for dynamic_clause_family.compiled_root; no closure,
model-selection, witness-mask or source-law replacement.
"""
from collections import Counter,defaultdict
from dynamic_clause_memory import (Execution,RawContext,Ref,Clause,Goal,GroundAtom,
                                   GroundClause,GroundGoal)
from dynamic_clause_family import model_factory
from dynamic_clause_union import DefinitionFamily
from latent_rule_provenance import Arena
from joint_latent_parse import Refused as ParseRefused

def atoms(x):
    return (x.head,)+x.body if isinstance(x,Clause)else x.body

def refs(a):
    yield a.name
    for t in a.args:
        if isinstance(t.value,Ref):yield t.value

def room(e):
    return e.args==('retained vector cells',)

class BoundRow:
    def __init__(self,row,span,context,L,max_output,atom_count,ref_count,stats):
        self.row=row;self.X=Execution(span,context);self.L=L;self.cap=max_output
        self.A=atom_count;self.R=ref_count;self.stats=stats
        self.V={};self.G={};self.H=Arena(L);self.keep=True
    def close(self):
        self.V.clear();self.G.clear();self.H.close()
    def shed(self):
        self.close();self.keep=False;self.stats['ground_cache_sheds']+=1
    def retain(self,M,k,v,n):
        if not self.keep:return
        try:self.H.add(n)
        except ParseRefused as e:
            if room(e):return
            raise
        M[k]=v
    def value(self,r):
        self.L.charge()
        if r in self.V:
            self.stats['ground_ref_hits']+=1;return self.V[r]
        self.stats['ground_ref_evals']+=1
        z=r.value(self.row,self.X,self.L,self.cap)
        if self.R[r]>1:self.retain(self.V,r,z,2+len(z))
        return z
    def atom(self,a):
        self.L.charge()
        if a in self.G:
            self.stats['ground_atom_hits']+=1;return self.G[a]
        L=self.L;n=self.value(a.name);X=[];h=0
        try:
            z=1+len(n);L.take(z);h+=z
            for t in a.args:
                x=t.value if type(t.value)is int else self.value(t.value)
                z=1+(len(x)if type(x)is bytes else 0);L.take(z);h+=z;X.append(x)
            g=GroundAtom((a.name_sort,n,tuple(t.sort for t in a.args)),tuple(X))
        finally:L.release(h)
        self.stats['ground_atom_evals']+=1
        if self.A[a]>1:self.retain(self.G,a,g,g.cells+2)
        return g
    def item(self,x):
        # Owner exact ground data types and variable/argument scopes.
        h=0;Y=[];L=self.L
        try:
            for a in atoms(x):
                y=self.atom(a);L.take(y.cells);h+=y.cells;Y.append(y)
            if isinstance(x,Clause):return GroundClause(Y[0],tuple(Y[1:]))
            return GroundGoal(x.group,tuple(Y),x.project)
        finally:L.release(h)
    def resolve(self,x):
        try:return self.item(x)
        except ParseRefused as e:
            # Pure current item has NOT been emitted. Drop optional
            # row memo before one exact retry on retained-cell refusal.
            if not room(e)or not self.H.n:raise
            self.shed()
            return self.item(x)

def plan(F,H):
    """Actual immutable physical definition IDs and per-predicate
    reference demand. No fixed ontology or arity."""
    L=F.L;P=F.base.P;N=len(P.sigs)
    if type(F)is not DefinitionFamily or F.factory is not model_factory or F.domains!=(2,)*len(F.defs):
        raise ParseRefused('shared grounding requires owner independent definition family')
    if F.fixed is not F.base or any(c.clauses or c.goals or c.matches for c in F.base_cons):
        raise ParseRefused('nonempty fixed constructor base: owner grounding')
    if len(F.local)!=len(F.defs):
        raise ParseRefused('actual no-Match definition-local ABI')
    # Factory validated every actual static/dynamic constructor. Verify
    # identity/scoping of the actual local sequence without reparsing CP.
    H.add(N+1);G=[[]for _ in range(N+1)];needs_context=False
    for i,((p,x),(j,J,M))in enumerate(zip(F.defs,F.local)):
        L.charge()
        if j!=i or J!=(1,)or M.P is not P or M.span is not F.base.span or M.G is not F.base.G:
            raise ParseRefused('actual immutable local physical definition identity')
        if not isinstance(x,(Clause,Goal))or not 0<=p<=N:
            raise ParseRefused('actual independent non-Match definition')
        c=M.static if p==N else M.constructors[p]
        if c.matches or (c.clauses,c.goals)!=(((x,),())if isinstance(x,Clause)else((),(x,))):
            raise ParseRefused('actual local definition-only body')
        L.charge(N+1)
        if any(v.clauses or v.goals or v.matches for k,v in enumerate(M.constructors+(M.static,))if k!=p):
            raise ParseRefused('actual one-local-definition model')
        H.add(2);G[p].append((i,x))
        needs_context|=M.requires_context
    return G,needs_context

def demand(D,H,L):
    A=Counter();R=Counter()
    for i,x in D:
        for a in atoms(x):
            L.charge()
            if a not in A:H.add(2)
            A[a]+=1
            for r in refs(a):
                L.charge()
                if r not in R:H.add(2)
                R[r]+=1
    return A,R

def shared_ground(F,DB,context,max_output,B,A):
    """Return (C,Q,integer receipt). C/Q key is actual GroundClause or
    GroundGoal; value is exact Boolean owner's root for OR of ALL
    actual physical definition bits instantiating that same term.
    A is owner outer Arena retaining resulting map charge; B is owner
    Boolean. On named failure caller discards THIS attempt's arenas
    and retries same owner compiled_root without this optional hook.
    MemoryError is fail-stop, no partial chart result.
    """
    L=F.L
    if B.L is not L or A.L is not L or len(DB)!=len(F.base.P.sigs):
        raise ValueError('actual shared grounding storage/arena interface')
    P=F.base.P;N=len(P.sigs);H=Arena(L);E=Arena(L);G=K=None;C={};Q={};stats=Counter()
    try:
        G,needed=plan(F,H)
        if needed and context is None:raise ParseRefused('actual causal raw context required')
        if context is not None and(not isinstance(context,RawContext)or context.G.wire()!=F.base.G.wire()):
            raise ValueError('actual same grammar raw context')
        for p in range(N+1):
            D=G[p];rows=DB[p]if p<N else((),);S=P.sigs[p]if p<N else()
            K=Arena(L)
            try:
                a,r=demand(D,K,L)
                for row in rows:
                    if len(row)!=len(S)or any(type(x)is not bytes for x in row):
                        raise ValueError('actual typed constructor row')
                    L.charge(1+len(row))
                    if not D:continue
                    R=BoundRow(row,F.base.span,context,L,max_output,a,r,stats)
                    try:
                        for i,x in D:
                            L.charge();y=R.resolve(x);stats['ground_instantiations']+=1
                            T=C if isinstance(y,GroundClause)else Q
                            U=T.get(y)
                            def take(ar,n):
                                try:ar.add(n)
                                except ParseRefused as e:
                                    if not room(e)or not R.H.n:raise
                                    R.shed();ar.add(n)
                            if U is None:
                                take(A,y.cells+2);U=set();T[y]=U
                            if i not in U:
                                take(E,1);U.add(i);stats['ground_guard_memberships']+=1
                    finally:R.close()
            finally:K.close();K=None
            a=r=None
        # The grouping plan no longer has any consumer.
        D=G=None;H.close()
        # All physical IDs for each term are known; direct ordered OR
        # positive variables = var_i ? true : suffix OR.
        # Any repeated actual occurrence of the SAME physical definition
        # contributes the SAME bit exactly once, not a new parameter.
        for T in (C,Q):
            for x,U in T.items():
                n=len(U);E.add(n)
                try:
                    z=B.zero
                    for i in sorted(U,reverse=True):
                        L.charge();z=B.mk(i,(z,B.one))
                    T[x]=z
                finally:E.drop(n)
                E.drop(n);del U
        stats['shared_ground_frames']=1
        stats['ground_distinct_clauses']=len(C);stats['ground_distinct_goals']=len(Q)
        return C,Q,dict(stats)
    finally:E.close();H.close()

