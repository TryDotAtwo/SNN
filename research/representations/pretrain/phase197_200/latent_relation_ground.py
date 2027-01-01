"""Optional finite-ground observation congruence for actual RMP2.

Boolean-semiring least fixed point on all potential ground rule instances;
canonical residuals under arbitrary future insertions. Nonmonotone writes
use exact essential fact support, never insertion residual. No parser copy.
"""
from dataclasses import dataclass
from itertools import product
from collections import defaultdict,deque
from fractions import Fraction as F
from latent_relation_memory import State,Carrier,Mass,value_tuple
from latent_relation_observation import TOP,body_domain,allowed,FilterCarrier
from joint_latent_parse import Refused
from causal_native_package import u,blob

def ground_atom(a,E):return a.pred,value_tuple(a,E)

def assignments(V,B):
    K=tuple(sorted(V));A=tuple(V[k]for k in K)
    if any(x is TOP for x in A):raise Refused("unknown finite ground domain")
    n=1
    for x in A:n*=len(x)
    B.admit(n*(1+len(K)),0)
    def rows():
        # itertools.product pools each iterable. Named scratch preadmitted.
        m=sum(map(len,A));B.take(m)
        try:
            for v in product(*(tuple(sorted(x))for x in A)):
                B.charge(1+len(K));yield dict(zip(K,v))
        finally:B.release(m)
    return rows(),n

def atom_cells(a):return 2+len(a[1])+sum(map(len,a[1]))

class BDD:
    """Canonical reduced ordered Boolean decision diagram. Actual node
    IDs are exact function identities for one fixed ground variable
    ordering. No hash collision is a proof (dict checks exact tuples)."""
    def __init__(self,B):
        self.B=B;self.nodes=[None,None];self.unique={};self.apply_cache={}
    def make(self,v,l,r):
        if l==r:return l
        k=(v,l,r);z=self.unique.get(k)
        if z is None:self.B.take(7);z=len(self.nodes);self.nodes.append(k);self.unique[k]=z
        return z
    def var(self,v):return self.make(v,0,1)
    def op(self,op,a,b):
        self.B.charge()
        if a>b:a,b=b,a
        if op==0: # and
            if a==0:return 0
            if a==1 or a==b:return b
        elif op==1:
            if a==0 or a==b:return b
            if a==1:return 1
        else:raise ValueError("actual Boolean operation")
        k=(op,a,b);z=self.apply_cache.get(k)
        if z is not None:return z
        va,al,ar=self.nodes[a];vb,bl,br=self.nodes[b];v=min(va,vb)
        l=self.op(op,al if va==v else a,bl if vb==v else b)
        r=self.op(op,ar if va==v else a,br if vb==v else b)
        z=self.make(v,l,r);self.B.take(4);self.apply_cache[k]=z;return z
    def conjunction(self,A):
        r=1
        for a in A:
            r=self.op(0,r,a)
            if not r:break
        return r
    def support(self,roots):
        B=self.B;R=tuple(roots);m=4*len(self.nodes)+len(R);B.take(m)
        try:
            seen=set();V=set();Q=list(R)
            while Q:
                a=Q.pop();B.charge()
                if a<2 or a in seen:continue
                seen.add(a);v,l,r=self.nodes[a];V.add(v);Q.extend((l,r))
            return frozenset(V)
        finally:B.release(m)
    def insert(self,roots,ids):
        """Actual cofactor all inserted variables true. Repeated insert
        is idempotent, aliases use exactly one variable identity."""
        B=self.B;M={};held=0
        def go(a):
            nonlocal held
            B.charge()
            if a<2:return a
            if a in M:return M[a]
            v,l,r=self.nodes[a]
            z=go(r)if v in ids else self.make(v,go(l),go(r))
            B.take(2);held+=2;M[a]=z;return z
        try:return tuple(go(a)for a in roots)
        finally:B.release(held)
    def value(self,a,ids,L):
        while a>=2:
            L.charge();v,l,r=self.nodes[a];a=r if v in ids else l
        return a
    def drop_apply_cache(self):
        n=4*len(self.apply_cache);self.apply_cache.clear();self.B.release(n)
    def truncate(self,n):
        # Only discard optional cofactor nodes. Earlier canonical roots
        # reference only earlier IDs (children predate parents).
        if self.apply_cache:raise AssertionError("actual empty optional cache")
        for k in self.nodes[n:]:del self.unique[k]
        del self.nodes[n:]

class Ground:
    """Every requested relation observer, actual rule-set priors.
    Grounding uses necessary domains from already certified filter.
    Unknown domain, work/cell/recursion refusal is safe direct fallback.
    """
    def __init__(self,Q,B):
        self.Q=Q;self.P=P=Q.P;self.B=B;self.rule_ground=[];self.outputs=[]
        producers=defaultdict(list);query_atoms=set();self.assignment_quote=0
        def keep_atom(a):return Q.keep(a[0],a[1],B)
        def take_atom(a):B.take(atom_cells(a))
        for i in Q.rids:
            r=P.rules[i];D=body_domain(r.body,Q.domains,Q.possible,B)
            if D is None:continue
            it,n=assignments(D,B);self.assignment_quote+=n
            try:
                for E in it:
                    h=ground_atom(r.head,E)
                    if not keep_atom(h):continue
                    A=tuple(ground_atom(a,E)for a in r.body)
                    B.charge(1+len(A));take_atom(h)
                    for a in A:take_atom(a)
                    k=len(self.rule_ground);B.take(2+len(A));self.rule_ground.append((i,h,A));producers[h].append(k)
            finally:it.close()
        for q in P.queries:
            D=body_domain(q.body,Q.domains,Q.possible,B);Z=defaultdict(list)
            if D is not None:
                it,n=assignments(D,B);self.assignment_quote+=n
                try:
                    for E in it:
                        key=tuple(E[v]for v in q.project);A=tuple(ground_atom(a,E)for a in q.body)
                        B.take(1+len(A)+len(key)+sum(map(len,key)))
                        for a in A:
                            take_atom(a);query_atoms.add(a)
                        Z[key].append(A)
                finally:it.close()
            # Query mode0 always supplies exactly one root, incl false.
            if q.mode==0 and ()not in Z:Z[()]=[]
            self.outputs.append(tuple((k,tuple(Z[k]))for k in sorted(Z)))
        # Ground demand through all reachable rule heads. Nonreachable
        # rule instances cannot affect any actual requested observer.
        live=set(query_atoms);stack=list(query_atoms);rules=set()
        while stack:
            a=stack.pop();B.charge()
            for i in producers.get(a,()):
                if i in rules:continue
                B.take(1);rules.add(i)
                for b in self.rule_ground[i][2]:
                    if b not in live:B.take(1);live.add(b);stack.append(b)
        self.live=tuple(sorted(live));self.rules=tuple(self.rule_ground[i]for i in sorted(rules));B.take(len(self.live)+len(self.rules))
        def writable(a):
            p,x=a
            return Q.writable[p]and all(allowed(D,v)for D,v in zip(Q.input_domains[p],x))
        # Even if a written column was TOP, only actual finite ground
        # tuples can influence a requested formula; all others omitted.
        self.atoms=tuple(a for a in self.live if writable(a))
        self.ids={a:i for i,a in enumerate(self.atoms)};B.take(2*len(self.atoms))
        self.dd=BDD(B);D=self.dd;self.root_rows=[]
        self.keys=tuple(tuple(k for k,A in row)for row in self.outputs)
        for selection,ticket in P.rule_sets:
            selected=set(selection);Z={a:D.var(self.ids[a])if a in self.ids else 0 for a in self.live}
            # All finite ground atoms: for each Boolean assignment the
            # ascending positive closure stabilizes in <=#atoms growth
            # rounds; canonical function equality detects simultaneous fixpoint.
            B.take(len(Z))
            try:
                while True:
                    changed=False
                    for i,h,A in self.rules:
                        B.charge(1+len(A))
                        if i not in selected:continue
                        a=D.op(1,Z[h],D.conjunction(Z[b]for b in A))
                        if a!=Z[h]:Z[h]=a;changed=True
                    if not changed:break
                R=[]
                for row in self.outputs:
                    for key,A in row:
                        r=0
                        for body in A:r=D.op(1,r,D.conjunction(Z[b]for b in body))
                        R.append(r)
                B.take(len(R));self.root_rows.append(tuple(R))
            finally:B.release(len(Z))
        self.root_rows=tuple(self.root_rows)
        self.essential=D.support(a for R in self.root_rows for a in R)
        self.essential_atoms=frozenset(self.atoms[i]for i in self.essential);B.take(len(self.essential_atoms))
        D.drop_apply_cache()
        self.closure=None
    def keep(self,p,row):return (p,row)in self.essential_atoms
    def ids_for(self,facts,L):
        A=set()
        for p,R in enumerate(facts):
            for row in R:
                L.charge(1+len(row));a=(p,row)
                if a in self.essential_atoms:A.add(self.ids[a])
        return frozenset(A)
    def signature(self,roots,ids,L):
        A=[];i=0
        for q,K in zip(self.P.queries,self.keys):
            if q.mode==0:
                A.append(bytes((self.dd.value(roots[i],ids,L),)));i+=1;continue
            R=[]
            for k in K:
                if self.dd.value(roots[i],ids,L):R.append(k)
                i+=1
            A.append(u(len(R))if q.mode==1 else u(len(R))+b"".join(b"".join(blob(x)for x in k)for k in R))
        if i!=len(roots):raise AssertionError("actual ground query root geometry")
        return tuple(A)
    def compile_residuals(self):
        """Complete canonical right congruence under arbitrary future
        primitive additions of relevant atoms (stronger than actual
        grammar words). For all queried membership outputs, distinct
        root tuples have distinguishing additions. Count-only may merge
        more; never a universal state or bit lower for other encodings."""
        if any(w.mode for c in self.P.choices for e in c.effects for w in e):raise Refused("nonmonotone exact support only")
        B=self.B;D=self.dd;ids=tuple(sorted(self.essential));R=[];I={};trans=[];todo=deque()
        def put(x):
            if x in I:return I[x]
            B.take(2+len(x));n=len(R);R.append(x);I[x]=n;todo.append(n);return n
        init=tuple(put(x)for x in self.root_rows)
        # Table admission on actual discovered residual support; no
        # exponential assumed count or arbitrary width.
        while todo:
            i=todo.popleft();x=R[i];B.take(1+len(ids))
            trans.append(tuple(put(D.insert(x,frozenset((j,))))for j in ids))
        self.closure=(init,tuple(R),{j:i for i,j in enumerate(ids)},tuple(trans))
        return self.closure
    def receipt(self):
        return dict(ground_assignments_upper=self.assignment_quote,ground_atoms=len(self.live),ground_rules=len(self.rules),
                    ground_write_atoms=len(self.atoms),essential_ground_atoms=len(self.essential),
                    boolean_nodes=len(self.dd.nodes),observer_roots=len(self.root_rows[0])if self.root_rows else 0,
                    complete_addition_residual_classes=None if self.closure is None else len(self.closure[1]))

class GroundCarrier(FilterCarrier):
    """Arbitrary exact insert/delete/replace. Keep all and only BDD-
    essential ground facts; actual closure/readout directly via BDD."""
    def __init__(self,A,P,Q,G):super().__init__(A,P,Q);self.G=G
    def project(self,s,boundary=None):
        L=self.L;L.take(s.cells)
        try:
            f=tuple(frozenset(x for x in r if self.G.keep(i,x))for i,r in enumerate(s.facts))
            k=s.choices if boundary is None else tuple((a,b)for a,b in s.choices if self.Q.future_share(a,boundary,L))
            return State(f,k,s.rules,s.ordinal,s.pending)
        finally:L.release(s.cells)
    def observer_mass(self,V):
        return observed_mass(self,V,lambda s:self.G.signature(self.G.root_rows[s.rules],self.G.ids_for(s.facts,self.L),self.L))

@dataclass(frozen=True)
class Residual:
    base:State # always empty fact sets; actual shared/pending/rule state
    root:int # complete canonical future-addition observer class
    @property
    def cells(self):return self.base.cells+1

class ResidualCarrier(Carrier):
    """Actual Program.transitions on empty facts produces EXACT delta
    for insert-only effects. Complete proved residue DFA applies the
    same real writes; no second effect interpreter."""
    def __init__(self,A,P,Q,G):
        super().__init__(A,P);self.Q=Q;self.G=G;self.empty=tuple(frozenset()for _ in P.sigs)
        self.init,self.rows,self.ids,self.delta=G.closure
    def initial(self):return self._collect((Residual(s,self.init[s.rules]),self.A.number(p))for s,p in self.P.initial())
    def step(self,V,e):
        def rows():
            for s,x in V.rows:
                T=self.P.transitions(s.base,e,self.L);total=F(0)
                try:
                    for q,p in T:
                        if p<=0:raise ValueError("actual proper positive transition")
                        total+=p;z=s.root
                        for i in self.G.ids_for(q.facts,self.L):
                            self.L.charge();z=self.delta[z][self.ids[i]]
                        yield Residual(State(self.empty,q.choices,q.rules,q.ordinal,q.pending),z),self.A.mul(x,self.A.number(p))
                    if total!=1:raise ValueError("actual normalized semantic transition")
                finally:
                    if callable(getattr(T,"close",None)):T.close()
        return self._collect(rows(),V.cells)
    def boundary(self,V,i):
        def rows():
            for s,x in V.rows:
                q=s.base;k=tuple((a,b)for a,b in q.choices if self.Q.future_share(a,i,self.L))
                yield Residual(State(self.empty,k,q.rules,q.ordinal,q.pending),s.root),x
        return self._collect(rows(),V.cells)
    def observer_mass(self,V):
        return observed_mass(self,V,lambda s:self.G.signature(self.rows[s.root],(),self.L))

def observed_mass(C,V,signature):
    A=C.A;L=C.L;D={};n=0;L.take(V.cells)
    try:
        for s,x in V.rows:
            k=signature(s)
            if k in D:D[k]=A.add(D[k],x)
            else:
                q=2+len(k)+sum(map(len,k));L.take(q);n+=q;D[k]=x
        return tuple(D.items())
    finally:L.release(V.cells+n)

def offer(Q,A,B):
    """Optional exact grounded route. Admit completed grounding only
    under actual prep budget. Full addition-closure optional; any
    refusal retains already certified ground support, not an invented
    deterministic approximation. Compare actual finite geometry; no
    wall-time or all-history sparse occupancy prediction."""
    P=Q.P;work=0
    for body in tuple(q.body for q in P.queries)+tuple(P.rules[i].body for i in Q.rids):
        V=body_domain(body,Q.domains,Q.possible,B)
        if V is None:continue
        n=1
        for x in V.values():
            if x is TOP:raise Refused("actual ground observation has unknown variable domain")
            n*=len(x)
        work+=n*(1+len(V))
    B.admit(work,0)
    G=Ground(Q,B)
    # Only try a complete addition automaton when a nontrivial fact
    # state could be replaced. Bounded actual named allowance decides.
    if G.essential and not any(w.mode for c in P.choices for e in c.effects for w in e):
        snap=B.live;before=len(G.dd.nodes)
        try:
            C=G.compile_residuals()
            # One integer residue vs arbitrary set of relevant atom
            # memberships. Must have enough distinct futures to justify
            # exact shared table under a worst-case variable-state
            # geometry, not a made-up occupancy forecast.
            k=len(G.essential);classes=len(C[1]);shared=B.live-snap
            per=sum(atom_cells(a)for a in G.essential_atoms)
            # 2**k * (per+1) upper for direct state payload, saturated
            # at the only comparison scale; exact when unsaturated.
            target=shared+2*classes
            cap=target+1
            count=cap if k>=cap.bit_length()else min(cap,1<<k)
            full=min(cap,count*(per+1))
            if classes<=count and target<full:return ResidualCarrier(A,P,Q,G),G
            # No provable worst-case named geometry preference over
            # filtered finite facts. Keep exact essential ground route.
            G.closure=None;del C
        except (Refused,RecursionError):
            # No partial closure table can be executed.
            G.closure=None
        # New nodes/partial table are unreferenced by certified original
        # observer roots. Release optional retained allowance; work stays.
        G.dd.truncate(before);B.rollback(snap)
    return GroundCarrier(A,P,Q,G),G

