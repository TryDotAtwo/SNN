"""Exact factorized positive posterior over full nominal RMP fact sets.

All-path parser is the existing joint_latent_parse (incl RoleProvider).
For insert-only actual effects, the accumulated DB is a measure DAG of
actual transactional union maps, not a sparse table over every database.
No query/answer needed at build. Shared draws, raw identities and exact
positions are retained in the control state; no independent latent alias
approximation. Arbitrary unsupported/nonmonotone models use original RMP.

A node is (tag,a,b): 0 unit(empty DB), 1 positive scale(child,pair),
2 sum(left,right), 3 actual insert pushforward(child,deltaID).
Node IDs topological. Directed p/masses give rigorous enclosures, not
identification of distinct true scalar values in the same box.
"""
from dataclasses import dataclass
from collections import Counter
from fractions import Fraction as F
from decimal import Decimal
from itertools import chain
from latent_relation_memory import Program,State,Mass,POSITION,classifier,episode
from latent_relation_observation import field_bind
from joint_latent_parse import Refused,lift_field,canonical_baseline

UNIT=0;SCALE=1;SUM=2;INSERT=3

def fact_cells(db):
    return len(db)+sum(1+len(row)+sum(map(len,row))for r in db for row in r)

def scalar_cells(v):
    if isinstance(v,F):return 2+(abs(v.numerator).bit_length()+7)//8+(v.denominator.bit_length()+7)//8
    if isinstance(v,Decimal):
        q=v.as_tuple();return 3+len(q.digits)+(abs(q.exponent).bit_length()+7)//8
    if type(v)is int:return 1+(abs(v).bit_length()+7)//8
    raise ValueError("actual directed finite scalar")
def pair_cells(p):return 2+sum(map(scalar_cells,p))

def insert_only(P):
    return type(P)is Program and not any(w.mode for c in P.choices for a in c.effects for w in a)

class Arena:
    """Actual retained node/delta/index budget from caller; reserve on
    main Limits BEFORE parser. Parser's Queue base_live invariant then
    holds throughout. Local named cell counts include scalar payload
    and interned raw values, not Python AS or external callback storage."""
    def __init__(self,A,cap):
        if type(cap)is not int or cap<0:raise ValueError("actual parse forest capacity")
        self.A=A;self.L=A.L;self.cap=cap;self.used=0;self.peak=0;self.owned=0
        self.L.take(cap);self.owned=cap
        try:
            self.nodes=[];self.masses=[];self.node_ids={};self.deltas=[];self.delta_ids={};self.words={}
            self.index_cells=0
            self._node((UNIT,0,0),A.one)
        except BaseException:self.close();raise
    def take(self,n):
        self.L.charge(0)
        if type(n)is not int or n<0 or self.used+n>self.cap:raise Refused("factorized parse forest named cells")
        self.used+=n;self.peak=max(self.peak,self.used)
    def release(self,n):
        self.used-=n
        if self.used<0:raise AssertionError("forest local cells")
    def index(self,n):self.take(n);self.index_cells+=n
    def _node(self,k,m):
        i=len(self.nodes);self.take(4+pair_cells(m)+(pair_cells(k[2])if k[0]==SCALE else 0));self.index(4)
        self.nodes.append(k);self.masses.append(m);self.node_ids[k]=i;return i
    def scale(self,a,p):
        self.L.charge()
        if not p[1]:raise ValueError("actual zero mass forest occurrence")
        if p==self.A.one:return a
        k=(SCALE,a,p);i=self.node_ids.get(k)
        if i is not None:return i
        return self._node(k,self.A.mul(self.masses[a],p))
    def sum(self,a,b):
        self.L.charge()
        if a>b:a,b=b,a
        # Same child twice is TWO measure occurrences, not idempotent.
        k=(SUM,a,b);i=self.node_ids.get(k)
        if i is not None:return i
        return self._node(k,self.A.add(self.masses[a],self.masses[b]))
    def _word(self,w):
        if type(w)is not bytes:raise ValueError("actual raw fact port")
        v=self.words.get(w)
        if v is None:
            self.take(1+len(w));self.index(2);self.words[w]=w;v=w
        return v
    def delta(self,facts):
        if not any(facts):return None
        self.L.charge(fact_cells(facts));key=self.delta_ids.get(facts)
        if key is not None:return key
        # Canonical word objects are exact byte equality, across types
        # safe since predicates retain actual typed signatures.
        z=len(facts)+sum(1+len(row)for r in facts for row in r);self.take(z)
        try:
            db=tuple(frozenset(tuple(self._word(w)for w in row)for row in r)for r in facts)
            i=len(self.deltas);self.index(2);self.deltas.append(db);self.delta_ids[db]=i
            return i
        except BaseException:self.release(z);raise
    def append(self,a,facts):
        i=self.delta(facts)
        if i is None:return a
        k=(INSERT,a,i);b=self.node_ids.get(k)
        if b is not None:return b
        return self._node(k,self.masses[a])
    def close(self):
        if self.owned:
            for k in ("nodes","masses","node_ids","deltas","delta_ids","words"):
                q=getattr(self,k,None)
                if q is not None:q.clear()
            self.L.release(self.owned);self.owned=0
    def seal(self,root,P,source_token,binding,grammar,build_receipt,compact=True):
        """Freeze complete terminal-reachable DAG. No partial result.
        Retain optional compact route only if actual remap scratch fits.
        Original parse nodes outside terminal support never used."""
        L=self.L
        # Construction indices can now be released before reachability.
        self.node_ids.clear();self.delta_ids.clear();self.words.clear()
        self.release(self.index_cells);self.index_cells=0
        n=len(self.nodes);old_d=len(self.deltas);self.take(4*n)
        try:
            seen=bytearray(n);stack=[root]
            while stack:
                i=stack.pop();L.charge()
                if seen[i]:continue
                seen[i]=1;tag,a,b=self.nodes[i]
                if tag in(SCALE,INSERT):stack.append(a)
                elif tag==SUM:stack.extend((a,b))
            active=tuple(i for i,x in enumerate(seen)if x)
        finally:self.release(4*n)
        k=len(active);self.take(2*k);ids={self.nodes[i][2]for i in active if self.nodes[i][0]==INSERT};
        # Actual remap geometry. Node/delta/mass entries retain only
        # references; source bytes are already interned.
        remap=5*k+3*len(ids)+1
        if compact and(k<n or len(ids)<len(self.deltas))and self.used+remap<=self.cap:
            self.take(remap)
            try:
                I={v:i for i,v in enumerate(active)};J={v:i for i,v in enumerate(sorted(ids))}
                def node(i):
                    tag,a,b=self.nodes[i]
                    if tag==UNIT:return tag,0,0
                    if tag==SCALE:return tag,I[a],b
                    if tag==SUM:return tag,I[a],I[b]
                    if tag==INSERT:return tag,I[a],J[b]
                    raise AssertionError("actual forest node")
                L.charge(k+len(ids));N=tuple(node(i)for i in active);M=tuple(self.masses[i]for i in active)
                D=tuple(self.deltas[i]for i in sorted(ids));r=I[root];C=tuple(range(k))
            finally:self.release(remap)
        else:
            z=2*n+len(self.deltas)+len(active);self.take(z)
            try:N=tuple(self.nodes);M=tuple(self.masses);D=tuple(self.deltas);r=root;C=active
            finally:self.release(z)
        # Count physical logical payload of the retained immutable graph,
        # conservatively counting every directed pair independently.
        # Actual raw bytes retained once per canonical word.
        raw=set();cells=len(C)+len(D)
        self.take(sum(len(row)for db in D for R in db for row in R))
        raw_hold=sum(len(row)for db in D for R in db for row in R)
        try:
            for db in D:
                cells+=len(db)+sum(1+len(row)for R in db for row in R)
                for R in db:
                    for row in R:raw.update(row)
            cells+=sum(1+len(w)for w in raw)
        finally:self.release(raw_hold)
        cells+=sum(4+pair_cells(p)+(pair_cells(b)if tag==SCALE else 0)for(tag,a,b),p in zip(N,M))
        cells+=len(binding)+len(grammar)+4
        if cells>self.cap:raise Refused("retained complete factorized forest geometry")
        L.charge(len(N)+len(D)+len(binding)+len(grammar));self.nodes.clear();self.masses.clear();self.deltas.clear()
        L.release(self.owned-cells);self.owned=0
        receipt=dict(**build_receipt,arena_peak_named_cells=self.peak,arena_allocated_nodes=n,
                     terminal_reachable_nodes=k,retained_nodes=len(N),retained_transactions=len(D),
                     retained_named_cells=cells,compact_retained=(len(N)==k and len(D)==len(ids) and (k<n or len(ids)<old_d)))
        try:return Forest(N,M,D,r,C,P,self.A,source_token,binding,grammar,cells,receipt)
        except BaseException:L.release(cells);raise

class ForestCarrier:
    """Sparse CONTROL posterior -> positive fact-measure expression.
    Pending raw slots, shared random choice IDs, exact ordinal/position
    remain in actual State with EMPTY facts. Actual rule program draw
    independent of every input effect, hence marginalized once here."""
    def __init__(self,A,P,R,fields):
        self.A=A;self.L=A.L;self.P=P;self.R=R;self.empty=tuple(frozenset()for x in P.sigs)
        self.future=[]
        for i in range(len(fields)):
            js={s["j"]for s in fields[i+1:]};self.future.append(frozenset(k for j,t,k in P.routes if j in js))
        self.max_controls=0;self.control_rows=0;self.merges=0;self.maps=0
    def zero(self):return Mass((),0)
    def alive(self,V):return bool(V.rows)
    def cells(self,V):return V.cells
    def initial(self):
        s=State(self.empty,(),0);return Mass(((s,0),),s.cells+2)
    def _collect(self,rows,inputs=0):
        L=self.L;D={};n=0;L.take(inputs)
        try:
            for s,i in rows:
                L.charge();self.control_rows+=1
                if s in D:D[s]=self.R.sum(D[s],i);self.merges+=1
                else:
                    z=s.cells+2;L.take(z);n+=z;D[s]=i
            self.max_controls=max(self.max_controls,len(D));return Mass(tuple(D.items()),n)
        finally:
            if callable(getattr(rows,"close",None)):rows.close()
            L.release(inputs+n)
    def merge(self,V,U):
        if not V.rows:return U
        if not U.rows:return V
        return self._collect(chain(V.rows,U.rows),V.cells+U.cells)
    def scale(self,V,p):
        if not V.rows or not p[1]:return self.zero()
        if p==self.A.one:return V
        return self._collect(((s,self.R.scale(i,p))for s,i in V.rows),V.cells)
    def step(self,V,e):
        def rows():
            for s,i in V.rows:
                if any(s.facts):raise AssertionError("actual empty-control DB")
                T=self.P.transitions(s,e,self.L);z=F(0)
                try:
                    for q,p in T:
                        if p<=0:raise ValueError("actual positive operation transition")
                        z+=p;v=self.R.append(i,q.facts)
                        if v!=i:self.maps+=1
                        v=self.R.scale(v,self.A.number(p))
                        # Actual Program transitions stores selected
                        # shared action alternative in q.choices.
                        yield State(self.empty,q.choices,0,q.ordinal,q.pending),v
                    if z!=1:raise ValueError("actual proper operation row")
                finally:
                    if callable(getattr(T,"close",None)):T.close()
        return self._collect(rows(),V.cells)
    def boundary(self,V,i):
        # Only operation IDs possible in later actual fields. Every
        # raw key of remaining IDs retained (no unsafe value quotient).
        keep=self.future[i]
        def rows():
            for q,v in V.rows:
                if q.pending is not None:raise ValueError("actual complete field control")
                s=State(self.empty,tuple((k,x)for k,x in q.choices if k[0]in keep),0,q.ordinal)
                yield s,v
        return self._collect(rows(),V.cells)
    def finish(self,V):
        if not V.rows:raise Refused("actual positive input forest absent")
        root=None
        for s,i in V.rows:
            if s.pending is not None:raise ValueError("actual terminal incomplete control")
            root=i if root is None else self.R.sum(root,i)
        if self.R.masses[root][0]<=0:raise Refused("actual positive input marginal unresolved")
        return root
    def receipt(self):return dict(control_rows=self.control_rows,control_merges=self.merges,max_controls_per_vector=self.max_controls,insert_map_uses=self.maps)

def build(A,P,fields,*,dag_cells,source_token,transform=None,lexical=None,finite=None,canonical_old=True,compact=True):
    """Exact symbolic full fact posterior. No answer or selected query.
    Caller owns immutable actual public input/old provider/transform
    provenance (source_token, not a hidden label). Same parser, actual
    input law and full operation effects. Unsupported arbitrary deletes
    use original direct RMP episode; never approximate them by union."""
    if source_token is None:raise ValueError("actual immutable source/parse/transform token required")
    if not insert_only(P):raise Refused("factorized insert carrier requires actual insert-only RMP; exact direct fallback")
    FIELDS=field_bind(P,fields,canonical_old);binding=P.fact_wire();grammar=P.G.wire();R=Arena(A,dag_cells)
    try:
        R.take(len(binding)+len(grammar)+4);A.L.charge(len(binding)+len(grammar))
        C=ForestCarrier(A,P,R,FIELDS);D=classifier(P,transform,lexical,finite)
        old=canonical_baseline(P.G,D,positions=P.positions)if canonical_old else None
        def need(j,t,s):return bool(P.demand.get((j,t),(tuple(frozenset()for _ in P.G.templates[t].namespaces),False))[0][s]&POSITION)
        V=C.initial()
        for i,spec in enumerate(FIELDS):
            V=lift_field(A,K=None,initial=V,carrier=C,classifier=D,positions=P.positions,baseline_events=old,span_required=need,**spec)
            V=C.boundary(V,i)
        root=C.finish(V);return R.seal(root,P,source_token,binding,grammar,C.receipt(),compact=compact)
    except BaseException:R.close();raise

@dataclass
class Distribution:
    """Retained directed output rows; caller owns .close() lifetime."""
    A:object
    rows:tuple
    cells:int
    mass:tuple
    closed:bool=False
    def close(self):
        if not self.closed:
            self.closed=True;self.A.L.release(self.cells);self.cells=0;self.rows=()
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
    def posterior(self):
        """Stream normalized rows; caller explicitly owns any retention."""
        if self.closed:raise RuntimeError("closed distribution")
        if self.mass[0]<=0:raise Refused("actual positive forest normalizer")
        A=self.A
        for s,x in self.rows:
            a,b=A.div(x,self.mass);yield s,(a,min(b,A.one[1]))

class Forest:
    """Actual immutable terminal DAG. Only execution packet, not CP.
    Node IDs and delta IDs are actual exact references. Stored generated
    probability endpoints can be consumed by a different arithmetic
    precision through directed conversion, never fake exact midpoint."""
    def __init__(self,N,M,D,root,active,P,A,token,binding,grammar,cells,receipt):
        self.nodes=N;self.masses=M;self.deltas=D;self.root=root;self.active=active
        self.program=P;self.A=A;self.source_token=token;self.fact_wire=binding;self.grammar_wire=grammar
        self.sigs=tuple(P.sigs);self.choices=tuple(P.choices);self.routes=tuple(P.routes)
        self.mass=M[root];self.cells=cells;self.receipt=receipt;self.closed=False;self.mass_cache_current=True
    def bind(self,P,source_token):
        if self.closed or source_token is not self.source_token or type(P)is not Program or P.fact_wire()!=self.fact_wire or P.G.wire()!=self.grammar_wire:
            raise ValueError("actual same source/write program/grammar binding")
        return self
    def view(self,P,source_token):
        """Exact append-only schema extension for newly invented
        intensional predicates. Original write/grammar semantics fixed;
        extra predicates initially empty and never written by parser."""
        self._check()
        n=len(self.sigs)
        if source_token is not self.source_token or type(P)is not Program or P.G.wire()!=self.grammar_wire or P.sigs[:n]!=self.sigs or len(P.sigs)<n or P.choices!=self.choices or P.routes!=self.routes:
            raise ValueError("actual same write semantics, append-only empty intensional schema")
        if len(P.sigs)==n:
            self.bind(P,source_token)
            return ForestView(self,P,0)
        return ForestView(self,P,len(P.sigs)-n)
    def close(self):
        if not self.closed:
            self.closed=True;self.A.L.release(self.cells);self.nodes=();self.masses=();self.deltas=();self.active=();self.cells=0
            self.fact_wire=b"";self.grammar_wire=b"";self.program=None;self.source_token=None;self.mass=None;self.sigs=();self.choices=();self.routes=()
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
    def _check(self):
        if self.closed:raise RuntimeError("closed actual parse forest")
    def inventory(self,A=None):
        """Union of all terminal-reachable actual insert deltas only.
        Not a jointly realized DB or evidence of cooccurrence. Caller
        owns output row/set references after return; underlying raw
        words are same immutable forest bytes. A may have a fresh
        actual Limits; retained forest cells borrowed for this call."""
        A=self.A if A is None else A;borrow=self._borrow(A);L=A.L;n=0
        try:
            R=[set()for x in self.sigs];seen=set()
            for i in self.active:
                tag,a,b=self.nodes[i];L.charge()
                if tag!=INSERT or b in seen:continue
                L.take(1);n+=1;seen.add(b)
                for p,S in enumerate(self.deltas[b]):
                    for row in S:
                        L.charge(1+len(row))
                        if row not in R[p]:z=1+len(row)+sum(map(len,row));L.take(z);n+=z;R[p].add(row)
            return tuple(frozenset(r)for r in R)
        finally:L.release(n+borrow)
    def _borrow(self,A):
        self._check()
        n=0 if A.L is self.A.L else self.cells
        A.L.take(n);return n
    def _p(self,A,p):return p if A is self.A else A.bound(*p)
    def contract(self,A,seed,advance,finish=None,*,state_cells,finish_cells=None):
        """Exact forward pushforward to any supplied immutable typed
        insertion congruence. Caller certifies advance/finish semantics.
        Distinct dependencies retained; no independence assumed. Each
        internal distribution released after its actual last DAG use.
        Full DB union is exact general fallback. No partial result."""
        n=self._borrow(A);L=A.L;D={};held=0;extra=0;refs=Counter()
        def collect(rows,size):
            X={};m=0
            try:
                for s,p in rows:
                    L.charge()
                    if not p[1]:continue
                    if s in X:
                        old=X[s];v=A.add(old,p);d=pair_cells(v)-pair_cells(old)
                        if d>0:L.take(d);m+=d
                        X[s]=v
                        if d<0:L.release(-d);m+=d
                    else:
                        k=size(s)+2+pair_cells(p);L.take(k);m+=k;X[s]=p
                return X,m
            except BaseException:L.release(m);raise
        try:
            z=3*len(self.active);L.take(z);extra=z
            for i in self.active:
                tag,a,b=self.nodes[i]
                if tag in(SCALE,INSERT):refs[a]+=1
                elif tag==SUM:refs[a]+=1;refs[b]+=1
            refs[self.root]+=1
            for i in self.active:
                tag,a,b=self.nodes[i];L.charge()
                if tag==UNIT:rows=((seed,A.one),);children=()
                elif tag==SCALE:
                    p=self._p(A,b);rows=((s,A.mul(x,p))for s,x in D[a][0].items());children=(a,)
                elif tag==INSERT:
                    rows=((advance(s,self.deltas[b]),x)for s,x in D[a][0].items());children=(a,)
                elif tag==SUM:
                    rows=chain(D[a][0].items(),D[b][0].items());children=(a,b)
                else:raise ValueError("actual forest node")
                E,m=collect(rows,state_cells);held+=m;D[i]=(E,m)
                for j in children:
                    refs[j]-=1
                    if not refs[j]:
                        X,k=D.pop(j);L.release(k);held-=k
            X,k=D.pop(self.root);held-=k
            try:
                if D:raise AssertionError("actual forest last-use accounting")
                if finish is not None:
                    Y,m=collect(((finish(s),p)for s,p in X.items()),state_cells if finish_cells is None else finish_cells)
                    L.release(k);X=Y;k=m
                z=A.sum(X.values())
                if z[0]<=0:raise Refused("actual positive contracted forest")
                # Common actual input marginal must be enclosed by both
                # factorizations; retain intersection, not endpoint guess.
                a,b=self._p(A,self.mass);z=max(a,z[0]),min(b,z[1])
                if z[0]>z[1]:raise ArithmeticError("disjoint true input mass certificates")
                L.take(len(X))
                try:rows=tuple(X.items())
                finally:L.release(len(X))
                out=Distribution(A,rows,k,z);k=0;return out
            finally:L.release(k)
        finally:
            L.release(held+extra+n)
    def full(self,A=None):
        """Exact complete DB distribution (possibly exponential).
        Explicit resource refusal; no query projection implicit."""
        A=self.A if A is None else A;L=A.L;seed=tuple(frozenset()for x in self.program.sigs)
        def append(x,y):
            z=fact_cells(x)+fact_cells(y);L.charge(z);L.take(z)
            try:return tuple(a|b for a,b in zip(x,y))
            finally:L.release(z)
        return self.contract(A,seed,append,state_cells=fact_cells)
    def expect(self,A,seed,prepend,terminal,*,state_cells,absorbing=None):
        """Exact backward scalar contraction on any supplied observable
        suffix residual: E[f(DB ∪ suffix)]. Iterative memo, no recursion
        over potentially long raw forests. All weights nonnegative.
        terminal(suffix) actual directed likelihood or indicator."""
        n=self._borrow(A);L=A.L;M={};Todo=[];held=0;tmp=0
        def key_cells(k):return state_cells(k[1])+3
        def push(k):
            nonlocal tmp
            a=key_cells(k);L.take(a);tmp+=a;Todo.append((k,None,a))
        root=(self.root,seed)
        try:
            push(root)
            while Todo:
                k,C,c=Todo[-1];i,s=k
                if k in M:Todo.pop();L.release(c);tmp-=c;continue
                tag,a,b=self.nodes[i];L.charge()
                if C is None:
                    v=None if absorbing is None else absorbing(s)
                    if v is not None:
                        # Caller certifies constant on every prefix DB,
                        # not merely equality on currently seen facts.
                        if not 0<=v[0]<=v[1]:raise ValueError("actual nonnegative absorbing likelihood")
                        v=A.mul(self._p(A,self.masses[i]),v)
                    elif tag==UNIT:v=terminal(s)
                    if v is not None:
                        if not 0<=v[0]<=v[1]:raise ValueError("actual nonnegative terminal likelihood")
                        q=key_cells(k)+pair_cells(v);L.take(q);held+=q;M[k]=v;continue
                    if tag==UNIT:raise ValueError("actual terminal likelihood missing")
                    if tag==SCALE:C=((a,s),)
                    elif tag==SUM:C=((a,s),(b,s))
                    elif tag==INSERT:C=((a,prepend(s,self.deltas[b])),)
                    else:raise ValueError("actual forest node")
                    d=sum(key_cells(x)for x in C);L.take(d);tmp+=d;c+=d;Todo[-1]=(k,C,c)
                missing=next((x for x in C if x not in M),None)
                if missing is not None:push(missing);continue
                v=A.mul(M[C[0]],self._p(A,b))if tag==SCALE else A.add(M[C[0]],M[C[1]])if tag==SUM else M[C[0]]
                q=key_cells(k)+pair_cells(v);L.take(q);held+=q;M[k]=v
            z=M[root]
            return z
        finally:L.release(held+tmp+n)
    def event(self,atoms,A=None):
        """Exact positive conjunction of arbitrary actual fact atoms,
        no full DB expansion and no product-of-marginals substitution."""
        A=self.A if A is None else A;S=frozenset(atoms)
        if any(type(p)is not int or not 0<=p<len(self.program.sigs)or type(r)is not tuple or len(r)!=len(self.program.sigs[p])or any(type(x)is not bytes for x in r)for p,r in S):raise ValueError("actual typed fact event")
        def prepend(x,d):
            A.L.charge(1+len(x));return frozenset((p,r)for p,r in x if r not in d[p])
        def cells(x):return 1+sum(2+len(r)+sum(map(len,r))for p,r in x)
        q=self.expect(A,S,prepend,lambda x:A.one if not x else A.zero,state_cells=cells,absorbing=lambda x:A.one if not x else None)
        z=A.div(q,self._p(A,self.mass));return z[0],min(z[1],A.one[1])

class DeltasView:
    """Read-only lazy suffix of initially empty intensional relations."""
    def __init__(self,F,n):self.F=F;self.empty=tuple(frozenset()for _ in range(n))
    def __len__(self):return len(self.F.deltas)
    def __getitem__(self,i):
        self.F._check()
        if isinstance(i,slice):return tuple(d+self.empty for d in self.F.deltas[i])
        return self.F.deltas[i]+self.empty
    def __iter__(self):
        self.F._check()
        for d in self.F.deltas:yield d+self.empty

class ForestView:
    """Borrowed actual fact forest under an append-only empty
    intensional schema. No parser rebuild or copy of node graph.
    Owner must remain open; this view does not release owner's arena."""
    def __init__(self,F,P,n):
        self.owner=F;self.program=P;self.deltas=DeltasView(F,n);self.empty=self.deltas.empty
        self.source_token=F.source_token;self.fact_wire=P.fact_wire();self.grammar_wire=F.grammar_wire
    def __getattr__(self,k):
        if k in("A","nodes","masses","root","active","mass","cells","receipt","closed","mass_cache_current"):self.owner._check();return getattr(self.owner,k)
        raise AttributeError(k)
    def _check(self):return self.owner._check()
    def _p(self,A,p):return self.owner._p(A,p)
    def _borrow(self,A):return self.owner._borrow(A)
    def bind(self,P,source_token):
        self.owner._check()
        if type(P)is not Program or source_token is not self.source_token or P.fact_wire()!=self.fact_wire or P.G.wire()!=self.grammar_wire:raise ValueError("actual same extended fact schema")
        return self
    def inventory(self,A=None):return self.owner.inventory(A)+self.empty
    def contract(self,A,seed,advance,finish=None,*,state_cells,finish_cells=None):
        return self.owner.contract(A,seed,lambda s,d:advance(s,d+self.empty),finish,state_cells=state_cells,finish_cells=finish_cells)
    def expect(self,A,seed,prepend,terminal,*,state_cells,absorbing=None):
        return self.owner.expect(A,seed,lambda s,d:prepend(s,d+self.empty),terminal,state_cells=state_cells,absorbing=absorbing)
    def full(self,A=None):
        A=self.A if A is None else A;L=A.L;seed=tuple(frozenset()for s in self.program.sigs)
        def append(x,y):
            z=fact_cells(x)+fact_cells(y);L.charge(z);L.take(z)
            try:return tuple(a|b for a,b in zip(x,y))
            finally:L.release(z)
        return self.contract(A,seed,append,state_cells=fact_cells)
    def event(self,atoms,A=None):
        A=self.A if A is None else A;S=tuple(atoms)
        if any(type(p)is not int or not 0<=p<len(self.program.sigs)or type(r)is not tuple or len(r)!=len(self.program.sigs[p])or any(type(x)is not bytes for x in r)for p,r in S):raise ValueError("actual extended fact event")
        if any(p>=len(self.owner.sigs)for p,r in S):return A.zero
        return self.owner.event(S,A)
    def close(self):
        # Borrow-only; no owned arena. Explicit owner close elsewhere.
        pass

def preflight(A,P,fields,dag_cells):
    """Actual necessary arena header and safe support-geometry proxy.
    Does not estimate latent parse path counts or wall time. No hidden
    threshold: full possible row cardinality upper derives from actual
    field extent and demanded port kinds."""
    from latent_relation_memory import SLOT,KEY,CLASS,START,END,SPAN,LENGTH,ORIGIN,BLOCK,ORDINAL,DELIM
    if type(dag_cells)is not int or dag_cells<0:raise ValueError("actual forest capacity")
    W=P.fact_wire();G=P.G.wire();header=len(W)+len(G)+4+8+pair_cells(A.one)
    M=0;outputs=0
    for spec in fields:
        n=len(spec["w"]);j=spec["j"];span=(n+1)*(n+2)//2
        for field,t,k in P.routes:
            if field!=j:continue
            c=P.choices[k]
            for E,ticket in zip(c.effects,c.tickets):
                if not ticket:continue
                for w in E:
                    # Same capture slot's raw/position ports are joint
                    # functions of one span and binary origin. No
                    # separate independent Cartesian factors for alias.
                    B={p.argument for p in w.ports if p.kind in SLOT};m=1
                    for s in B:
                        K={p.kind for p in w.ports if p.kind in SLOT and p.argument==s}
                        m*=span if K.intersection((KEY,CLASS,START,END,SPAN,LENGTH))else 1
                        if ORIGIN in K:m*=2
                    K={p.kind for p in w.ports}
                    if BLOCK in K:m*=span
                    if ORDINAL in K:m*=n+1
                    if DELIM in K:m*=len(spec["M"].delimiters)+1
                    M+=m;outputs+=1
    return dict(arena_header_named_cells=header,arena_offer=dag_cells,
                arena_available=A.L.cells-A.L.live,write_schema_occurrences=outputs,
                possible_ground_fact_count_upper=M,
                possible_full_database_count_upper_log2=M,
                mandatory_control_floor=State(tuple(frozenset()for _ in P.sigs),(),0).cells+2 if fields else 0,
                admitted=insert_only(P)and dag_cells>=header and dag_cells<=A.L.cells-A.L.live-(State(tuple(frozenset()for _ in P.sigs),(),0).cells+2 if fields else 0)and M>0)

def direct_or_forest(A,P,fields,*,dag_cells,source_token,transform=None,lexical=None,finite=None,canonical_old=True):
    """Representation decision BEFORE actual parse. No writes or
    unsupported/excluded arena geometry uses original exact full facts.
    Once factorized parse starts, resource refusal explicit; no
    unbudgeted repeated full parse."""
    FIELDS=field_bind(P,fields,canonical_old);info=preflight(A,P,FIELDS,dag_cells)
    if info["admitted"]:
        F=build(A,P,FIELDS,dag_cells=dag_cells,source_token=source_token,transform=transform,lexical=lexical,finite=finite,canonical_old=canonical_old)
        F.receipt.update(info);return F
    r=episode(A,P,FIELDS,transform=transform,lexical=lexical,finite=finite,canonical_old=canonical_old,return_facts=True,observe=False)
    r["representation"]={"route":"exact direct",**info};return r

