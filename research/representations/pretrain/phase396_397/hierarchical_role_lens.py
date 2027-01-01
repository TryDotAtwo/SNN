"""Hierarchical lossless typed role lenses over completed observed bodies.

A role identity is an opaque typed raw address; a lens adds observations
of its constituent typed identities, does not replace that address.
Each operator declares ordered residual templates with strictly lower
operator calls. Parsing chooses the first individually uniquely matching
alternative, with explicit raw fallback (not global alternative uniqueness).
Actual source ancestry/physical port identity and complete raw spans are
retained. No future target, name-based semantic convention, or gold data.

The emission form independently chooses keep-parent vs expand-child at
each actual matched lens. Keep retains the old parent hole and raw value.
The observed semantic role bank ALWAYS gets parent and child identities,
independent of the emission gate. New disjoint child signatures make the
zero-gate extension neutral for old consumers restricted to the exact
old projected semantic/form bank (no new visible global aggregate,
relation, or post effect). Direct original forms
remain unchanged for arbitrary gates when every selected role emits its
original raw segment and has no state-visible effect.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from causal_native_package import Reader,u,blob,finish
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from point_role_writer import PointBank,Template,_sig,_sw,_sr

def nat(x):return type(x)is int and x>=0
def ref(x):return type(x)is int and x>=-1
def refs(R):return tuple(R.uint()-1 for _ in range(R.uint()))
def refwire(X):return u(len(X))+b"".join(u(i+1)for i in X)

@dataclass(frozen=True)
class Alternative:
    template:Template
    calls:tuple # each child hole: -1 leaf or actual prior typed lens
    def __post_init__(self):
        if not isinstance(self.template,Template)or type(self.calls)is not tuple or len(self.calls)!=self.template.arity or any(not ref(i)for i in self.calls):raise ValueError("actual typed child template calls")
    def wire(self):return self.template.wire()+refwire(self.calls)
    @classmethod
    def read(cls,R):return cls(Template.read(R),refs(R))

@dataclass(frozen=True)
class Lens:
    parent:tuple
    alternatives:tuple
    tickets:tuple=(1,0) # keep,expand; matched ONLY
    def __post_init__(self):
        _sig(self.parent)
        if type(self.alternatives)is not tuple or not self.alternatives or any(not isinstance(a,Alternative)for a in self.alternatives)or type(self.tickets)is not tuple or len(self.tickets)!=2 or any(not nat(v)for v in self.tickets)or not sum(self.tickets):raise ValueError("actual finite typed lens")
    @property
    def expand(self):return F(self.tickets[1],sum(self.tickets))
    def wire(self):return _sw(self.parent)+b"".join(map(u,self.tickets))+u(len(self.alternatives))+b"".join(a.wire()for a in self.alternatives)
    @classmethod
    def read(cls,R):
        s=_sr(R);t=tuple(R.uint()for _ in range(2));return cls(s,tuple(Alternative.read(R)for _ in range(R.uint())),t)

@dataclass(frozen=True)
class Hierarchy:
    """Contextual physical code. Root PointBank is already owned by
    caller; no duplicate root grammar. Separate call-site IDs and
    content role signatures. Lens calls strictly decrease operator ID.
    """
    types:int
    lenses:tuple
    roots:tuple # sorted (physical root Template ID,port,lens ID)
    def __post_init__(self):
        if not nat(self.types)or not self.types or type(self.lenses)is not tuple or any(not isinstance(l,Lens)for l in self.lenses)or type(self.roots)is not tuple or tuple(sorted(self.roots))!=self.roots or any(type(t)is not tuple or len(t)!=3 or any(not nat(i)for i in t)for t in self.roots)or len({(t,j)for t,j,k in self.roots})!=len(self.roots):raise ValueError("actual hierarchical typed role program")
        for i,l in enumerate(self.lenses):
            self.check_sig(l.parent)
            for a in l.alternatives:
                for s,j in zip(a.template.signatures,a.calls):
                    self.check_sig(s)
                    if j>=i or j>=0 and self.lenses[j].parent!=s:raise ValueError("actual typed acyclic lens call")
        if any(k>=len(self.lenses)for t,j,k in self.roots):raise ValueError("actual root lens call")
    def check_sig(self,s):
        _sig(s)
        if any(j>=self.types for j in s[1]):raise ValueError("actual declared content-role label")
    @property
    def child_signatures(self):
        return frozenset(s for l in self.lenses for a in l.alternatives for s in a.template.signatures)
    def bind_schema(self,types,schemas,*,neutral=False):
        if not nat(types)or not types or types>self.types or type(schemas)is not tuple or any(type(row)is not tuple for row in schemas):raise ValueError("actual same root role schema")
        for row in schemas:
            for s in row:
                self.check_sig(s)
                if any(j>=types for j in s[1]):raise ValueError("actual root role labels")
        for t,j,k in self.roots:
            if t>=len(schemas)or j>=len(schemas[t])or schemas[t][j]!=self.lenses[k].parent:raise ValueError("actual root template/port lens binding")
        if neutral:
            # Fresh role labels, not merely disjoint observed root
            # signatures: even an old currently unobserved route or
            # policy predicate cannot reference these new labels.
            if any(all(j<types for j in s[1])for s in self.child_signatures)or any(l.tickets[1]for l in self.lenses):raise ValueError("neutral lift requires fresh child role labels and every expansion off")
        return self
    def bind(self,P,*,neutral=False):
        if isinstance(P,PointBank):return self.bind_schema(P.types,tuple(t.signatures for t in P.templates),neutral=neutral)
        if not isinstance(P,RootProvider):raise ValueError("actual decoded root grammar provider")
        return self.bind_schema(P.types,P.schemas,neutral=neutral)
    def wire(self):
        return b"HPR1"+u(self.types)+u(len(self.lenses))+b"".join(l.wire()for l in self.lenses)+u(len(self.roots))+b"".join(u(t)+u(j)+u(k)for t,j,k in self.roots)
    @classmethod
    def read(cls,w,P=None):
        R=Reader(w)
        if R.raw(4)!=b"HPR1":raise ValueError("actual contextual hierarchy")
        n=R.uint();L=tuple(Lens.read(R)for _ in range(R.uint()));M=cls(n,L,tuple((R.uint(),R.uint(),R.uint())for _ in range(R.uint())));finish(R,M.wire())
        if P is not None:M.bind(P)
        return M

class RootProvider:
    """Actual decoded root GRA1 grammar, no duplicate parser or
    learned metadata. Each physical root template/port gets a stable
    content label. Raw namespace is the actual GRA1 namespace; None
    gets a distinct newly allocated opaque sort per untyped port.
    Empty actual captures remain semantic observations.
    """
    def __init__(self,G):
        from raw_typed_grammar import Grammar
        if not isinstance(G,Grammar):raise ValueError("actual decoded raw grammar")
        self.G=G;self.token=G.wire();n=0;S=[];opaque=1+max((j for t in G.templates for j in t.namespaces if j is not None),default=-1)
        for t in G.templates:
            R=[]
            for j in t.namespaces:
                if j is None:j=opaque;opaque+=1
                R.append((j,(n,)));n+=1
            S.append(tuple(R))
        self.types=max(1,n);self.schemas=tuple(S)
    def parse(self,body,L):
        # GRA1 owner parse has its actual minimum block code tie rule;
        # do NOT replace it by HPR's unique-child parse.
        if self.G.wire()!=self.token:raise ValueError("actual unchanged root grammar")
        L.charge(sum(1+len(body)+sum(map(len,t.anchors))for t in self.G.templates))
        i,V=self.G.parse(body);t=self.G.templates[i];p=len(t.anchors[0]);Q=[]
        for v,s,a in zip(V,self.schemas[i],t.anchors[1:]):
            if body[p:p+len(v)]!=v or body[p+len(v):p+len(v)+len(a)]!=a:raise ArithmeticError("actual root capture interval")
            Q.append((p,p+len(v),s));p+=len(v)+len(a)
        if p!=len(body)or t.expand(V)!=body:raise ArithmeticError("actual complete GRA1 root lens")
        return i,tuple(Q)

@dataclass(frozen=True)
class Mention:
    ident:int
    parent:int # -1 root point-template hole
    port:int # ordered actual caller hole port
    start:int
    end:int
    sig:tuple
    lens:int=-1
    alternative:int=-1
    children:tuple=() # actual ordered child mention IDs
    @property
    def expanded(self):return self.alternative>=0

class Forest:
    """One actual complete observed raw body and parsed nested lens
    occurrences. All semantic occurrences are deterministic, including
    parent/child overlap. No stochastic parse independence assumption.
    """
    def __init__(self,P,H,body,L):
        if type(body)is not bytes:raise ValueError("actual complete observed body")
        H.bind(P);self.body=body;self.program=H;self.L=L;self.H=Arena(L);self.valid=False;self.mentions=[];self.top=();self.template=None
        try:
            self.template,holes=P.parse(body,L);calls={(t,j):k for t,j,k in H.roots}
            self.H.add(3+len(body)+3*len(calls));self.top=tuple(self._node(-1,j,a,b,s,calls.get((self.template,j),-1))for j,(a,b,s)in enumerate(holes))
            self.mentions=tuple(self.mentions);self.valid=True
        except RecursionError as e:self.close();raise Refused("actual finite lens call stack")from e
        except BaseException:self.close();raise
    def _node(self,parent,port,a,b,s,k):
        L=self.L;L.charge();i=len(self.mentions);self.H.add(9+len(s[1]));self.mentions.append(None);j=-1;C=()
        if k>=0:
            lens=self.program.lenses[k]
            if lens.parent!=s:raise ValueError("actual typed lens parent")
            # Actual raw parent span already observed in complete body.
            # Temporary materialization is explicitly budgeted.
            T=Arena(L)
            try:
                T.add(b-a);w=self.body[a:b]
                for j0,r in enumerate(lens.alternatives):
                    L.charge();q=r.template.parse(w,L)
                    if q is None:continue
                    j=j0;C=tuple(self._node(i,p,a+x,a+y,t,z)for p,((x,y,t),z)in enumerate(zip(q,r.calls)));break
            finally:T.close()
        self.H.add(len(C));self.mentions[i]=Mention(i,parent,port,a,b,s,k,j,C);return i
    def close(self):self.valid=False;self.mentions=();self.top=();self.H.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def value(self,i):
        if not self.valid or type(i)is not int or not 0<=i<len(self.mentions):raise ValueError("actual live semantic mention")
        m=self.mentions[i];return self.body[m.start:m.end]
    def semantic(self):
        """Complete actual typed mention bag. Returned bytes caller owns."""
        for m in self.mentions:
            self.L.charge();yield m,m.sig,self.value(m.ident)
    def relations(self,*,roots=True):
        """Actual operator occurrence, ordered (parent,children) ports.
        Root constructor has no artificial identity parent. Distinct
        actual occurrence IDs survive repeated equal keys.
        """
        if roots and self.template is not None:
            yield (-1,self.template),tuple((self.mentions[i].sig,self.value(i))for i in self.top)
        for m in self.mentions:
            if m.expanded:
                self.L.charge(1+len(m.children));yield (m.lens,m.alternative),tuple((self.mentions[i].sig,self.value(i))for i in (m.ident,*m.children))

class HierDonor:
    """Same prior normalized form-path ABI as the ordinary point donor,
    with independent optional keep/expand decisions at actual nested
    call sites. Semantic writes are Forest, NOT path marginals.
    """
    def __init__(self,P,H,body,final,delimiter,token,A):
        from causal_role_form_dag import Arc
        if type(final)is not bool or type(delimiter)is not int:raise ValueError("actual complete prior donor")
        self.body=body;self.final=final;self.delimiter=delimiter;self.token=token;self.A=A;self.H=Arena(A.L);self.F=None;self.valid=False;self.rows=();self.tail=();self.signatures=frozenset();self.arcs=0;self.marks=False;self.exact=True;self.projected=None;self.literal_roles=True
        # Backward continuation DAG: child states are built before
        # each predecessor. All raw intervals nonempty, no epsilon.
        # A row contains (dest,start,end,signature,exact probability).
        Q=[]
        try:
            self.F=Forest(P,H,body,A.L);self.template=self.F.template;self.H.add(2+len(body));L=A.L
            if any(self.F.mentions[i].start==self.F.mentions[i].end for i in self.F.top):raise ValueError("form path adapter requires nonempty root captures; semantic Forest supports empty GRA1 captures")
            def row(X):
                X=tuple(X);L.charge(1+len(X))
                for d,a,b,s,p in X:
                    if not 0<=d<len(Q)or not 0<=a<b<=len(body)or p<=0:raise ArithmeticError("actual positive hierarchical form arc")
                if X and sum(x[-1]for x in X)!=1:raise ArithmeticError("actual proper hierarchy form row")
                self.H.add(2+sum(7+(0 if s is None else len(s[1]))+(p.numerator.bit_length()+63)//64+(p.denominator.bit_length()+63)//64 for d,a,b,s,p in X))
                j=len(Q);Q.append(X);return j
            end=row(())
            def silent(a,b,d):
                return row(((d,a,b,None,F(1)),))if a<b else d
            def pieces(a,b,X,d):
                q=b
                for i in reversed(X):
                    m=self.F.mentions[i];d=silent(m.end,q,d);d=hole(i,d);q=m.start
                return silent(a,q,d)
            def hole(i,d):
                m=self.F.mentions[i]
                z=H.lenses[m.lens].expand if m.expanded else F(0)
                if not z:return row(((d,m.start,m.end,m.sig,F(1)),))
                x=pieces(m.start,m.end,m.children,d)
                if x==d:raise ArithmeticError("nonempty child expansion produced empty form")
                if z==1:return x
                # Only first expanded edge pays the gate. Child
                # continuation already proper, no exponential paths.
                return row(((d,m.start,m.end,m.sig,1-z),*((j,a,b,s,p*z)for j,a,b,s,p in Q[x])))
            root=pieces(0,len(body),self.F.top,end)
            # Exact live closure eliminates unused copied first rows.
            V=set();W=[root]
            while W:
                i=W.pop()
                if i in V:continue
                L.charge();V.add(i);W.extend(x[0]for x in Q[i])
            I=tuple(sorted(V,reverse=True));J={j:i for i,j in enumerate(I)};self.H.add(3*len(I));Z=[];S=set();ident=0
            for i in I:
                U=[]
                for d,a,b,s,p in Q[i]:
                    L.charge();U.append(Arc(ident,J[d],a,b,s,A.number(p),probability=p));ident+=1
                    if s is not None:S.add(s)
                Z.append(tuple(U))
            self.rows=tuple(Z);self.start=J[root];self.arcs=ident;self.signatures=frozenset(S);T=[A.zero]*len(Z)
            for i in reversed(range(len(Z))):T[i]=A.one if not Z[i]else A.sum(A.mul(e.mass,T[e.dest])for e in Z[i]if e.sig is None)
            self.tail=tuple(T);self.valid=True
        except RecursionError as e:self.close();raise Refused("actual finite hierarchical form stack")from e
        except BaseException:self.close();raise
    def segment(self,e):return self.body[e.start:e.end]
    def word(self,D):return (*self.body,*D.term(self.final,self.delimiter))
    @property
    def zero(self):return self.tail[self.start]
    def semantic(self):return self.F.semantic()
    def relations(self,**kw):return self.F.relations(**kw)
    def close(self):
        self.valid=False;self.rows=();self.tail=();self.signatures=frozenset()
        if self.F is not None:self.F.close();self.F=None
        self.H.close()

