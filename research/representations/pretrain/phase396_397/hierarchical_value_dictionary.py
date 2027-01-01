"""Joint raw value dictionary using ACTUAL paid learned residual lenses.

Representation-only, no new predictive law. Fixed exact value domain V
is the union of values visible to actual old/root/context/child state
consumers (owner supplies). Canonical IDs sort by (raw length,raw bytes).
Each key may be literal or an existing physical lens constructor
referencing strictly shorter actual keys. Same raw bytes reconstructed,
typed role/namespace/occurrence count tables refer to these IDs unchanged.

For fixed V, all existing HPR templates and this literal/constructor
wire, shortest per-value entries are independent: IDs do not change
with representation, no optional key birth. Exact DP over matching
shorter keys gives cheapest ANY compatible decomposition, including
ambiguous raw parses (storage has explicit child IDs). No semantic
role claim from this representation. Optional budget refusal retains
valid literal entries and explicitly leaves price optimization incomplete.
"""
from dataclasses import dataclass
from causal_native_package import Reader,u,blob,finish
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from hierarchical_role_lens import Hierarchy

def _order(b):return len(b),b
def _best(a,b):return b if a is None or (len(b),b)<(len(a),a)else a

@dataclass(frozen=True)
class Offer:
    lens:int
    alternative:int
    gaps:tuple
    @property
    def header(self):return b"\x01"+u(self.lens)+u(self.alternative)
    @property
    def arity(self):return len(self.gaps)-1
    @property
    def floor(self):return len(self.header)+self.arity

def _offers(H):
    # Equal raw constructors have identical storage decompositions;
    # the cheapest actual physical header dominates for every child tuple.
    D={}
    for i,l in enumerate(H.lenses):
        for j,a in enumerate(l.alternatives):
            q=Offer(i,j,a.template.gaps);r=D.get(q.gaps)
            if r is None or (len(q.header),q.header)<(len(r.header),r.header):D[q.gaps]=q
    return tuple(sorted(D.values(),key=lambda q:(q.floor,q.header)))

class Dictionary:
    """Caller-owned admitted raw values and exact physical entries."""
    def __init__(self,H,L):
        self.program=H;self.L=L;self.H=Arena(L);self.values=();self.entries=();self.valid=False;self.complete=False;self.stats={}
    def close(self):self.valid=False;self.values=();self.entries=();self.H.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def wire(self):
        if not self.valid:raise ValueError("actual live raw dictionary")
        return b"HVD1"+u(len(self.values))+b"".join(self.entries)
    def ids(self):
        if not self.valid:raise ValueError("actual live raw dictionary")
        return {w:i for i,w in enumerate(self.values)}
    @classmethod
    def read(cls,H,L,w):
        if not isinstance(H,Hierarchy):raise ValueError("actual contextual learned lenses")
        R=Reader(w)
        if R.raw(4)!=b"HVD1":raise ValueError("actual joint raw dictionary")
        M=cls(H,L);V=[];E=[]
        try:
            n=R.uint();M.H.add(2*n)
            for i in range(n):
                L.charge();tag=R.raw(1)
                if tag==b"\x00":
                    b=R.blob();M.H.add(len(b));z=tag+blob(b)
                elif tag==b"\x01":
                    k,a=R.uint(),R.uint()
                    if k>=len(H.lenses)or a>=len(H.lenses[k].alternatives):raise ValueError("actual learned constructor ID")
                    T=H.lenses[k].alternatives[a].template;J=tuple(R.uint()for _ in T.signatures)
                    if any(j>=i or not V[j]for j in J):raise ValueError("actual prior nonempty raw child IDs")
                    n0=sum(map(len,T.gaps))+sum(len(V[j])for j in J);M.H.add(n0)
                    if any(len(V[j])>=n0 for j in J):raise ValueError("actual strictly shorter raw child")
                    b=b"".join(g+V[j]for g,j in zip(T.gaps,J))+T.gaps[-1];z=tag+u(k)+u(a)+b"".join(map(u,J))
                else:raise ValueError("actual raw entry tag")
                if V and _order(V[-1])>=_order(b):raise ValueError("actual sorted distinct raw value domain")
                M.H.add(len(z));V.append(b);E.append(z)
            M.values=tuple(V);M.entries=tuple(E);M.valid=True;finish(R,M.wire())
            # Decoder verifies exact actual entries and values. It
            # need not repeat shortest-code SEARCH on an untrusted CP.
            M.stats={"scope":"decoded exact offered joint raw dictionary, no optimality assertion"};return M
        except BaseException:M.close();raise

class MatchIndex:
    """Optional actual raw dictionary trie. Direct all-prior scan is
    exact fallback on named index refusal, not an omitted offer."""
    def __init__(self,V,L):
        self.V=V;self.L=L;self.H=Arena(L);self.T={};self.indexed=True
        try:
            for i,w in enumerate(V):
                if not w:continue
                T=self.T
                for y in w:
                    L.charge()
                    if y not in T:self.H.add(2);T[y]={}
                    T=T[y]
                self.H.add(1);T[-1]=i
        except Refused:self.H.close();self.T={};self.indexed=False
    def close(self):self.T={};self.H.close()
    def matches(self,w,p,i):
        if self.indexed:
            T=self.T
            for k in range(p,len(w)):
                self.L.charge();T=T.get(w[k])
                if T is None:return
                j=T.get(-1)
                if j is not None and j<i and len(self.V[j])<len(w):yield k+1,j
        else:
            for j in range(i):
                v=self.V[j]
                if not v or len(v)>=len(w):continue
                self.L.charge(1+len(v))
                if w.startswith(v,p):yield p+len(v),j

def _constructor(w,i,q,I,L):
    A=q.gaps
    if not w.startswith(A[0])or not w.endswith(A[-1])or sum(map(len,A))+q.arity>len(w):return None
    if not q.arity:return q.header if w==A[0]else None
    H=Arena(L);D={len(A[0]):b""}
    try:
        H.add(2)
        for g in A[1:]:
            T=Arena(L);Q={}
            try:
                for p,z in D.items():
                    for end,j in I.matches(w,p,i):
                        L.charge(1+len(g))
                        if not w.startswith(g,end):continue
                        k=end+len(g);v=z+u(j);a=Q.get(k);b=_best(a,v)
                        if b is a:continue
                        if a is None:T.add(2+len(b))
                        elif len(b)>len(a):T.add(len(b)-len(a))
                        elif len(b)<len(a):T.drop(len(a)-len(b))
                        Q[k]=b
                D=Q;H.close();H=T;T=None
            finally:
                if T is not None:T.close()
            if not D:return None
        z=D.get(len(w));return None if z is None else q.header+z
    finally:H.close()

def build(H,values,L,*,owner_certified=False):
    """Actual fixed-domain dictionary optimizer, literal total fallback.
    Owner must include every raw key observable in the full old+new
    state. No private bytes acquired or inserted by this operation.
    """
    if not isinstance(H,Hierarchy)or owner_certified is not True:raise ValueError("actual same physical hierarchy and complete raw value domain")
    M=Dictionary(H,L);I=None;V=set();E=[];S=Arena(L)
    try:
        for w in values:
            if type(w)is not bytes:raise ValueError("actual raw value")
            L.charge()
            if w not in V:M.H.add(2+len(w));V.add(w)
        M.values=tuple(sorted(V,key=_order));M.H.add(len(V));V.clear()
        # Literal baseline admitted before optional optimization.
        for w in M.values:
            z=b"\x00"+blob(w);M.H.add(len(z));E.append(z)
        baseline=sum(map(len,E));done=0;tested=skipped=0;complete=True
        try:
            O=_offers(H);S.add(sum(6+sum(map(len,q.gaps))for q in O))
            I=MatchIndex(M.values,L)
            for i,w in enumerate(M.values):
                z=E[i]
                for q in O:
                    L.charge()
                    # Constructor tag1 never wins a literal tag0
                    # equal-size tie. Existing constructor ties use
                    # actual header/child wire, so only > floor prune.
                    if q.floor>len(z)or q.floor==len(z)and z[0]==0:
                        skipped+=1;continue
                    tested+=1;b=_constructor(w,i,q,I,L)
                    if b is not None:z=_best(z,b)
                if z is not E[i]:
                    M.H.drop(len(E[i])-len(z));E[i]=z
                done+=1
        except (Refused,RecursionError,MemoryError):complete=False
        M.entries=tuple(E);M.valid=True;M.complete=complete;M.stats={"values":len(E),"complete_values":done,"complete":complete,"tested":tested,"price_pruned":skipped,"literal_entry_bytes":baseline,"selected_entry_bytes":sum(map(len,E)),"constructor_entries":sum(v[0]==1 for v in E),"index":"unavailable" if I is None else "trie"if I.indexed else"direct","scope":"exact minimum within fixed actual value IDs and offered learned raw constructors if complete; not minimum over new key domains/grammars"}
        return M
    except BaseException:M.close();raise
    finally:
        if I is not None:I.close()
        S.close()

