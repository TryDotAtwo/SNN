"""Paid arbitrary-arity point residual-form writer from observed raw bodies.

Each learned template is ordered literal gaps with nonempty arbitrary
raw identity holes, each hole typed content-role signature. Exact
complete unique parse DP (count saturated at two). Actual ordered
template bank uses first UNIQUE compatible template; no/ambiguous
templates fall through, whole observed body literal fallback. This is
a declared deterministic observed-state writer, NOT MAP approximation
of any latent SRP path law. First mention may become identity directly,
no lexical repeat dictionary prerequisite or fixed absolute offset.

PointDonor implements same immutable donor path ABI as role/form
engines; arbitrary number holes, actual raw segment retained for
explicit original role branch and exact neutral support birth.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from causal_native_package import Reader,u,blob,finish
from latent_rule_provenance import Arena
from causal_role_form_dag import Arc

def _nat(x):return type(x)is int and x>=0
def _sig(s):
    if type(s)is not tuple or len(s)!=2 or not _nat(s[0])or type(s[1])is not tuple or not s[1]or tuple(sorted(set(s[1])))!=s[1]or any(not _nat(r)for r in s[1]):raise ValueError("actual point content role signature")
    return s
def _sw(s):return u(s[0])+u(len(s[1]))+b"".join(map(u,s[1]))
def _sr(R):return _sig((R.uint(),tuple(R.uint()for _ in range(R.uint()))))

@dataclass(frozen=True)
class Template:
    gaps:tuple # one more than holes, raw literal bytes
    signatures:tuple # ordered arbitrary typed content-role holes
    def __post_init__(self):
        if type(self.gaps)is not tuple or type(self.signatures)is not tuple or len(self.gaps)!=len(self.signatures)+1 or any(type(w)is not bytes for w in self.gaps):raise ValueError("actual complete residual form template")
        for s in self.signatures:_sig(s)
    @property
    def arity(self):return len(self.signatures)
    def wire(self):return u(self.arity)+b"".join(blob(w)for w in self.gaps)+b"".join(_sw(s)for s in self.signatures)
    @classmethod
    def read(cls,R):
        n=R.uint();g=tuple(R.blob()for _ in range(n+1));return cls(g,tuple(_sr(R)for _ in range(n)))
    def parse(self,w,L):
        """Return actual unique ordered (start,end,sig) holes or
        None if no/ambiguous. Resource refusal never means ambiguity."""
        if type(w)is not bytes:raise ValueError("actual observed body")
        n=len(w);r=self.arity
        if not r:return()if w==self.gaps[0]else None
        if not w.startswith(self.gaps[0])or not w.endswith(self.gaps[-1]):return None
        H=Arena(L);D={len(self.gaps[0]):(1,())}
        try:
            H.add(2)
            for j,g in enumerate(self.gaps[1:]):
                G=Arena(L);Q={}
                try:
                    if j==r-1:ends=(n-len(g),)
                    elif not g:ends=tuple(range(n+1))
                    else:
                        V=[];k=w.find(g)
                        while k>=0:
                            L.charge();V.append(k);k=w.find(g,k+1)
                        ends=tuple(V)
                    G.add(1+len(ends))
                    for p,(c,X)in D.items():
                        for q in ends:
                            L.charge()
                            if q<=p or q+len(g)>n:continue
                            t=q+len(g);old=Q.get(t)
                            z=c if old is None else min(2,c+old[0])
                            Y=X+((p,q,self.signatures[j]),)if z==1 else None
                            if old is None:G.add(2+(3*len(Y)if Y is not None else 0))
                            Q[t]=(z,Y)
                    D=Q;H.close();H=G;G=None
                finally:
                    if G is not None:G.close()
                if not D:return None
            c,X=D.get(n,(0,None));return X if c==1 else None
        finally:H.close()

@dataclass(frozen=True)
class PointBank:
    types:int # declared actual anonymous finite content-role label bank
    templates:tuple
    context=0
    def __post_init__(self):
        if not _nat(self.types)or not self.types or type(self.templates)is not tuple or any(not isinstance(t,Template)for t in self.templates)or any(j>=self.types for t in self.templates for s in t.signatures for j in s[1]):raise ValueError("actual paid point role writer")
    def wire(self):return b"PRW1"+u(self.types)+u(len(self.templates))+b"".join(t.wire()for t in self.templates)
    @classmethod
    def read(cls,w):
        R=Reader(w)
        if R.raw(4)!=b"PRW1":raise ValueError("actual point writer")
        M=cls(R.uint(),tuple(Template.read(R)for _ in range(R.uint())));finish(R,M.wire());return M
    def parse(self,w,L):
        for i,t in enumerate(self.templates):
            L.charge();z=t.parse(w,L)
            if z is not None:return i,z
        return None,()

class PointDonor:
    """Exact deterministic one-path prior role/form donor."""
    def __init__(self,P,body,final,delimiter,token,A):
        if not isinstance(P,PointBank)or type(body)is not bytes or type(final)is not bool or type(delimiter)is not int:raise ValueError("actual complete point donor")
        self.A=A;self.body=body;self.final=final;self.delimiter=delimiter;self.token=token;self.H=Arena(A.L);self.valid=False;self.rows=();self.tail=();self.signatures=frozenset();self.marks=False;self.exact=True;self.projected=None;self.literal_roles=True;self.arcs=0
        try:
            self.template,holes=P.parse(body,A.L);D=[];p=0;S=set()
            for a,b,s in holes:
                if a>p:D.append((p,a,None))
                D.append((a,b,s));S.add(s);p=b
            if p<len(body):D.append((p,len(body),None))
            self.H.add(5+len(body)+sum(7+(0 if s is None else len(s[1]))for a,b,s in D));E=[]
            for j,(a,b,s)in enumerate(D):
                A.L.charge();E.append((Arc(j,j+1,a,b,s,A.one,probability=F(1)),))
            self.rows=tuple(E)+((),);self.start=0;self.arcs=len(D);T=[A.one]*(len(D)+1)
            for j in reversed(range(len(D))):T[j]=A.zero if D[j][2]is not None else T[j+1]
            self.tail=tuple(T);self.signatures=frozenset(S);self.valid=True
        except BaseException:self.close();raise
    def segment(self,e):return self.body[e.start:e.end]
    def word(self,D):return (*self.body,*D.term(self.final,self.delimiter))
    @property
    def zero(self):return self.tail[self.start]
    def close(self):self.valid=False;self.rows=();self.tail=();self.signatures=frozenset();self.H.close()
