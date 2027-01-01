"""Portable low-bit public content code and source split acquisition.

Actual observed byte/STOP or pure prebyte Feature values feed a finite
decision DAG. Labels are anonymous physical operator selectors, not
gold semantic classes. General literal/prefix tests are explicit paid
fallback; default source birth uses actual native length/bit/equality
predicates, not arbitrary per-token lookup. Unknown raw histories have
total deterministic code semantics.

Exact first-order tied-cell reward support gain for a partition split;
finite likelihood/code admission still requires actual decoded replay
(or a separately valid global bound). No data/run.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from fractions import Fraction as F
from causal_native_package import u,blob,Reader as CReader,finish,index
from raw_graph_language import STOP
from joint_latent_parse import Refused
from latent_rule_provenance import Arena

def raw(V,y,i):return u(y)if i<0 else V[index(i,len(V))]

@dataclass(frozen=True,order=True)
class Test:
    kind:int # 0 missing;1 length>=n;2/3 bit from start/end;4/5 prefix/suffix;6 raw eq refs;7 literal equal
    ref:int
    args:tuple=()
    def __post_init__(self):
        k=self.kind;A=self.args
        if type(k)is not int or not 0<=k<=7 or type(self.ref)is not int or self.ref< -1 or type(A)is not tuple:raise ValueError("actual public content predicate")
        ok=(k==0 and not A or k==1 and len(A)==1 and type(A[0])is int and A[0]>=0 or k in(2,3)and len(A)==2 and all(type(i)is int and i>=0 for i in A)and A[1]<8 or k in(4,5,7)and len(A)==1 and type(A[0])is bytes or k==6 and len(A)==1 and type(A[0])is int and -1<=A[0]and A[0]!=self.ref)
        if not ok:raise ValueError("actual content predicate arguments")
    def check(self,n):
        if self.ref>=0:index(self.ref,n)
        if self.kind==6 and self.args[0]>=0:index(self.args[0],n)
    def apply(self,V,y,L):
        L.charge();w=raw(V,y,self.ref);k=self.kind;A=self.args
        if k==0:return w is None
        if w is None:return False
        if k==1:return len(w)>=A[0]
        if k in(2,3):
            p,b=A;return p<len(w)and bool(w[p if k==2 else -p-1]>>b&1)
        if k in(4,5,7):
            a=A[0];L.charge(1+len(a))
            return w.startswith(a)if k==4 else w.endswith(a)if k==5 else w==a
        v=raw(V,y,A[0]);L.charge(1+min(len(w),0 if v is None else len(v)));return v is not None and w==v
    def wire(self):
        k=self.kind;A=self.args
        return bytes((k,))+u(self.ref+1)+(b""if k==0 else blob(A[0])if k in(4,5,7)else u(A[0]+1)if k==6 else b"".join(map(u,A)))
    @classmethod
    def read(cls,R):
        k=R.raw(1)[0];i=R.uint()-1
        if k>7:raise ValueError("actual content predicate tag")
        A=()if k==0 else(R.blob(),)if k in(4,5,7)else(R.uint()-1,)if k==6 else tuple(R.uint()for _ in range(2 if k in(2,3)else 1))
        return cls(k,i,A)

@dataclass(frozen=True)
class Node:
    test:Test
    no:int # even leaf 2*c; odd earlier node 2*i+1
    yes:int
    def __post_init__(self):
        if not isinstance(self.test,Test)or any(type(i)is not int or i<0 for i in(self.no,self.yes)):raise ValueError("actual content decision node")
    def wire(self):return self.test.wire()+u(self.no)+u(self.yes)
    @classmethod
    def read(cls,R):return cls(Test.read(R),R.uint(),R.uint())

@dataclass(frozen=True)
class Code:
    nodes:tuple=()
    root:int=0
    def __post_init__(self):
        if type(self.nodes)is not tuple or type(self.root)is not int or self.root<0:raise ValueError("actual finite decision DAG")
        for i,n in enumerate(self.nodes):
            if not isinstance(n,Node)or any(x&1 and x//2>=i for x in(n.no,n.yes)):raise ValueError("actual earlier decision node")
        if self.root&1:index(self.root//2,len(self.nodes))
        # Physical leaf label identity is semantic selector; unused
        # numeric gauge is not a separately learned hidden label.
    @property
    def labels(self):
        S=set();D=set();Q=[self.root]
        while Q:
            x=Q.pop()
            if not x&1:S.add(x//2)
            elif x not in D:
                D.add(x);n=self.nodes[x//2];Q.extend((n.no,n.yes))
        return tuple(sorted(S))
    def check(self,n):
        for x in self.nodes:x.test.check(n)
    def value(self,V,y,L):
        x=self.root
        while x&1:
            L.charge();n=self.nodes[x//2];x=n.yes if n.test.apply(V,y,L)else n.no
        return x//2
    def wire(self):return u(len(self.nodes))+b"".join(n.wire()for n in self.nodes)+u(self.root)
    @classmethod
    def read(cls,R):return cls(tuple(Node.read(R)for _ in range(R.uint())),R.uint())
    def split(self,leaf,test):
        """Actual shared source partition refinement. True branch new
        anonymous selector, false keeps old physical label. Canonical
        hash-cons rebuilt reachable DAG, not per-source-word labels."""
        if leaf not in self.labels or not isinstance(test,Test):raise ValueError("actual reachable code leaf split")
        new=max(self.labels)+1;N=[];D={};memo={}
        def node(t,a,b):
            if a==b:return a
            q=Node(t,a,b);i=D.get(q)
            if i is None:i=len(N);D[q]=i;N.append(q)
            return 2*i+1
        def go(x):
            if x in memo:return memo[x]
            if not x&1:y=node(test,x,2*new)if x//2==leaf else x
            else:
                n=self.nodes[x//2];y=node(n.test,go(n.no),go(n.yes))
            memo[x]=y;return y
        root=go(self.root);return Code(tuple(N),root),new

@dataclass(frozen=True)
class Use:
    context:object # actual tied physical operation/argument row
    features:tuple # actual causal Feature bytes/None
    y:int # actual just-observed raw byte/STOP (transition occurs after)
    rewards:tuple # signed exact scalar or directed (lo,hi), one per proper row output cell
    def __post_init__(self):
        if type(self.features)is not tuple or any(x is not None and type(x)is not bytes for x in self.features)or type(self.y)is not int or not 0<=self.y<=STOP or not self.rewards:raise ValueError("actual marked source operation use")
        Q=[]
        for x in self.rewards:
            a,b=x if isinstance(x,tuple)else(x,x);a,b=F(a),F(b)
            if a>b:raise ValueError("actual directed signed reward")
            Q.append((a,b))
        object.__setattr__(self,"rewards",tuple(Q))

def _plus(A,B):
    if len(A)!=len(B):raise ValueError("actual same physical row output dimension")
    return tuple((a+c,b+d)for (a,b),(c,d)in zip(A,B))

def _max(A):return max(a for a,b in A),max(b for a,b in A)

def support_gain(uses,code,leaf,test,L):
    """For each actual independent tied row group, split summed
    directional objective G into two. max_j G_j is exact support over
    its probability simplex. Improvement of split linear support =
    max G0 + max G1 - max(G0+G1) >=0. Directed signed endpoints.
    Not a finite-step likelihood/quality upper for nonlinear reuse."""
    D={};n=[0,0]
    for e in uses:
        if code.value(e.features,e.y,L)!=leaf:continue
        k=int(test.apply(e.features,e.y,L));n[k]+=1;L.charge(1+len(e.rewards))
        Q=D.setdefault(e.context,[None,None]);Q[k]=e.rewards if Q[k]is None else _plus(Q[k],e.rewards)
    lo=hi=F(0);mixed=0
    for a,b in D.values():
        if a is None or b is None:continue
        x,y,z=_max(a),_max(b),_max(_plus(a,b))
        lo+=max(F(0),x[0]+y[0]-z[1]);hi+=max(F(0),x[1]+y[1]-z[0]);mixed+=1
    return (lo,hi),tuple(n),mixed

def predicates(uses,refs,L,records,*,literal_fallback=False):
    """Source-supported native tests on actual causal argument values.
    No hard-selected byte/mask. Every actual nonconstant length split,
    start/end bit with positive support, availability and pair equality.
    Optional exact raw literal/prefix/suffix fallback fully priced.
    Resource partial explicit; not all possible program exclusion."""
    if type(uses)is not tuple:raise ValueError("actual immutable reusable source use packet")
    R=tuple(sorted(set(refs)))
    if any(type(i)is not int or i< -1 for i in R)or type(records)is not int or records<1:raise ValueError("actual content source predicate budget")
    V={i:set()for i in R};A=Arena(L);out=set();reason=None
    def put(t):
        if t in out:return
        if len(out)>=records:raise Refused("actual source content predicate records")
        A.add(1+len(t.wire()));out.add(t)
    try:
        for e in uses:
            for i in R:
                w=raw(e.features,e.y,i);L.charge()
                if w not in V[i]:A.add(1+(0 if w is None else len(w)));V[i].add(w)
        for i,X in V.items():
            if None in X and len(X)>1:put(Test(0,i))
            Y=tuple(w for w in X if w is not None)
            if not Y:continue
            N=tuple(sorted({len(w)for w in Y}));I=set()
            for n in N:
                if n>N[0]or None in X:put(Test(1,i,(n,)))
            for w in Y:
                for p,a in enumerate(w):
                    L.charge(1+a.bit_count())
                    for b in range(8):
                        if a>>b&1:I.add((2,p,b));I.add((3,len(w)-p-1,b))
                if literal_fallback:
                    put(Test(7,i,(w,)))
                    for p in range(1,len(w)+1):
                        L.charge();put(Test(4,i,(w[:p],)));put(Test(5,i,(w[-p:],)))
            for k,p,b in sorted(I):
                L.charge(len(Y))
                if None in X or any(p>=len(w)or not(w[p if k==2 else -p-1]>>b&1)for w in Y):put(Test(k,i,(p,b)))
        for j,i in enumerate(R):
            for k in R[j+1:]:
                t=Test(6,i,(k,));z=set()
                for e in uses:
                    z.add(t.apply(e.features,e.y,L))
                    if len(z)==2:put(t);break
    except Refused as e:reason=str(e)
    finally:A.close()
    return dict(tests=tuple(sorted(out,key=lambda t:(len(t.wire()),t.wire()))),complete=reason is None,reason=reason)

@dataclass(frozen=True)
class Split:
    test:Test
    code:Code
    new_label:int
    gain:tuple
    exposures:tuple
    mixed_rows:int
    price:int

def offers(uses,code,leaf,tests,L,*,price=None,physical_cap=None):
    """Actual positive first-order code split offers; physical callback
    may price complete coupled CP, not just predicate bytes. No claim
    that deferred/nonpositive first-order split cannot help finitely."""
    if type(uses)is not tuple:raise ValueError("actual immutable reusable marked source use packet")
    O=[];reason=None
    try:
        for t in tests:
            z,n,k=support_gain(uses,code,leaf,t,L)
            if not n[0]or not n[1]:continue
            c,i=code.split(leaf,t);p=len(c.wire())if price is None else price(c,i)
            if type(p)is not int or p<0:raise ValueError("actual physical code price")
            if physical_cap is not None and p>physical_cap:continue
            O.append(Split(t,c,i,z,n,k,p))
    except Refused as e:reason=str(e)
    return dict(offers=tuple(sorted(O,key=lambda a:(-a.gain[0],-a.gain[1],a.price,a.test.wire()))),complete=reason is None,reason=reason)
