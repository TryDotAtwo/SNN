"""RHT1: native typed relational factor program on the actual INPUT-ONLY
raw anchor/capture Scheme. No logical predicates or teacher internal
labels. Fact and answer operations learned on arbitrary finite carriers.
Actual equality incidence, one prior per shared map instance, and exact
semiring elimination or bounded-memory assignment fallback.

The normalizer is over actual stopped AnswerRow mixtures. Weighted-world
and existential-support semantics are distinct portable model choices.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from functools import reduce
from math import gcd
from collections import defaultdict
from causal_native_package import u,blob,Reader as Code,finish,index
from broad_categorical_roles import row_tickets
from typed_confidence_bank import LiteralTypes,table_wire,table_read
from raw_typed_grammar import Scheme,VALUE,REL
from raw_typed_answer import Planner,AnswerRow
from predictive_state_operations import Refused,ticks

def extent(A):
    r=1
    for d in A:
        if type(d)is not int or d<1:raise ValueError("actual finite typed axis")
        r*=d
    return r

def integer_rows(p,L=None):
    p=tuple(map(F,p))
    if not p or min(p)<0 or not any(p):raise ValueError("actual nonnegative answer mixture")
    d=1
    for x in p:
        d=d//gcd(d,x.denominator)*x.denominator
        if L is not None:L.checked(F(d))
    return row_tickets(tuple(int(x*d)for x in p))

@dataclass(frozen=True)
class Kernel:
    dims:tuple
    output:int
    default:tuple
    rows:tuple=() # sparse actual typed argument overrides
    def __post_init__(self):
        D=tuple(self.dims);extent(D);d=row_tickets(self.default);A={}
        if type(self.output)is not int or self.output<1 or len(d)!=self.output:raise ValueError("actual proper finite kernel output")
        for k,r in self.rows:
            k=tuple(k);r=row_tickets(r)
            if len(k)!=len(D)or any(type(i)is not int or not 0<=i<n for i,n in zip(k,D))or k in A or len(r)!=self.output:raise ValueError("actual unique finite kernel cell")
            A[k]=r
        object.__setattr__(self,"dims",D);object.__setattr__(self,"default",d)
        R=tuple(sorted((k,r)for k,r in A.items()if r!=d));object.__setattr__(self,"rows",R);object.__setattr__(self,"D",dict(R))
    def row(self,k):
        k=tuple(k)
        if len(k)!=len(self.dims)or any(type(i)is not int or not 0<=i<n for i,n in zip(k,self.dims)):raise ValueError("actual typed finite kernel invocation")
        return self.D.get(k,self.default)
    def wire(self):
        return u(len(self.dims))+b"".join(map(u,self.dims))+u(self.output)+b"".join(map(u,self.default))+blob(table_wire(self.rows,self.dims))
    @classmethod
    def read(cls,w):
        R=Code(w);D=tuple(R.uint()for _ in range(R.uint()));o=R.uint();r=tuple(R.uint()for _ in range(o));A=table_read(Code(R.blob()),D,o)
        X=cls(D,o,r,A);finish(R,X.wire());return X
    def changed(self,changes):
        A=dict(self.rows);A.update(changes);return Kernel(self.dims,self.output,self.default,tuple(A.items()))

@dataclass(frozen=True)
class Aux:
    prior:int # actual nullary kernel ID (map/function instance distribution)
    alias:int=0 # 0 = fresh per actual invocation; positive explicit shared tag
    fields:tuple=() # actual public capture argument projection
    contextual:bool=False # include actual operation context in instance key
    classified:bool=False # use actual learned lexical types rather than bytes
    def __post_init__(self):
        A=tuple(self.fields)
        if any(type(x)is not int or x<0 for x in (self.prior,self.alias,*A))or len(set(A))!=len(A)or type(self.contextual)is not bool or type(self.classified)is not bool:raise ValueError("actual shared random function identity")
        if not self.alias and (A or self.contextual or self.classified):raise ValueError("actual fresh latent instance has no sharing projection")
        object.__setattr__(self,"fields",A)
    def wire(self):return u(self.prior)+u(self.alias)+u(len(self.fields))+b"".join(map(u,self.fields))+bytes((self.contextual,self.classified))
    @classmethod
    def read(cls,R):
        p,a=R.uint(),R.uint();V=tuple(R.uint()for _ in range(R.uint()));x,y=R.raw(2)
        if x>1 or y>1:raise ValueError("actual map sharing flags")
        return cls(p,a,V,bool(x),bool(y))

@dataclass(frozen=True)
class Binding:
    op:int
    ports:tuple # 0 latent capture slot,1 lexical type,2 aux ID,3 constant,4 latent or fixed absent0
    aux:tuple=()
    def __post_init__(self):
        P=tuple(tuple(x)for x in self.ports);A=tuple(self.aux)
        if type(self.op)is not int or self.op<0 or any(len(x)!=2 or type(x[0])is not int or x[0]not in range(5)or type(x[1])is not int or x[1]<0 for x in P)or any(not isinstance(x,Aux)for x in A):raise ValueError("actual typed factor ports")
        if {j for k,j in P if k==2}!=set(range(len(A))):raise ValueError("actual used auxiliary ports")
        object.__setattr__(self,"ports",P);object.__setattr__(self,"aux",A)
    def wire(self):
        return u(self.op)+u(len(self.ports))+b"".join(bytes((k,))+u(j)for k,j in self.ports)+u(len(self.aux))+b"".join(x.wire()for x in self.aux)
    @classmethod
    def read(cls,w):
        R=Code(w);i=R.uint();P=tuple((R.raw(1)[0],R.uint())for _ in range(R.uint()));A=tuple(Aux.read(R)for _ in range(R.uint()));X=cls(i,P,A);finish(R,X.wire());return X

def scope_info(labels,inc,n):
    """Actual local capture slot to ordered distinct latent axis."""
    if n>len(labels):raise ValueError("actual scope cannot exceed capture slots")
    A=[None]*n
    if len(labels)!=len(inc):raise ValueError("actual slot incidence extent")
    for s,i in zip(labels,inc):
        if not 0<=i<=n:raise ValueError("actual finite identity incidence")
        if i:
            if s is None or A[i-1] is not None and A[i-1]!=s:raise ValueError("actual namespace-aligned identity")
            A[i-1]=s
    if any(s is None for s in A):raise ValueError("actual complete local scope")
    return tuple(A),tuple(i-1 if i else None for i in inc)

def fact_info(S,ctx):
    R=Code(ctx)
    if R.raw(1)!=b"F":raise ValueError("actual fact context tag")
    t=R.uint();names=S.G.templates[index(t,len(S.G.templates))].namespaces;n=R.uint()
    inc=tuple(R.uint()for _ in range(n));finish(R,ctx)
    A,P=scope_info(names,inc,max(inc,default=0));return t,A,P

def shape(R):
    n,m=R.uint(),R.uint();A=tuple(R.uint()for _ in range(m))
    if any(i>n for i in A):raise ValueError("actual structural incidence")
    return n,A

def query_info(S,ctx,has):
    R=Code(ctx)
    if R.raw(1)!=b"Q":raise ValueError("actual query context tag")
    T=[];names=[]
    for _ in range(R.uint()):
        i=R.uint();n=R.uint();A=S.G.templates[index(i,len(S.G.templates))].namespaces
        if len(A)!=n:raise ValueError("actual query capture schema")
        T.append(i);names.extend(A)
    n,inc=shape(R);A,P=scope_info(names,inc,n);src=None
    if has:
        n0,B=shape(R)
        if len(B)!=len(P)or any(i and j is None for i,j in zip(B,P)):raise ValueError("actual source/query alias projection")
        src=n0,tuple(i-1 if i else None for i in B)
    finish(R,ctx);return tuple(T),A,P,src

@dataclass(frozen=True)
class Term:
    op:int
    args:tuple # variable >=0; constant -(value+1)
    out:int
    @property
    def scope(self):return tuple(sorted({v for v in (*self.args,self.out)if v>=0}))
    def value(self,x,model,ring):
        def val(i):return -i-1 if i<0 else x[i]
        A=tuple(val(i)for i in self.args);j=val(self.out)
        return ring.cell((self.op,A),model.kernels[self.op].row(A),j)

@dataclass(frozen=True)
class Graph:
    dims:tuple
    terms:tuple
    answer:object # variable ID, or None for actual constant fallback
    fallback:int
    @property
    def records(self):return len(self.dims)+sum(len(t.args)+3 for t in self.terms)

class GraphBuilder:
    """Actual graph IDs reconstructed from Planner's structural incidence.
    No source answer, teacher result or raw field reparse."""
    def __init__(self,M,P,records,W=None):
        if type(records)is not int or records<1:raise ValueError("actual graph record cap")
        self.M=M;self.P=P;self.cap=records;self.W=W;self.D=[];self.labels=[];self.p=[];self.F=[];self.A={};self.serial=0;self.n=0;self.T={i:w for i,s,w in P.P}
    def charge(self,n,k):
        self.n+=n
        if self.n>self.cap:raise Refused("actual relation graph structural records")
        if self.W is not None:self.W.charge(n,self.n,k)
    def var(self,label,d):
        self.charge(3,"actual new relation variable");i=len(self.D);self.D.append(d);self.labels.append(label);self.p.append(i);return i
    def root(self,i):
        while self.p[i]!=i:i=self.p[i]
        return i
    def union(self,a,b):
        a,b=self.root(a),self.root(b)
        if a!=b:
            if self.labels[a]!=self.labels[b]or self.D[a]!=self.D[b]:raise ValueError("actual typed capture alias")
            self.p[max(a,b)]=min(a,b)
    def raw(self,ns):return tuple(self.var(("raw",s),self.M.dim(s))for s in ns)
    def term(self,op,A,out):
        self.charge(len(A)+3,"actual learned operation factor");self.F.append(Term(op,tuple(A),out))
    def bind(self,B,ctx,V,slots,out):
        C=self.M;self.serial+=1;T=tuple(C.values.type(v)for v in V);A=[]
        for j,a in enumerate(B.aux):
            if a.alias:
                X=tuple((T if a.classified else V)[i]for i in a.fields)
                k=(a.alias,a.prior,a.classified,ctx if a.contextual else None,X)
            else:k=(0,self.serial,j)
            if k not in self.A:
                n=C.kernels[a.prior].output;v=self.var(("aux",k),n);self.A[k]=v;self.term(a.prior,(),v)
            A.append(self.A[k])
        P=[]
        for k,i in B.ports:
            v=slots[i]if k==0 else -T[i]-1 if k==1 else A[i]if k==2 else -i-1 if k==3 else slots[i]if slots[i]is not None else -1
            if v is None:raise ValueError("actual absent latent capture port")
            P.append(v)
        self.term(B.op,P,out)
    def build(self):
        M=self.M;P=self.P;S=M.scheme;sig,o,qa=P.terminal;ctx=self.T[o];has=bool(sig[1]and sig[1][0]==REL)
        R=M.read_binding(has,ctx)
        if R is None:return Graph((),(),None,M.default)
        scope={}
        for i,s,o,A,out in P.E:
            ctx0=self.T[o];tag=s[0]
            if tag==0:
                _,ns,p=fact_info(S,ctx0);v=self.raw(ns);V=tuple(self.T[j]for j in A);B=M.fact_binding(ctx0)
                if len(V)!=len(p):raise ValueError("actual fact arguments")
                if B is not None:self.bind(B,ctx0,V,tuple(None if j is None else v[j]for j in p),-2)
                scope[i]=()if S.mode==1 else v
            elif tag==1:
                a,b=(scope[j]for j in A);Q=Code(ctx0)
                if Q.raw(1)!=b"J":raise ValueError("actual join context")
                n,I=shape(Q);finish(Q,ctx0)
                if n!=len(a)or len(I)!=len(b)or len({x for x in I if x})!=sum(bool(x)for x in I):raise ValueError("actual join scope")
                Y=list(a)
                for j,k in enumerate(I):
                    if k:self.union(a[k-1],b[j])
                    else:Y.append(b[j])
                scope[i]=tuple(Y)
            elif tag==2:
                Q=Code(ctx0)
                if Q.raw(1)!=b"P":raise ValueError("actual projection context")
                n,k=Q.uint(),Q.uint();finish(Q,ctx0);a=scope[A[0]]
                if n!=len(a):raise ValueError("actual projected relation scope")
                index(k,n);scope[i]=a[:k]+a[k+1:]
            elif tag==3:
                if A or ctx0!=b"E":raise ValueError("actual empty relation")
                scope[i]=()
            else:raise ValueError("actual relation graph effect")
            self.charge(len(scope[i])+1,"actual structural scope")
        _,ns,p,src=query_info(S,ctx,has);v=self.raw(ns);values=tuple(self.T[j]for j in (qa[1:]if has else qa))
        if len(values)!=len(p):raise ValueError("actual query slots")
        if has:
            a=scope[qa[0]];n,I=src
            if n!=len(a):raise ValueError("actual terminal source scope")
            for j,k in zip(p,I):
                if k is not None:self.union(v[j],a[k])
        answer=self.var(("answer",),len(M.answer_rows));self.bind(R,ctx,values,tuple(None if j is None else v[j]for j in p),answer)
        # Uniform raw-axis priors multiply a graph-wide positive
        # constant. Drop them and unused uniform axes: final
        # normalization, including zero-support fallback, unchanged.
        # Nonuniform shared-map priors ARE explicit actual factors.
        used=sorted({self.root(j)for t in self.F for j in t.scope});J={j:i for i,j in enumerate(used)}
        def canon(j):return J[self.root(j)]if j>=0 else j
        G=Graph(tuple(self.D[j]for j in used),tuple(Term(t.op,tuple(map(canon,t.args)),canon(t.out))for t in self.F),canon(answer),M.default)
        if G.records>self.cap:raise Refused("actual complete canonical relation graph")
        return G

class Numeric:
    def __init__(self,mode,L=None):
        self.mode=mode;self.L=L;self.zero=F(0);self.one=F(1)
    def cell(self,key,row,out):
        q=F(int(row[out]>0))if self.mode else F(row[out],sum(row));return self.L.checked(q)if self.L is not None else q
    def add(self,x,y):
        if self.mode:return F(bool(x or y))
        return x+y if self.L is None else self.L.add(x,y)
    def mul(self,x,y):
        if self.mode:return F(bool(x and y))
        return x*y if self.L is None else self.L.mul(x,y)
    def known_zero(self,x):return not x

class DiagramRing:
    """Actual shared finite cell choices via training Diagram ABI.
    resolve(key, default primitive row) gives actual row semantic root.
    Same key across every occurrence is one discrete parameter choice,
    NOT conflation of per-call random draws."""
    def __init__(self,D,mode,resolve):
        self.D=D;self.mode=mode;self.resolve=resolve;self.zero=D.leaf(F(0));self.one=D.leaf(F(1))
    def cell(self,key,row,out):
        z=self.resolve(key,row);m=self.mode;D=self.D
        def fn(A):
            r=row_tickets(A[0])
            if len(r)!=len(row):raise ValueError("actual proposed row output size")
            return D.leaf(F(int(r[out]>0))if m else F(r[out],sum(r)))
        return D.lift((z,),fn)
    def add(self,x,y):
        D=self.D;m=self.mode
        return D.lift((x,y),lambda a:D.leaf(F(bool(a[0]or a[1]))if m else a[0]+a[1]))
    def mul(self,x,y):
        D=self.D;m=self.mode
        return D.lift((x,y),lambda a:D.leaf(F(bool(a[0]and a[1]))if m else a[0]*a[1]))
    def known_zero(self,x):return x==self.zero

@dataclass(frozen=True)
class Dense:
    scope:tuple
    values:tuple
    def value(self,x,model,ring,dims):
        j=0
        for i in self.scope:j=j*dims[i]+x[i]
        return self.values[j]

def plan(G,W=None):
    D=G.dims;R=[(t.scope,0)for t in G.terms];V=set(range(len(D)))-{G.answer};steps=[];live=peak=work=0
    while V:
        def route(v):
            I=[i for i,(s,n)in enumerate(R)if v in s];B=tuple(sorted(set(j for i in I for j in R[i][0])))
            if not I:raise AssertionError("actual used graph variable")
            return extent(D[j]for j in B)*len(I),extent(D[j]for j in B if j!=v),v,I,B
        if W is not None:W.charge(len(V)*len(R),G.records+len(R),"actual relation elimination order")
        k,n,v,I,B=min(route(v)for v in V);U=tuple(j for j in B if j!=v);q=set(I)
        peak=max(peak,live+n);live=live-sum(R[i][1]for i in I)+n;work+=k
        R=[x for i,x in enumerate(R)if i not in q]+[(U,n)];steps.append(v);V.remove(v)
    work+=D[G.answer]*len(R);peak=max(peak,live+D[G.answer])
    return tuple(steps),work,peak

def infer(M,G,ring,W,records,route="auto"):
    """Same exact law for direct streaming assignment or actual
    induced-cardinality elimination. Named cell/work geometry,
    not measured wall or physical RSS. Refusal is not fallback law."""
    if type(records)is not int or records<1 or route not in("auto","direct","eliminate"):raise ValueError("actual relation inference resources")
    if G.answer is None:return tuple(ring.one if i==G.fallback else ring.zero for i in range(len(M.answer_rows))),"constant"
    D=G.dims;K=D[G.answer];base=G.records+sum(D)+4*len(D)+K
    if base>records:raise Refused("actual relation inference graph/assignment records")
    # Finite exact assignment pools; no enumeration stored.
    def ass(S):return product(*(range(D[i])for i in S))
    def value(t,x):return t.value(x,M,ring,D)if isinstance(t,Dense)else t.value(x,M,ring)
    def weight(T,x):
        z=ring.one
        for t in T:
            z=ring.mul(z,value(t,x))
            if ring.known_zero(z):break
        return z
    def charge(n,r,k):
        if r>records:raise Refused("actual relation inference retained cells")
        if W is not None:W.charge(n,r,k)
    direct_work=extent(D)*len(G.terms)
    if route=="auto":
        planning=len(D)*len(D)*(len(G.terms)+len(D))
        remaining=(W.cap-W.n)if W is not None and hasattr(W,"cap")and hasattr(W,"n")else None
        if planning>direct_work or remaining is not None and planning>remaining:route="direct"
        else:
            A,w,p=plan(G,W);route="eliminate"if base+p<=records and w<=direct_work else"direct"
    elif route=="eliminate":A,w,p=plan(G,W)
    if route=="direct":
        R=[ring.zero]*K;S=tuple(range(len(D)))
        for x in ass(S):
            charge(len(G.terms),base,"actual full assignment fallback")
            j=x[G.answer];R[j]=ring.add(R[j],weight(G.terms,x))
        return tuple(R),"direct"
    if base+p>records:raise Refused("actual complete elimination cell quote")
    T=list(G.terms);x=[0]*len(D);live=0
    for v in A:
        P=tuple(t for t in T if v in t.scope);B=tuple(sorted({j for t in P for j in t.scope}-{v}));H=[];n=extent(D[i]for i in B)
        charge(0,base+live+n,"actual relation bucket output admission")
        for a in ass(B):
            for j,k in zip(B,a):x[j]=k
            z=ring.zero
            for j in range(D[v]):
                x[v]=j;charge(len(P),base+live+n,"actual relation bucket contraction");z=ring.add(z,weight(P,x))
            H.append(z)
        T=[t for t in T if v not in t.scope];live-=sum(len(t.values)for t in P if isinstance(t,Dense));T.append(Dense(B,tuple(H)));live+=n
    R=[]
    for j in range(K):
        x[G.answer]=j;charge(len(T),base+live+K,"actual final normalized answer weights");R.append(weight(T,x))
    return tuple(R),"eliminate"


class Model:
    """Portable complete conditional stopped-answer law. Actual Scheme
    is input-only; literal answer bank learned on TRAIN output strings.
    Runtime resource route does not change semantic model."""
    def __init__(self,scheme,values,dimensions,kernels,facts,readouts,answers,answer_rows,default=0,mode=0):
        if not isinstance(scheme,Scheme)or not isinstance(values,LiteralTypes)or type(mode)is not int or mode not in(0,1):raise ValueError("actual relation model contract")
        self.scheme=scheme;self.values=values;self.mode=mode;D={};names={ns for T in scheme.G.templates for ns in T.namespaces if ns is not None}
        for s,k in dimensions:
            if type(s)is not int or s not in names or s in D or type(k)is not int or k<1:raise ValueError("actual latent namespace dimension")
            D[s]=k
        self.dimensions=tuple(sorted((s,k)for s,k in D.items()if k!=1));self.D=dict(self.dimensions)
        self.kernels=tuple(kernels);self.answers=tuple(answers);self.answer_rows=tuple(answer_rows);self.default=default
        if any(not isinstance(x,Kernel)for x in self.kernels)or not self.answer_rows or any(not isinstance(r,AnswerRow)or any(i>=len(self.answers)for i,v in r.extra)for r in self.answer_rows)or len(set(self.answer_rows))!=len(self.answer_rows)or any(type(w)is not bytes for w in self.answers)or tuple(sorted(set(self.answers)))!=self.answers:raise ValueError("actual shared answer and kernel banks")
        index(default,len(self.answer_rows));F0={};R0={}
        def check(B,ns,p,out):
            if not isinstance(B,Binding):raise ValueError("actual operation binding")
            K=self.kernels[index(B.op,len(self.kernels))]
            if K.output!=out or len(K.dims)!=len(B.ports):raise ValueError("actual relation operation type")
            aux=[]
            for a in B.aux:
                Z=self.kernels[index(a.prior,len(self.kernels))]
                if Z.dims or any(i>=len(p)for i in a.fields):raise ValueError("actual auxiliary prior type/identity")
                aux.append(Z.output)
            for (k,i),d in zip(B.ports,K.dims):
                if k==0:
                    j=p[index(i,len(p))]
                    if j is None or self.dim(ns[j])!=d:raise ValueError("actual capture argument type")
                elif k==1:
                    index(i,len(p))
                    if values.K!=d:raise ValueError("actual lexical classifier port")
                elif k==2:
                    if aux[index(i,len(aux))]!=d:raise ValueError("actual shared random operation port")
                elif k==3:
                    if not 0<=i<d:raise ValueError("actual constant port")
                else:
                    j=p[index(i,len(p))]
                    if j is not None and self.dim(ns[j])!=d:raise ValueError("actual optional latent capture type")
        for ctx,B in facts:
            if type(ctx)is not bytes or ctx in F0:raise ValueError("actual unique fact context")
            _,ns,p=fact_info(scheme,ctx);check(B,ns,p,2);F0[ctx]=B
        for has,ctx,B in readouts:
            if type(has)is not bool or type(ctx)is not bytes or (has,ctx)in R0:raise ValueError("actual unique query context")
            _,ns,p,_=query_info(scheme,ctx,has);check(B,ns,p,len(self.answer_rows));R0[has,ctx]=B
        self.F=F0;self.R=R0;self.facts=tuple(sorted(F0.items()));self.readouts=tuple((h,c,b)for (h,c),b in sorted(R0.items()))
    def dim(self,ns):return self.D.get(ns,1)
    def fact_binding(self,ctx):return self.F.get(ctx)
    def read_binding(self,has,ctx):return self.R.get((has,ctx))
    def wire(self):
        D=self.dimensions;K=self.kernels;A=self.answers;R=self.answer_rows
        z=b"RHT1"+blob(self.scheme.wire())+blob(self.values.wire())+bytes((self.mode,))
        z+=u(len(D))+b"".join(u(s)+u(k)for s,k in D)+u(len(K))+b"".join(blob(k.wire())for k in K)
        z+=u(len(A))+b"".join(blob(a)for a in A)+u(len(R))+b"".join(blob(r.wire())for r in R)+u(self.default)
        z+=u(len(self.facts))+b"".join(blob(c)+blob(b.wire())for c,b in self.facts)
        return z+u(len(self.readouts))+b"".join(bytes((h,))+blob(c)+blob(b.wire())for h,c,b in self.readouts)
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b"RHT1":raise ValueError("actual portable relation model")
        S=Scheme.read(R.blob());V=LiteralTypes.read(R.blob());m=R.raw(1)[0];D=tuple((R.uint(),R.uint())for _ in range(R.uint()))
        K=tuple(Kernel.read(R.blob())for _ in range(R.uint()));A=tuple(R.blob()for _ in range(R.uint()));B=tuple(AnswerRow.read(R.blob())for _ in range(R.uint()));d=R.uint()
        F0=tuple((R.blob(),Binding.read(R.blob()))for _ in range(R.uint()));T=[]
        for _ in range(R.uint()):
            h=R.raw(1)[0]
            if h>1:raise ValueError("actual source-present terminal flag")
            T.append((bool(h),R.blob(),Binding.read(R.blob())))
        X=cls(S,V,D,K,F0,T,A,B,d,m);finish(R,X.wire());return X
    def graph(self,source,query,W,records):
        return GraphBuilder(self,Planner.build(self.scheme,source,query,W),records,W).build()
    def mixture(self,weights,L=None):
        P=tuple(map(F,weights))
        if len(P)!=len(self.answer_rows)or min(P)<0:raise ValueError("actual nonnegative inferred answer weights")
        if not any(P):return self.answer_rows[self.default]
        # No need divide by sum weights: integer ticket gauge cancels.
        A=defaultdict(F);reserve=F(0)
        def mul(a,b):return a*b if L is None else L.mul(a,b)
        def add(a,b):return a+b if L is None else L.add(a,b)
        def div(a,b):return a/b if L is None else L.div(a,b)
        for r,p in zip(self.answer_rows,P):
            if p:
                q=div(p,r.total);reserve=add(reserve,mul(q,r.reserve))
                for i,v in r.extra:A[i]=add(A[i],mul(q,v))
        I=tuple(sorted(A));T=integer_rows((reserve,*(A[i]for i in I)),L)
        return AnswerRow(T[0],tuple((i,v)for i,v in zip(I,T[1:])if v))
    def row(self,source,query,W,records,route="auto",L=None):
        G=self.graph(source,query,W,records);p,_=infer(self,G,Numeric(self.mode,L),W,records,route)
        return self.mixture(p,L)
    def probability(self,source,query,answer,W,records,route="auto",L=None):
        return self.row(source,query,W,records,route,L).prob(self.answers,answer)
    def map(self,source,query,W,records,route="auto",L=None):
        return self.row(source,query,W,records,route,L).map(self.answers)
    def prefix_law(self,source,query,prefix,W,records,route="auto",L=None):
        return self.row(source,query,W,records,route,L).prefix_law(self.answers,prefix)
    def changed(self,cells):
        """Same physical cell replacement at EVERY actual factor use."""
        A=defaultdict(dict)
        for (i,k),r in cells.items():
            K=self.kernels[index(i,len(self.kernels))];K.row(k);A[i][tuple(k)]=r
        return Model(self.scheme,self.values,self.dimensions,tuple(K.changed(A[i])if i in A else K for i,K in enumerate(self.kernels)),self.facts,self.readouts,self.answers,self.answer_rows,self.default,self.mode)
    def no_facts(self):
        """Matched public structural/lexical readout, no fact potentials.
        Uses SAME actual terminal binding/alias and auxiliary semantics.
        Not a claim strongest query-only model; re-fit control separately."""
        return Model(self.scheme,self.values,self.dimensions,self.kernels,(),self.readouts,self.answers,self.answer_rows,self.default,self.mode).compact()
    def compact(self):
        live={b.op for _,b in self.facts}|{b.op for _,_,b in self.readouts}|{a.prior for _,b in self.facts for a in b.aux}|{a.prior for _,_,b in self.readouts for a in b.aux}
        I=tuple(sorted(live));D={i:j for j,i in enumerate(I)}
        def bind(b):return Binding(D[b.op],b.ports,tuple(Aux(D[a.prior],a.alias,a.fields,a.contextual,a.classified)for a in b.aux))
        return Model(self.scheme,self.values,self.dimensions,tuple(self.kernels[i]for i in I),tuple((c,bind(b))for c,b in self.facts),tuple((h,c,bind(b))for h,c,b in self.readouts),self.answers,self.answer_rows,self.default,self.mode)


def birth(scheme,values,dimensions,inputs,answers,answer_rows,default,W,records,*,lexical=True,mode=0):
    """Neutral source-born template operation inventory. Only inputs
    (actual source/query) build bindings; answer dictionary/rows are
    supplied as an output alphabet and proper default law. No hidden
    operation labels. All cells initially neutral, arbitrary joint
    row replacements offered by the owner's exact discrete optimizer.
    Equal slot type interfaces share one actual kernel across equality
    patterns, no duplicated anonymous op by occurrence.
    """
    D=dict(dimensions);K=[];I={};E={};R0={};A=tuple(answer_rows)
    if type(lexical)is not bool or type(records)is not int or records<1:raise ValueError("actual source operation inventory contract")
    def bind(identity,ns,p,fact):
        P=[];S=[]
        for j,i in enumerate(p):
            if i is not None:P.append((0,j));S.append(D.get(ns[i],1))
            if lexical and values.K>1:P.append((1,j));S.append(values.K)
        # Same template structure + actual typed port interface;
        # repeated latent slots preserve aliases at invocation.
        key=(fact,identity,tuple(P),tuple(S));i=I.get(key)
        if i is None:
            i=len(K);I[key]=i;out=2 if fact else len(A)
            neutral=(0,1)if fact else tuple(int(j==default)for j in range(out));K.append(Kernel(tuple(S),out,neutral))
        return Binding(i,tuple(P))
    for source,query in inputs:
        P=Planner.build(scheme,source,query,W);V={i:w for i,s,w in P.P}
        for i,s,o,args,out in P.E:
            if s[0]==0 and V[o]not in E:
                c=V[o];t,ns,p=fact_info(scheme,c);E[c]=bind(t,ns,p,True)
        sig,o,qa=P.terminal;h=bool(sig[1]and sig[1][0]==REL);c=V[o]
        if (h,c)not in R0:
            t,ns,p,_=query_info(scheme,c,h);R0[h,c]=bind(t,ns,p,False)
        n=sum(len(k.dims)+len(k.default)+4 for k in K)+sum(len(c)+2*len(b.ports)+4 for c,b in E.items())+sum(len(c)+2*len(b.ports)+4 for(h,c),b in R0.items())
        if n>records:raise Refused("actual neutral source library records")
        if W is not None:W.charge(len(P.E)+len(P.P),n,"actual input-only relation operation inventory")
    return Model(scheme,values,dimensions,K,tuple(E.items()),tuple((h,c,b)for(h,c),b in R0.items()),answers,A,default,mode)


def symbolic_probability(M,G,D,resolve,answer,W,records,route="auto"):
    """Build actual complete answer likelihood circuit AFTER input-only
    graph. Training owns domains, tied cells and exact all-use search."""
    p,_=infer(M,G,DiagramRing(D,M.mode,resolve),W,records,route)
    return D.lift(tuple(p),lambda a:D.leaf(M.mixture(a).prob(M.answers,answer)))


def verify(M,frames,bits,W,records,old_prob=None,route="auto",L=None):
    """Complete decoded source replay; conditional answer fields only.
    No source answer, hidden proof or length passed to predictor."""
    M=Model.read(M.wire());lo=hi=hits=N=0
    for source,query,answer in frames:
        r=M.row(source,query,W,records,route,L);p=r.prob(M.answers,answer);a,b=ticks(p,bits)
        if old_prob is not None:
            z=old_prob(source,query,answer);l,h=z if isinstance(z,tuple)else(z,z);a-=ticks(F(h),bits)[1];b-=ticks(F(l),bits)[0]
        lo+=a;hi+=b;hits+=r.map(M.answers)==answer;N+=1
        if W is not None:W.charge(1,kind="actual decoded whole stopped-answer likelihood")
    return dict(raw=(lo,hi),hits=hits,N=N,bytes=len(M.wire()))

