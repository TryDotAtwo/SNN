"""Joint affine-cocycle birth on actual typed causal term programs.

A *new* low-bit retained coordinate is updated by a simultaneously
learned physical operation family:
  z_out = b(physical_op, projected_old_input_row)
          XOR sum_j a(physical_op,row,j) z_input_j.
Arbitrary typed input occurrences, including repeats, are real roles;
no invented labels or future symbol. Existing old-state projection
commutes with every kernel and observation for every history.

For deterministic actual source DAG, all affine coefficients can be
unknown together. A canonical ordered BDD of each term's new bit gives
exact equivalence under ALL assignments of the declared family; pair
demand optimization shares these functions. This is more than a fixed
copy lineage or one operation edit. Generic exact point evaluation
needs no BDD. Binary affine family is a proposal, not a bound on other
nonlinear/state architectures. Existing LSP/LKP/LCP physical codec and
full proper sparse table fallback retained; no new wire tag.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from itertools import product
from math import prod
from fractions import Fraction as F
from array import array
from joint_latent_parse import Refused
from latent_rule_provenance import Arena

# Tokens 0,1 are literals; 2+i is an actual shared physical variable.
@dataclass(frozen=True)
class Form:
    bias:int
    terms:tuple # (actual typed input occurrence, coefficient token)
    def __post_init__(self):
        if type(self.bias)is not int or self.bias<0 or type(self.terms)is not tuple or tuple(sorted(self.terms))!=self.terms or len({j for j,a in self.terms})!=len(self.terms)or any(type(j)is not int or j<0 or type(a)is not int or a<1 for j,a in self.terms):raise ValueError("actual affine physical row")
    def point(self,v):
        def x(k):return k if k<2 else v[k-2]
        return x(self.bias),tuple(j for j,a in self.terms if x(a))

@dataclass(frozen=True)
class Row:
    default:Form
    rows:tuple=() # (actual old projected flat input row, Form)
    def __post_init__(self):
        if not isinstance(self.default,Form)or type(self.rows)is not tuple or tuple(sorted(i for i,r in self.rows))!=tuple(i for i,r in self.rows)or len({i for i,r in self.rows})!=len(self.rows)or any(type(i)is not int or i<0 or not isinstance(r,Form)for i,r in self.rows):raise ValueError("actual optional local affine rows")
    def select(self,j):return dict(self.rows).get(j,self.default)

def flat(X,D):
    if len(X)!=len(D):raise ValueError("actual typed input extent")
    n=0
    for x,d in zip(X,D):
        if type(x)is not int or not 0<=x<d:raise ValueError("actual finite typed operand")
        n=n*d+x
    return n

@dataclass(frozen=True)
class Family:
    types:tuple # extended actual base type IDs, sorted
    keys:tuple # arbitrary actual tied declared physical coefficient IDs
    reference:tuple # exact feasible prior assignment, NOT guessed prior
    prior:int # root bit token (if initial type selected)
    ops:tuple # Row or None, aligned actual physical op IDs
    signature:tuple
    def check(self,M):
        if self.signature!=signature(M)or len(self.ops)!=len(M.ops)or not self.types or self.types!=tuple(sorted(set(self.types)))or any(type(i)is not int or not 0<=i<len(M.types)for i in self.types):raise ValueError("actual same finite projected operation/axis bank")
        if len(self.keys)!=len(set(self.keys))or len(self.reference)!=len(self.keys)or any(type(x)is not int or x not in(0,1)for x in self.reference)or type(self.prior)is not int or not 0<=self.prior<len(self.keys)+2 or M.initial not in self.types and self.prior:raise ValueError("actual tied coefficient assignment extent")
        K=set(self.types)
        def form(o,f):
            if f.bias>=len(self.keys)+2 or any(j>=len(o.inputs)or o.inputs[j]not in K or a>=len(self.keys)+2 for j,a in f.terms):raise ValueError("actual affine input role/type/parameter")
        for o,r in zip(M.ops,self.ops):
            if (r is not None)!=(o.output in K):raise ValueError("actual affine output type")
            if r is None:continue
            form(o,r.default)
            D=prod(M.types[t].dim for t in o.inputs)
            for j,f in r.rows:
                if j>=D:raise ValueError("actual projected old input row")
                form(o,f)
        return self
    def assignment(self,v):
        v=tuple(v)
        if len(v)!=len(self.keys)or any(type(x)is not int or x not in(0,1)for x in v):raise ValueError("actual complete coefficient point")
        return v

def signature(M):
    # Numeric old operator law matters for actual projected row
    # provenance; heads may be re-fit, not source input/dispatch.
    return (M.structural(),tuple(t.axes for t in M.types),M.prior,tuple(o.wire()for o in M.ops))

def family(M,types,active_ops,*,row_bias=(),row_transport=(),learn_prior=False):
    """Actual physical coefficient menu. Every active op can choose all
    typed input coefficients jointly. Default copy reference = first
    consumed selected input of SAME output type, else literal zero.
    Exact row overrides optional; their IDs are actual projected input
    rows, not source record IDs. Arbitrary tied sharing possible by
    constructing Family directly; code/pricing is materialized below.
    """
    types=tuple(sorted(set(types)));K=set(types);A=set(active_ops);RB=defaultdict(set);RT=defaultdict(set)
    if not K or not A<=set(range(len(M.ops))):raise ValueError("actual physical affine scope")
    for i,r in row_bias:RB[i].add(r)
    for i,r in row_transport:RT[i].add(r)
    if not (set(RB)|set(RT))<=A:raise ValueError("actual active row coefficient scope")
    keys=[];ref=[];O=[]
    def var(k,b):j=len(keys)+2;keys.append(k);ref.append(b);return j
    prior=var(("prior",),0)if learn_prior and M.initial in K else 0
    for i,o in enumerate(M.ops):
        if o.output not in K:
            if i in RB or i in RT:raise ValueError("actual extended row output")
            O.append(None);continue
        J=tuple(j for j,t in enumerate(o.inputs)if t in K);p=next((j for j in J if o.inputs[j]==o.output),None)
        if i in A:
            f=Form(var((i,-1,"bias"),0),tuple((j,var((i,-1,j),int(j==p)))for j in J))
        else:f=Form(0,()if p is None else ((p,1),))
        Q=[]
        for r in sorted(RB[i]|RT[i]):
            b=var((i,r,"bias"),0)if r in RB[i]else f.bias
            T=tuple((j,var((i,r,j),int(j==p)))for j in J)if r in RT[i]else f.terms
            Q.append((r,Form(b,T)))
        O.append(Row(f,tuple(Q)))
    return Family(types,tuple(keys),tuple(ref),prior,tuple(O),signature(M)).check(M)

def source_family(D,M,I,demands,*,owner_certified=False,all_source=False,local_rows=False,learn_prior=False,records):
    """Input/trajectory-derived physical variables: backward complete
    causal dependency cone of actual source residual contrasts. No
    per-example coefficients. All-source broad variant explicit.
    Local row variables only actually reached old operand rows;
    unvisited histories retain proper shared default affine form.
    Candidate family, not an exclusion of other type/row choices.
    """
    from latent_content_terms import check
    check(D,M)
    if owner_certified is not True or len(I.calls)!=len(D.terms)or len(I.colors)!=len(D.terms)or type(records)is not int or records<1:raise ValueError("actual complete source interpretation")
    H=Arena(D.L);seen=set();Q=[];types=set();ops=set();rows=set();count=0
    try:
        if all_source:
            H.add(len(D.terms));Q=list(range(len(D.terms)))
        else:
            for w,u,v,*_ in demands:
                if w<=0 or not 0<=u<len(D.terms)or not 0<=v<len(D.terms)or D.terms[u].type!=D.terms[v].type or I.colors[u]!=I.colors[v]:raise ValueError("actual same-state opposing term demand")
                H.add(2);Q.extend((u,v));types.add(D.terms[u].type);count+=1
        while Q:
            i=Q.pop();H.drop(1)
            if i in seen:continue
            if len(seen)>=records:raise Refused("actual affine source dependency records")
            H.add(1);seen.add(i);t=D.terms[i];D.W.charge(1+len(t.args),kind="actual joint affine source dependency")
            if t.op<0:
                if learn_prior:types.add(t.type)
                continue
            k,X,y=I.calls[i];o=M.ops[k]
            if t.type!=o.output or tuple(I.colors[j]for j in t.args)!=tuple(X)or I.colors[i]!=y:raise ValueError("actual same complete typed source row")
            types.add(t.type);ops.add(k)
            if local_rows:
                r=flat(X,tuple(M.types[t].dim for t in o.inputs));rows.add((k,r))
            if not all_source:
                H.add(len(t.args));Q.extend(t.args)
        if not types:raise Refused("no actual affine source observation demand")
        P=family(M,types,ops,row_bias=rows,learn_prior=learn_prior)
        return P,dict(cone=len(seen),types=tuple(sorted(types)),ops=len(ops),local_rows=len(rows),variables=len(P.keys),demands=count,
            scope="all tied affine choices on actual declared causal ancestor support; other families unresolved")
    finally:H.close()

class BDD:
    """Canonical reduced ordered binary decision diagram for one exact
    finite coefficient domain. No randomized hash identity. Resource
    refusal invalidates only this optional symbolic route, not the
    proper point model. Node IDs 0,1 are actual Boolean terminals.
    """
    def __init__(self,n,L,records,W=None):
        if type(n)is not int or n<0 or type(records)is not int or records<2:raise ValueError("actual BDD coefficient/node extent")
        self.n=n;self.L=L;self.W=W;self.records=records;self.H=Arena(L);self.nodes=[None,None];self.I={};self.C={};self.valid=True;self.H.add(2)
    def charge(self,k=1):
        self.L.charge(k)
        if self.W is not None:self.W.charge(k,kind="actual shared affine coefficient diagram")
    def top(self,i):return self.n if i<2 else self.nodes[i][0]
    def restrict(self,i,v,b):
        if i<2 or self.nodes[i][0]>v:return i
        a,x,y=self.nodes[i]
        if a!=v:raise ValueError("actual ordered coefficient restriction")
        return y if b else x
    def node(self,i,x,y):
        if x==y:return x
        if not 0<=i<min(self.top(x),self.top(y)):raise ValueError("actual ordered coefficient node")
        k=i,x,y;j=self.I.get(k)
        if j is None:
            if len(self.nodes)>=self.records:raise Refused("actual affine BDD node records")
            self.H.add(4);j=len(self.nodes);self.I[k]=j;self.nodes.append(k)
        return j
    def symbol(self,k):return k if k<2 else self.node(k-2,0,1)
    @staticmethod
    def key(o,x,y):return (o,min(x,y),max(x,y))
    def simple(self,k):
        o,x,y=k
        if o==0: # XOR
            if x==y:return 0
            if x==0:return y
        elif o==1: # AND
            if x==0:return 0
            if x==1 or x==y:return y
        else:raise ValueError("actual Boolean operator")
        return None
    def apply(self,o,x,y):
        if not self.valid:raise Refused("actual affine BDD invalidated")
        r=self.key(o,x,y);H=Arena(self.L)
        try:
            def find(k):
                z=self.simple(k)
                return self.C.get(k)if z is None else z
            z=find(r)
            if z is not None:return z
            H.add(1);S=[r]
            while S:
                self.charge();k=S[-1];z=find(k)
                if z is not None:S.pop();H.drop(1);continue
                o,x,y=k;v=min(self.top(x),self.top(y))
                a=self.key(o,self.restrict(x,v,0),self.restrict(y,v,0));b=self.key(o,self.restrict(x,v,1),self.restrict(y,v,1));p=find(a);q=find(b)
                if p is None:H.add(1);S.append(a);continue
                if q is None:H.add(1);S.append(b);continue
                z=self.node(v,p,q)
                # Cache admission not a semantic condition. The two
                # current dependencies require a retained result; if
                # no room refuse the optional symbolic build.
                if len(self.C)>=self.records:raise Refused("actual affine BDD apply records")
                self.H.add(4);self.C[k]=z;S.pop();H.drop(1)
            return find(r)
        except BaseException:self.valid=False;raise
        finally:H.close()
    def value(self,i,v):
        while i>=2:
            self.charge();j,p,q=self.nodes[i];i=q if v[j]else p
        return i
    def close(self):self.valid=False;self.nodes.clear();self.I.clear();self.C.clear();self.H.close()

def _datum(M,I,i):
    k,X,y=I.calls[i];o=M.ops[k]
    return k,o,flat(X,tuple(M.types[t].dim for t in o.inputs))

def direct(D,M,I,P,v,*,owner_certified=False):
    """General exact all-use point fallback on actual enriched term
    DAG. No symbolic BDD required, no hidden target state labels.
    Caller owns returned vector; actual whole CP must be priced.
    """
    from latent_content_terms import check
    check(D,M)
    if owner_certified is not True or len(I.calls)!=len(D.terms)or len(I.colors)!=len(D.terms):raise ValueError("actual same complete source trajectory receipt")
    P.check(M);v=P.assignment(v);T=set(P.types);Z=[];H=Arena(D.L)
    try:
        H.add(len(D.terms))
        for i,t in enumerate(D.terms):
            D.W.charge(1+len(t.args),kind="actual affine point all-use recurrence")
            if t.type not in T:z=0
            elif t.op<0:z=P.prior if P.prior<2 else v[P.prior-2]
            else:
                k,o,r=_datum(M,I,i);z,J=P.ops[k].select(r).point(v)
                for j in J:z^=Z[t.args[j]]
            Z.append(z)
        return tuple(2*x+b if t.type in T else x for t,x,b in zip(D.terms,I.colors,Z))
    finally:H.close()

@dataclass(frozen=True)
class Linear:
    """Fixed actual transport, unresolved additive tied cells.
    masks use dense bit IDs in `free`; actual coefficient assignment
    reconstructed with `assignment`. Caller-owned output vector.
    """
    family:Family
    fixed:tuple # (original coefficient variable, actual bit)
    free:tuple # original coefficient variable IDs
    constants:tuple
    masks:tuple
    def assignment(self,bits):
        if type(bits)is not int or not 0<=bits<1<<len(self.free):raise ValueError("actual unresolved coefficient mask point")
        A=list(self.family.reference)
        for i,b in self.fixed:A[i]=b
        for j,i in enumerate(self.free):A[i]=(bits>>j)&1
        return tuple(A)

def linear_vectors(D,M,I,P,fixed=(),*,owner_certified=False):
    """Exact affine source vectors when EVERY actual transport cell
    is fixed. Unfixed cells can be shared bias/prior coefficients.
    Fixed transport may be any previously admitted point, not only
    default copy. Algebraic cancellation retains repeated role
    multiplicities. Generic full BDD/point route if not certified.
    """
    from latent_content_terms import check
    check(D,M)
    if owner_certified is not True or len(I.calls)!=len(D.terms)or len(I.colors)!=len(D.terms):raise ValueError("actual immutable source interpretation")
    P.check(M);fixed=tuple(sorted(fixed));Q=dict(fixed)
    if len(Q)!=len(fixed)or any(type(i)is not int or not 0<=i<len(P.keys)or type(b)is not int or b not in(0,1)for i,b in fixed):raise ValueError("actual fixed coefficient cells")
    for r in P.ops:
        if r is None:continue
        for f in (r.default,*(f for j,f in r.rows)):
            if any(a>=2 and a-2 not in Q for j,a in f.terms):raise ValueError("unresolved transport requires nonlinear affine-family BDD")
    U=tuple(i for i in range(len(P.keys))if i not in Q);J={i:j for j,i in enumerate(U)}
    if D.L.bits is not None and len(U)>D.L.bits:raise Refused("actual affine variable mask limb")
    def token(a):
        if a<2:return a,0
        i=a-2
        if i in Q:return Q[i],0
        return 0,1<<J[i]
    H=Arena(D.L);T=set(P.types);C=[];A=[]
    try:
        # Named packed mask words (Python object/header separate AS).
        H.add(len(D.terms)*(2+(len(U)+63)//64)+len(U))
        for i,t in enumerate(D.terms):
            D.W.charge(1+len(t.args),kind="actual fixed-transport affine coefficient vector")
            if t.type not in T:c=m=0
            elif t.op<0:c,m=token(P.prior)
            else:
                k,o,r=_datum(M,I,i);f=P.ops[k].select(r);c,m=token(f.bias)
                for j,a in f.terms:
                    if token(a)[0]:u=t.args[j];c^=C[u];m^=A[u]
            C.append(c);A.append(m)
        return Linear(P,fixed,U,tuple(C),tuple(A))
    finally:H.close()


class Chart:
    """Actual source term function under every declared parameter.
    Same old state + identical canonical BDD root is a necessary
    equality for ALL family interpretations, not merely the fitted
    current point. Granting arbitrary head per such class is a valid
    deterministic raw source likelihood upper before physical fee.
    """
    def __init__(self,D,M,I,P,records,*,owner_certified=False):
        from latent_content_terms import check
        check(D,M)
        if owner_certified is not True or len(I.calls)!=len(D.terms)or len(I.colors)!=len(D.terms):raise ValueError("actual complete fixed source interpretation receipt")
        self.D=D;self.M=M;self.I=I;self.P=P.check(M);self.H=Arena(D.L);self.B=BDD(len(P.keys),D.L,records,D.W);self.roots=[];self.valid=True;T=set(P.types)
        try:
            self.H.add(len(D.terms))
            for i,t in enumerate(D.terms):
                self.B.charge(1+len(t.args))
                if t.type not in T:z=0
                elif t.op<0:z=self.B.symbol(P.prior)
                else:
                    k,o,r=_datum(M,I,i);f=P.ops[k].select(r);z=self.B.symbol(f.bias)
                    for j,a in f.terms:z=self.B.apply(0,z,self.B.apply(1,self.B.symbol(a),self.roots[t.args[j]]))
                self.roots.append(z)
        except BaseException:self.close();raise
    def _ready(self):
        if not self.valid or not self.B.valid:raise Refused("actual affine source chart unavailable")
    def universal_colors(self):
        self._ready();n=len(self.B.nodes);H=Arena(self.D.L)
        try:
            H.add(len(self.roots));self.B.charge(len(self.roots));return tuple(x*n+z for x,z in zip(self.I.colors,self.roots))
        finally:H.close()
    def point(self,v):
        self._ready();v=self.P.assignment(v);T=set(self.P.types);C={};H=Arena(self.D.L)
        try:
            H.add(len(self.roots))
            for q in self.roots:
                self.B.charge()
                if q not in C:H.add(2);C[q]=self.B.value(q,v)
            return tuple(2*x+C[z]if t.type in T else x for t,x,z in zip(self.D.terms,self.I.colors,self.roots))
        finally:H.close()
    def demands(self,D):
        self._ready();Q=defaultdict(lambda:F(0));n=0
        for w,u,v,*_ in D:
            if w<=0 or not 0<=u<len(self.roots)or not 0<=v<len(self.roots)or self.D.terms[u].type!=self.D.terms[v].type or self.I.colors[u]!=self.I.colors[v]:raise ValueError("actual same-state opposing source term demand")
            z=self.B.apply(0,self.roots[u],self.roots[v]);Q[z]+=F(w);n+=1
        return tuple(sorted(Q.items())),n
    def close(self):
        self.valid=False;self.roots.clear();self.B.close();self.H.close()

def optimize_functions(chart,terms,records,*,base=0):
    """Exact maximum signed additive semantic function
    base + sum_w weight * BDD_root_value, arbitrary signed rational
    weights. Full tied program evaluated at every point, not local
    derivatives. Resource refusal returns feasible reference and
    robust sum-of-independent-max upper, never a false optimum.
    """
    if type(records)is not int or records<1:raise ValueError("actual demand optimization record cap")
    chart._ready();B=chart.B;P=chart.P;R=P.reference;H=Arena(B.L);memo={};base=F(base)
    def norm(A):
        Q=defaultdict(lambda:F(0));c=F(0)
        for z,w in A:
            if z==1:c+=w
            elif z!=0:Q[z]+=w
        return c,tuple(sorted((z,w)for z,w in Q.items()if w))
    def sub(K,v,b):
        return norm((B.restrict(z,v,b),w)for z,w in K)
    # Caller-owned immutable finite terms. Aggregate duplicate functions
    # before the upper; signed coefficients can cancel exactly.
    X=tuple((z,F(w))for z,w in terms)
    if any(type(z)is not int or not 0<=z<len(B.nodes)for z,w in X):raise ValueError("actual source Boolean root")
    c,K=norm(X);base+=c;upper=base+sum(max(w,0)for z,w in K);baseline=base+sum(w for z,w in K if B.value(z,R))
    try:
        H.add(1+len(X)+len(K));memo[()]=(F(0),0,());H.add(1)
        # Values (exact additive score, number changed cells, sorted
        # changed variable IDs). Omitted vars use actual reference.
        S=[K];H.add(1+len(K))
        while S:
            B.charge();Q=S[-1]
            if Q in memo:S.pop();H.drop(1+len(Q));continue
            v=min(B.top(z)for z,w in Q)
            a,X0=sub(Q,v,0);b,Y0=sub(Q,v,1)
            if X0 not in memo:H.add(1+len(X0));S.append(X0);continue
            if Y0 not in memo:H.add(1+len(Y0));S.append(Y0);continue
            A=[]
            for x,(c,Z) in enumerate(((a,X0),(b,Y0))):
                p,k,V=memo[Z];edit=int(x!=R[v]);A.append((c+p,k+edit,((v,)+V)if edit else V))
            z=min(A,key=lambda u:(-u[0],u[1],u[2]))
            if len(memo)>=records:raise Refused("actual joint affine objective DP records")
            H.add(1+len(Q)+len(z[2]));memo[Q]=z;S.pop();H.drop(1+len(Q))
        p,k,V=memo[K];x=list(R)
        for j in V:x[j]^=1
        value=base+p;v=tuple(x)
        if base+sum(w for z,w in K if B.value(z,v))!=value:raise ArithmeticError("actual exact joint affine objective optimum")
        return dict(assignment=v,score=value,upper=value,edits=k,variables=len(R),states=len(memo),complete=True,reason=None)
    except Refused as e:
        return dict(assignment=R,score=baseline,upper=upper,edits=0,variables=len(R),states=len(memo),complete=False,reason=str(e))
    finally:H.close()

def optimize(chart,demands,records):
    """Exact maximum simultaneous weighted opposing pair separation.
    This is SOURCE RESIDUAL PRIORITY only, not likelihood/physical fee.
    """
    Q,n=chart.demands(demands);R=optimize_functions(chart,Q,records)
    R["priority"]=R.pop("score");R.update(demands=n,scope="declared affine family weighted simultaneous term distinctions, not likelihood")
    return R

def optimize_scores(chart,rows,records,*,owner_certified=False):
    """Actual fixed-head all-use additive source objective. Rows are
    (actual term id, score when bit0, score when bit1) complete on
    same immutable source/old/reference trajectory and actual fixed
    new head program; caller certifies these actual directed log
    endpoints or exact additive score contributions. Each term's
    old state stays fixed. Optimizing chosen lower endpoints gives
    an actual score lower, not necessarily true exact optimizer;
    optimizing upper endpoints gives all-family fixed-head upper.
    Full physical CP and independent head refit not included here.
    """
    chart._ready()
    if owner_certified is not True:raise ValueError("actual complete fixed-head source score binding")
    H=Arena(chart.D.L);T={};c=F(0)
    try:
        for i,a,b in rows:
            if type(i)is not int or not 0<=i<len(chart.roots):raise ValueError("actual source score term")
            a,b=F(a),F(b);z=chart.roots[i];c+=a
            if z not in T:H.add(2);T[z]=F(0)
            T[z]+=b-a;chart.B.charge()
        R=optimize_functions(chart,T.items(),records,base=c);R.update(scope="exact optimum of supplied complete additive score columns; old projected states and fixed head held fixed")
        return R
    finally:H.close()

def materialize(M,P,v,L,records):
    """Actual portable ordinary LSP1/LKP1/LCP1 model. Expand only once
    after source proposal. Every old input tuple, even unobserved,
    gets a proper row; exact old marginal preserved for stochastic or
    deterministic base kernels. Coordinate cases stay native. Full
    row fallback counts all joint new inputs; refusal not zero law.
    Arbitrary expanded parameter copies are a NEW physical model,
    not claimed tied old parameter identity.
    """
    from latent_stack_language import Model,Type,Tickets,Head,Op
    from latent_model_wrappers import replace_inner
    if M.mode==2:raise Refused("hard MAP need not preserve old state projection")
    if type(records)is not int or records<1:raise ValueError("actual portable affine operation records")
    P.check(M);v=P.assignment(v);K=set(P.types);H=Arena(L);T=tuple(Type(t.axes+(2,))if i in K else t for i,t in enumerate(M.types));O=[];N=[];n=0;stats=Counter()
    def add(k):
        nonlocal n
        if n+k>records:raise Refused("actual portable affine operation table records")
        H.add(k);n+=k
    def oldrow(o,X):
        j=flat(X,tuple(M.types[t].dim for t in o.inputs))
        if o.default is not None:return dict(o.rows).get(j,o.default)
        U=tuple(a for t,x in zip(o.inputs,X)for a in M.types[t].decode(x));z=M.types[o.output].encode(tuple(a//2 if a&1 else U[a//2]for a in o.coords))
        return Tickets(((z,1),))
    def native(o,R):
        if o.default is not None:return None
        remap=[];extra=[];j=0
        for t in o.inputs:
            m=len(M.types[t].axes);remap.extend(range(j,j+m));j+=m
            extra.append(j if t in K else None);j+=int(t in K)
        C=tuple(a if a&1 else 2*remap[a//2]for a in o.coords)
        if R is not None:
            b,J=R.default.point(v)
            if any(f.point(v)!=(b,J)for i,f in R.rows):return None
            if not J:C+=(2*b+1,)
            elif len(J)==1 and not b:C+=(2*extra[J[0]],)
            else:return None
        return Op(o.mode,o.inputs,o.output,None,(),C)
    def sparse_constant(o,R):
        # An old constant-default table and an extra coordinate
        # independent of the newly appended operand bits admit
        # exact sparse old-row expansion. Do not quote Cartesian
        # defaults when no unknown old row differs.
        if o.default is None:return None
        if R is None:
            f=lambda j,r:r;rd=o.default
        else:
            b,J=R.default.point(v)
            if J or any(f.point(v)[1]for j,f in R.rows):return None
            f=lambda j,r:Tickets(tuple((2*x+R.select(j).point(v)[0],w)for x,w in r.terms))
            rd=Tickets(tuple((2*x+b,w)for x,w in o.default.terms))
        Q=dict(o.rows);J=set(Q)
        if R is not None:J.update(j for j,a in R.rows)
        D=tuple(T[t].dim for t in o.inputs);od=tuple(M.types[t].dim for t in o.inputs);A=[];tmp=Arena(L)
        def decode(j):
            X=[]
            for d in reversed(od):j,x=divmod(j,d);X.append(x)
            if j:raise ValueError("actual old row extent")
            return tuple(reversed(X))
        try:
            tmp.add(1+len(J)+sum(2 if t in K else 1 for t in o.inputs));add(1+len(rd.terms))
            for j in sorted(J):
                r=f(j,Q.get(j,o.default))
                if r==rd:continue
                z=1<<sum(t in K for t in o.inputs)
                if z>records-n:raise Refused("actual sparse projected row expansion")
                X=decode(j)
                for Y in product(*(range(2*x,2*x+2)if t in K else(x,)for t,x in zip(o.inputs,X))):
                    L.charge(1+len(Y));add(2+len(r.terms));A.append((flat(Y,D),r))
            return Op(o.mode,o.inputs,o.output,rd,tuple(sorted(A)))
        finally:tmp.close()
    def row(o,R,X,od):
        B=tuple(x//2 if t in K else x for t,x in zip(o.inputs,X));r=oldrow(o,B)
        if R is None:return r
        j=flat(B,od);b,J=R.select(j).point(v)
        for k in J:b^=X[k]&1
        return Tickets(tuple((2*x+b,w)for x,w in r.terms))
    try:
        initial=P.prior if P.prior<2 else v[P.prior-2]
        p=Tickets(tuple((2*x+initial,w)for x,w in M.prior.terms))if M.initial in K else M.prior
        add(len(p.terms)+len(T))
        for i,h in enumerate(M.heads):
            if i not in K:N.append(h);continue
            A=[]
            for j,r in h.rows:
                add(2*(2+len(r.extra)));A.extend(((2*j,r),(2*j+1,r)))
            N.append(Head(h.default,tuple(A)))
        for o,R in zip(M.ops,P.ops):
            z=native(o,R)
            if z is not None:add(1+len(z.coords));O.append(z);stats["coordinate"]+=1;continue
            z=sparse_constant(o,R)
            if z is not None:O.append(z);stats["sparse"]+=1;continue
            D=tuple(T[t].dim for t in o.inputs);od=tuple(M.types[t].dim for t in o.inputs);q=1
            for d in D:
                if d>(records-n)//q:raise Refused("actual complete new joint input row extent")
                q*=d
            J=Arena(L)
            try:
                J.add(sum(D));A=[];C=Counter();B=Counter();total=0
                from causal_native_package import u
                for j,X in enumerate(product(*(range(d)for d in D))):
                    L.charge(1+len(X));r=row(o,R,X,od);add(2+len(r.terms));A.append(r);C[r]+=1;z=len(u(j))+len(r.wire());B[r]+=z;total+=z
                # Actual complete used-default code quote. Unused
                # defaults dominated: a used row removes its own
                # wire+index while replacing the serialized default.
                costs={r:len(r.wire())+len(u(q-c))+total-B[r]for r,c in C.items()};m=min(costs.values());choices=tuple(r for r,c in costs.items()if c==m)
                Z=(Op(o.mode,o.inputs,o.output,r,tuple((j,s)for j,s in enumerate(A)if s!=r))for r in choices)
                z=min(Z,key=lambda a:a.wire());O.append(z);stats["full"]+=1;stats["input_rows"]+=q
            finally:J.close()
        base=Model(M.old,M.bank,M.features,M.reset,M.segment_limit,T,M.initial,p,tuple(N),tuple(O),M.programs,M.rules,M.mode)
        Z=replace_inner(M,base);cp=Z.wire()
        stats.update(named=n,cp_bytes=len(cp))
        return Z,dict(stats,scope="exact full old-stack projection, actual proper complete portable model; source quality not assessed")
    finally:H.close()

