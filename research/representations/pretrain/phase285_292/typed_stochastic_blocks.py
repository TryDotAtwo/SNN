"""Typed consuming positive instruments and exact independent block memory.

Finite actual local type domains, actual proper operation tables incl
alias pattern. Least family of feature spaces closed under all
declared multiaffine pullbacks. A block can use exact moment vector or
positive representative of <=rank actual states; no global hidden
posterior. Closure is for this complete bank, not unseen operations.
This is a generic certified execution component, not a raw parser or
whole PGM language CP. Owner binds actual typed graph states/effects.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import deque,defaultdict
from itertools import product
from hashlib import sha256
from bayesian_marked_forest import Refused,guard,pbytes,u,Read
from latent_rule_provenance import Arena

def _f(v):
    if type(v)is int or isinstance(v,F):return F(v)
    raise ValueError("exact actual rational feature/probability")
def _sum(v,L):
    a=F(0)
    for x in v:L.charge();a+=x;guard(L,a)
    return a
def _product(v,L):
    a=F(1)
    for x in v:L.charge();a*=x;guard(L,a)
    return a
def _size(v,L):
    z=1
    for n in v:
        L.charge();z*=n
        if L.bits is not None and z.bit_length()>L.bits:raise Refused("actual finite type product width")
    return z
def _vc(v):return 2+sum(pbytes((x,x)) if x>=0 else pbytes((-x,-x))for x in v)
def _sr(x):
    x=F(x);return u(2*x.numerator if x>=0 else -2*x.numerator-1)+u(x.denominator)
def _vec(v):return u(len(v))+b"".join(_sr(x)for x in v)

@dataclass(frozen=True)
class Type:
    key:bytes
    size:int # actual finite certified graph/summary state domain IDs
    seeds:tuple=() # actual observable feature vectors, no answer labels
    def __post_init__(self):
        if type(self.key)is not bytes or not self.key or type(self.size)is not int or self.size<1:raise ValueError("actual finite typed state domain")
        T=tuple(tuple(_f(x)for x in v)for v in self.seeds)
        if any(len(v)!=self.size for v in T):raise ValueError("actual feature/domain width")
        object.__setattr__(self,"seeds",T)
@dataclass(frozen=True)
class Operation:
    key:bytes
    ports:tuple # actual declared type IDs, can be repeated
    alias:tuple # restricted growth distinct physical blocks, NOT equal values
    output:int  # one joint retained type (possibly unit)
    symbols:tuple # actual complete emitted finite port IDs (outer raw mapping owner)
    rows:tuple # lex distinct-input state tuple -> ((symbol,out_state,prob),...)
    def __post_init__(self):
        if type(self.key)is not bytes or not self.key or len(self.ports)!=len(self.alias)or type(self.output)is not int or self.output<0:raise ValueError("actual typed operation signature")
        A=[]
        for t,j in zip(self.ports,self.alias):
            if type(t)is not int or t<0 or type(j)is not int or not 0<=j<=len(A):raise ValueError("actual physical alias signature")
            if j==len(A):A.append(t)
            elif A[j]!=t:raise ValueError("same physical block must have same type")
        if not self.symbols or tuple(sorted(set(self.symbols)))!=self.symbols or any(type(y)is not int or y<0 for y in self.symbols):raise ValueError("actual complete emitted port")
        R=[]
        for a in self.rows:
            z=tuple((y,j,_f(p))for y,j,p in a)
            if not z or len({(y,j)for y,j,p in z})!=len(z)or any(type(y)is not int or y not in self.symbols or type(j)is not int or j<0 or p<=0 for y,j,p in z)or sum(p for y,j,p in z)!=1:raise ValueError("actual nonnegative normalized instrument row")
            R.append(tuple(sorted(z)))
        object.__setattr__(self,"rows",tuple(R))
    @property
    def inputs(self):
        R=[]
        for t,j in zip(self.ports,self.alias):
            if j==len(R):R.append(t)
        return tuple(R)

class Space:
    """Actual feature functions + echelon elimination on the finite
    state domain. Original rows remain the physical moment coordinates.
    """
    def __init__(self,n,L):self.n=n;self.L=L;self.B=[];self.E=[];self.held=0
    def close(self):self.L.release(self.held);self.held=0;self.B.clear();self.E.clear()
    def reduce(self,v):
        L=self.L;x=list(map(_f,v));c=[F(0)]*len(self.B)
        if len(x)!=self.n:raise ValueError("actual feature vector")
        for i,(j,w,b)in enumerate(self.E):
            a=x[j]
            if not a:continue
            L.charge(self.n+len(b));x=[u-a*z for u,z in zip(x,w)]
            for k,z in enumerate(b):c[k]+=a*z
            guard(L,*x,*c)
        return tuple(x),tuple(c)
    def coords(self,v):
        x,c=self.reduce(v);return None if any(x)else c
    def add(self,v):
        L=self.L;v=tuple(map(_f,v));x,c=self.reduce(v)
        j=next((j for j,a in enumerate(x)if a),None)
        if j is None:return False
        a=x[j];q=tuple(b/a for b in x);z=tuple(-b/a for b in c)+(1/a,);guard(L,*q,*z)
        n=4+_vc(v)+_vc(q)+_vc(z);L.take(n)
        try:self.B.append(v);self.E.append((j,q,z))
        except BaseException:
            if len(self.B)>len(self.E):self.B.pop()
            L.release(n);raise
        self.held+=n;return True

def _strides(shape,L):
    a=[1]*(len(shape)+1)
    for i in range(len(shape)-1,-1,-1):a[i]=_size((a[i+1],shape[i]),L)
    return tuple(a)

def _slices(v,shape,i,L):
    st=_strides(shape,L);d=shape[i];tail=st[i+1];pre=st[0]//(d*tail)
    for a in range(pre):
        for b in range(tail):
            L.charge(d)
            yield tuple(v[(a*d+j)*tail+b]for j in range(d))

def _pull(op,y,f,L):
    """Actual positive instrument pullback of output feature. Feature
    itself may be signed; proper positivity comes from kernel tables.
    """
    v=[];held=0
    try:
        for row in op.rows:
            z=_sum((p*f[j]for a,j,p in row if a==y),L)
            n=2+_vc((z,));L.take(n);held+=n;v.append(z)
        return tuple(v),held
    except BaseException:L.release(held);raise

@dataclass(frozen=True)
class Tensor:
    shape:tuple
    terms:tuple # actual flat tensor coordinate, exact signed coefficient
    def contract(self,values,L):
        if tuple(map(len,values))!=self.shape:raise ValueError("actual typed input feature dimensions")
        strides=_strides(self.shape,L);z=F(0)
        for i,a in self.terms:
            # lex basis tensor index, no product-world enumeration.
            q=a
            for j,n in enumerate(self.shape):
                q*=values[j][(i//strides[j+1])%n];guard(L,q)
            z+=q;guard(L,z);L.charge()
        return z

def _tensor(v,B,L):
    shape=tuple(s.n for s in B);x=tuple(v);held=0
    if len(x)!=_size(shape,L):raise ValueError("actual product feature tensor")
    try:
        for i,S in enumerate(B):
            st=_strides(shape,L);d=shape[i];tail=st[i+1];pre=st[0]//(d*tail);r=len(S.B)
            n=pre*r*tail;L.take(n);scratch=n
            try:
                Q=[F(0)]*n
                for a in range(pre):
                    for b in range(tail):
                        f=tuple(x[(a*d+j)*tail+b]for j in range(d));c=S.coords(f)
                        if c is None:raise ArithmeticError("actual typed pullback closure not complete")
                        for j,z in enumerate(c):
                            k=(a*r+j)*tail+b;q=_vc((z,));L.take(q);scratch+=q;Q[k]=z
                L.release(held);x=tuple(Q);held=scratch;scratch=0
                shape=shape[:i]+(r,)+shape[i+1:]
            finally:
                if scratch:L.release(scratch)
        T=tuple((i,a)for i,a in enumerate(x)if a)
        return Tensor(shape,T)
    finally:L.release(held)

class Plan:
    """Least exact typed feature spaces for complete actual operation
    bank. Derived finite execution cache; bank token binds actual
    graph-state domain, aliases, readout and proper effect semantics.
    """
    def __init__(self,types,operations,L,bank_token,*,owner_certified=False):
        if not owner_certified or type(bank_token)is not bytes or len(bank_token)!=32:raise ValueError("actual complete finite type/instrument contract")
        self.types=tuple(types);self.ops=tuple(operations);self.L=L;self.token=bank_token;self.held=0;self.closed=False;self.B=();self.C=();self.births=[]
        if not self.types or len({t.key for t in self.types})!=len(self.types)or len({a.key for a in self.ops})!=len(self.ops):raise ValueError("actual distinct typed operation bank")
        B=[];Q=deque();I=defaultdict(list)
        try:
            for i,t in enumerate(self.types):
                if not isinstance(t,Type):raise ValueError("actual state type")
                B.append(Space(t.size,L));self.B=tuple(B)
                self._add(i,(F(1),)*t.size,Q,("constant",))
                for j,f in enumerate(t.seeds):self._add(i,f,Q,("seed",j))
            for i,a in enumerate(self.ops):
                if not isinstance(a,Operation)or a.output>=len(B)or any(t>=len(B)for t in a.inputs):raise ValueError("actual typed proper instrument")
                n=_size(tuple(B[t].n for t in a.inputs),L)
                if len(a.rows)!=n or any(j>=B[a.output].n for R in a.rows for y,j,p in R):raise ValueError("actual exhaustive finite kernel table")
                I[a.output].append(i)
            # Each new output feature handled once for every actual
            # producer and every complete observed symbol. New input
            # slices grow the least closure, independent of basis choice.
            while Q:
                t,k=Q.popleft();f=B[t].B[k]
                for i in I[t]:
                    a=self.ops[i];shape=tuple(B[t].n for t in a.inputs)
                    for y in a.symbols:
                        v,h=_pull(a,y,f,L)
                        try:
                            for j,t in enumerate(a.inputs):
                                for f0 in _slices(v,shape,j,L):self._add(t,f0,Q,("pullback",i,y,k,j))
                        finally:L.release(h)
            C=[]
            for i,a in enumerate(self.ops):
                T=[]
                for y in a.symbols:
                    V=[]
                    for f in B[a.output].B:
                        v,h=_pull(a,y,f,L)
                        try:x=_tensor(v,tuple(B[t]for t in a.inputs),L)
                        finally:L.release(h)
                        n=4+len(x.shape)+sum(2+_vc((z,))for j,z in x.terms);L.take(n);self.held+=n;V.append(x)
                    T.append((y,tuple(V)))
                C.append(tuple(T))
            self.C=tuple(C);self.rank=tuple(len(x.B)for x in self.B)
        except BaseException:self.close();raise
    def _add(self,t,v,Q,why):
        if self.B[t].add(v):
            n=4+len(why);self.L.take(n);self.held+=n
            j=len(self.B[t].B)-1;Q.append((t,j));self.births.append((t,j,why))
    def close(self):
        if not self.closed:
            for a in self.B:a.close()
            self.L.release(self.held);self.held=0;self.closed=True
    def binding(self):
        """Portable moment-coordinate identity; actual kernel bank
        token binds effects, while basis values bind physical moments."""
        if self.closed:raise ValueError("actual live derived plan")
        L=self.L;h=sha256(b"TCB1"+self.token+u(len(self.B)))
        for t,S in zip(self.types,self.B):
            w=u(len(t.key))+t.key+u(t.size)+u(len(S.B));L.charge(len(w));h.update(w)
            for f in S.B:
                w=_vec(f);L.charge(len(w));h.update(w)
        return h.digest()
    def cache_wire(self):
        """Explicit physical execution cache price; original actual bank
        remains separately priced/required. No new learned dictionary."""
        if self.closed:raise ValueError("actual live compiled plan")
        L=self.L;A=Arena(L);parts=[]
        def put(w):L.charge(len(w));A.add(len(w));parts.append(w)
        try:
            put(b"TCF1"+self.token+u(len(self.B)))
            for S in self.B:
                put(u(len(S.B)))
                for f in S.B:put(_vec(f))
            put(u(len(self.C)))
            for a in self.C:
                put(u(len(a)))
                for y,V in a:
                    put(u(y)+u(len(V)))
                    for T in V:
                        put(u(len(T.shape))+b"".join(map(u,T.shape))+u(len(T.terms)))
                        for i,x in T.terms:put(u(i)+_sr(x))
            A.add(A.n)
            return b"".join(parts)
        finally:A.close()
    def means(self,b):
        if self.closed or not 0<=b.type<len(self.B):raise ValueError("actual same block type")
        B=self.B[b.type].B;L=self.L
        if b.rep is None:
            if len(b.values)!=len(B)or b.values[0]!=1:raise ValueError("actual normalized reachable compressed mean")
            return b.values
        if any(not 0<=i<self.B[b.type].n for i,w in b.rep):raise ValueError("actual state ID")
        return tuple(_sum((w*f[i]for i,w in b.rep),L)for f in B)
    def _op(self,i):
        if self.closed or type(i)is not int or not 0<=i<len(self.ops):raise ValueError("actual operation ID")
        return self.ops[i]
    def predict(self,i,y,blocks):
        a=self._op(i);y0=next((V for b,V in self.C[i]if b==y),None)
        if y0 is None:return F(0),None
        if tuple(b.type for b in blocks)!=a.inputs:raise ValueError("actual distinct consumed argument types")
        V=tuple(self.means(b)for b in blocks);z=tuple(T.contract(V,self.L)for T in y0)
        p=z[0]
        if not 0<=p<=1:raise ArithmeticError("actual proper observed mass")
        if not p:
            if any(z):raise ArithmeticError("actual zero mass successor moments")
            return F(0),None
        v=tuple(a/p for a in z);guard(self.L,*v)
        return p,Block(a.output,v,None)
    def representative(self,b,solver):
        """Optional quotient->positive representative, same future bank
        ONLY. solver actual exact nonnegative equality LP callback
        (basis rows, target moments)->iterable(state_id,weight).
        """
        if b.rep is not None:return b
        m=self.means(b);R=tuple(solver(tuple(self.B[b.type].B),m))
        a=Block(b.type,(),R)
        if self.means(a)!=m:raise ArithmeticError("actual representative LP witness")
        W=dict(a.rep);_compress(self.B[b.type].B,W,self.L)
        return Block(b.type,(),tuple(sorted(W.items())))
    def direct(self,i,y,blocks):
        """Semantically same observed instrument via positive sparse
        representative worlds. Stream output support <= rank, exact
        local Carathéodory compression. No global state enumeration.
        """
        a=self._op(i);L=self.L
        if tuple(b.type for b in blocks)!=a.inputs or any(b.rep is None for b in blocks):raise ValueError("actual positive reps available")
        for b in blocks:self.means(b) # validate actual finite type IDs
        shape=tuple(self.B[t].n for t in a.inputs);st=_strides(shape,L);W={};held=0
        try:
            for A in product(*(b.rep for b in blocks)):
                n=sum(i*st[j+1]for j,(i,p)in enumerate(A));p=_product((p for i,p in A),L)
                for b,z,v in a.rows[n]:
                    if b!=y:continue
                    x=p*v;guard(L,x)
                    q=W.get(z,F(0));r=q+x;guard(L,r);W[z]=r
                    # Before compress, account actual temporary support.
                    h=2+sum(2+_vc((w,))for w in W.values())
                    if h>held:L.take(h-held);held=h
                    _compress(self.B[a.output].B,W,L)
            p=_sum(W.values(),L)
            if not 0<=p<=1:raise ArithmeticError("actual proper direct observed mass")
            if not p:return F(0),None
            q=tuple((i,w/p)for i,w in sorted(W.items()));guard(L,*(w for i,w in q))
            return p,Block(a.output,(),q)
        finally:L.release(held)
    def cost_offer(self,i,y,blocks):
        """Named algorithmic work proxies, not wall guarantee."""
        a=self._op(i);V=next((v for b,v in self.C[i]if b==y),())
        moment=sum(len(t.terms)*(len(t.shape)+2)for t in V)+sum(self.rank[b.type]*(len(b.rep)if b.rep is not None else 0)for b in blocks)
        direct=None
        if all(b.rep is not None for b in blocks):
            k=_size(tuple(len(b.rep)for b in blocks),self.L);r=self.rank[a.output]
            # actual max emitted branch count, standard dense
            # Gaussian dependence elimination proxy; no speed claim.
            self.L.charge(sum(map(len,a.rows)));u=max((sum(b==y for b,j,p in row)for row in a.rows),default=0)
            direct=k*(len(blocks)+u*(1+r*r*(r+1)))
        return moment,direct
    def advance(self,i,y,blocks,route="auto",solver=None):
        if route not in ("auto","moment","positive"):raise ValueError("actual exact block route")
        a,b=self.cost_offer(i,y,blocks);failed_positive=False
        if route=="positive"or(route=="auto"and b is not None and b<=a):
            X=blocks if b is not None else tuple(self.representative(t,solver)for t in blocks)if callable(solver)else None
            if X is None:raise Refused("actual positive representation requires certified moment feasibility solver")
            try:return self.direct(i,y,X),"positive"
            except (Refused,MemoryError):
                if route!="auto":raise
                failed_positive=True
        try:return self.predict(i,y,blocks),"moment"
        except (Refused,MemoryError):
            if route!="auto"or failed_positive:raise
            X=blocks if b is not None else tuple(self.representative(t,solver)for t in blocks)if callable(solver)else None
            if X is None:raise
            return self.direct(i,y,X),"positive"

@dataclass(frozen=True)
class Block:
    type:int
    values:tuple
    rep:object=None # actual positive normalized representative or None
    def __post_init__(self):
        if type(self.type)is not int or self.type<0:raise ValueError("actual block type")
        v=tuple(map(_f,self.values));object.__setattr__(self,"values",v)
        if self.rep is None:
            if not v or v[0]!=1:raise ValueError("actual reachable mean normalized by constant feature")
        else:
            R=tuple(sorted((i,_f(w))for i,w in self.rep))
            if v or not R or len({i for i,w in R})!=len(R)or any(type(i)is not int or i<0 or w<=0 for i,w in R)or sum(w for i,w in R)!=1:raise ValueError("actual positive normalized representative")
            object.__setattr__(self,"rep",R)

def _depend(B,ids,L):
    """Exact linear dependence among r+1 actual feature columns."""
    r=len(B);m=len(ids);A=[[f[i]for i in ids]for f in B];pv=[];k=0
    for j in range(m):
        h=next((i for i in range(k,r)if A[i][j]),None)
        if h is None:continue
        A[k],A[h]=A[h],A[k];s=A[k][j];A[k]=[x/s for x in A[k]];guard(L,*A[k]);L.charge(m)
        for i in range(r):
            if i==k or not A[i][j]:continue
            s=A[i][j];A[i]=[a-s*b for a,b in zip(A[i],A[k])];guard(L,*A[i]);L.charge(m)
        pv.append(j);k+=1
        if k==r:break
    f=next(j for j in range(m)if j not in pv);x=[F(0)]*m;x[f]=F(1)
    for i,j in enumerate(pv):x[j]=-A[i][f]
    if not any(z>0 for z in x)or not any(z<0 for z in x)or any(_sum((f[i]*z for i,z in zip(ids,x)),L)for f in B):raise ArithmeticError("actual feature null witness (constant1)")
    return x

def _compress(B,W,L):
    r=len(B)
    while len(W)>r:
        I=tuple(sorted(W))[:r+1];n=r*(r+1)+4*(r+1);L.take(n)
        try:
            x=_depend(B,I,L);t=min(W[i]/c for i,c in zip(I,x)if c>0)
            if t<=0:raise ArithmeticError("actual positive representative")
            for i,c in zip(I,x):
                w=W[i]-t*c;guard(L,w)
                if w<0:raise ArithmeticError("actual convex support reduction")
                if w:W[i]=w
                else:del W[i]
        finally:L.release(n)

def _bc(b):
    return 4+(_vc(b.values)if b.rep is None else sum(2+_vc((w,))for i,w in b.rep))

def _read_sr(R):
    i=R.uint();n=i//2 if i%2==0 else -(i//2)-1;d=R.uint()
    if not d:raise ValueError("actual positive denominator")
    x=F(n,d)
    if x.numerator!=n or x.denominator!=d:raise ValueError("actual primitive signed rational")
    guard(R.L,x);return x

@dataclass(frozen=True)
class Pending:
    owner:object;epoch:int;consumed:tuple;new:int;prob:F;block:object;route:str;held:int;closed:bool=False
    def close(self):
        if not self.closed:self.owner.P.L.release(self.held);object.__setattr__(self,"closed",True)

class Memory:
    """Public addresses reference physical blocks. Repeated input
    handles must resolve to same alias class, never duplicate an
    uncertain value into independent posteriors. Output is a joint
    type if old logical handles need to survive. An externally supplied
    mean-only block needs actual reachable-state certificate.
    """
    def __init__(self,P,blocks=(),*,owner_certified=False):
        self.P=P;R=tuple(blocks);self.blocks=dict(R);self.epoch=0;self.closed=False;self.held=0
        if len(self.blocks)!=len(R)or any(type(i)is not int or i<0 for i in self.blocks)or not owner_certified and any(b.rep is None for b in self.blocks.values()):raise ValueError("actual distinct initial/reachable block state")
        for b in self.blocks.values():P.means(b)
        n=sum(_bc(b)for b in self.blocks.values());P.L.take(n);self.held=n
    def close(self):
        if not self.closed:self.P.L.release(self.held);self.held=0;self.blocks.clear();self.closed=True
    def stage(self,i,y,ports,new,route="auto",solver=None):
        if self.closed:raise ValueError("actual live independent memory")
        a=self.P._op(i);ports=tuple(ports)
        if len(ports)!=len(a.ports)or any(type(p)is not int or p<0 for p in ports)or type(new)is not int or new<0 or new in self.blocks:raise ValueError("actual fresh result block")
        U=[]
        for p,j,t in zip(ports,a.alias,a.ports):
            b=self.blocks.get(p)
            if b is None or b.type!=t:raise ValueError("actual live typed block")
            if j==len(U):
                if p in U:raise ValueError("actual distinct input block alias")
                U.append(p)
            elif U[j]!=p:raise ValueError("actual physical alias not equal-state substitution")
        (p,b),r=self.P.advance(i,y,tuple(self.blocks[j]for j in U),route,solver)
        n=0 if b is None else _bc(b);self.P.L.take(n)
        try:return Pending(self,self.epoch,tuple(U),new,p,b,r,n)
        except BaseException:self.P.L.release(n);raise
    def commit(self,T):
        if self.closed or T.closed or T.owner is not self or T.epoch!=self.epoch or not T.prob>0 or T.block is None:raise ValueError("stale/zero actual observed transition")
        # Stage complete dictionary; no consumed block lost on refusal.
        L=self.P.L;n=2*(len(self.blocks)+1);L.take(n)
        try:
            B={i:b for i,b in self.blocks.items()if i not in T.consumed};B[T.new]=T.block
            gone=sum(_bc(self.blocks[i])for i in T.consumed)
            self.blocks=B;self.epoch+=1;self.held+=T.held-gone;object.__setattr__(T,"closed",True);L.release(gone)
        finally:L.release(n)
    def wire(self):
        """Exact state only for actual same owner bank and moment basis.
        Public raw provider/handle map is owner state and separately bound.
        """
        if self.closed:raise ValueError("actual committed block memory")
        L=self.P.L;A=Arena(L);P=[]
        def put(w):L.charge(len(w));A.add(len(w));P.append(w)
        try:
            put(b"TSM1"+self.P.binding()+u(len(self.blocks)))
            for i,b in sorted(self.blocks.items()):
                put(u(i)+u(b.type)+bytes((int(b.rep is not None),)))
                if b.rep is None:put(_vec(b.values))
                else:
                    put(u(len(b.rep)))
                    for j,w in b.rep:put(u(j)+_sr(w))
            A.add(A.n);return b"".join(P)
        finally:A.close()
    @classmethod
    def restore(cls,P,w,*,owner_certified=False):
        if not owner_certified:raise ValueError("actual committed state provenance; same future bank")
        R=Read(w,P.L)
        if R.get(4)!=b"TSM1"or R.get(32)!=P.binding():raise ValueError("actual typed block state binding")
        B=[]
        for _ in range(R.uint()):
            i,t,c=R.uint(),R.uint(),R.get(1)[0]
            if c not in (0,1):raise ValueError("actual block representation tag")
            b=Block(t,(),tuple((R.uint(),_read_sr(R))for _ in range(R.uint())))if c else Block(t,tuple(_read_sr(R)for _ in range(R.uint())),None)
            B.append((i,b))
        if R.i!=len(w):raise ValueError("actual complete block state wire")
        S=cls(P,B,owner_certified=True)
        try:
            if S.wire()!=w:raise ValueError("actual canonical block state")
            return S
        except BaseException:S.close();raise

def closure_constraints(plan,branches,*,owner_certified=False):
    """For a proposed mixture of actual proper same-signature
    kernels, fixed current feature spaces, exact linear equalities in
    branch weights. Zero residual rows omitted. A positive mixture
    may satisfy closure even if individual branches do not.
    """
    A=tuple(branches);L=plan.L
    if not owner_certified or not A:raise ValueError("actual offered branches bound to same ordered type domains/provider")
    sig=lambda a:(a.ports,a.alias,a.output,a.symbols,len(a.rows))
    if any(sig(a)!=sig(A[0])for a in A):raise ValueError("same actual instrument interface")
    a=A[0];shape=tuple(plan.B[t].n for t in a.inputs);E=set();held=0
    n=_size(shape,L)
    if len(a.rows)!=n or a.output>=len(plan.B)or any(j>=plan.B[a.output].n for b in A for R in b.rows for y,j,p in R):raise ValueError("actual exhaustive offered kernel domains")
    try:
        for y in a.symbols:
            for f in plan.B[a.output].B:
                R=[];rh=0
                try:
                    for b in A:
                        v,h=_pull(b,y,f,L);rh+=h;R.append(v)
                    for i,t in enumerate(a.inputs):
                        for P in zip(*(_slices(v,shape,i,L)for v in R)):
                            X=tuple(plan.B[t].reduce(v)[0]for v in P)
                            for z in zip(*X):
                                if any(z)and z not in E:
                                    n=_vc(z);L.take(n);held+=n;E.add(z)
                finally:L.release(rh)
        return tuple(sorted(E))
    finally:L.release(held)
