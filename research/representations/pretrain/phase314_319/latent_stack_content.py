"""Content-aware low-bit typed operation routing over causal LKP.

Raw key equality/lifetimes and public typed scheduler are unchanged.
A paid pure public Code reads the actual observed symbol / prebyte
features. Current code and selected saved call codes are explicit
operation arguments. Router chooses shared same-signature physical
Op ID, otherwise original base op. No per-token arbitrary learned row
table; arbitrary finite code/routing fallback fully serialized.

Hierarchical code refinement inherits the exact previous operation
law automatically (new class maps to its old ancestor until a new
override is learned), including arbitrary arity saved-code queries.
No hidden future information and no source IDs in deployed model.
"""
from dataclasses import dataclass
from collections import Counter
from itertools import product
from causal_native_package import u,blob,Reader as CodeReader,finish,index
from raw_graph_language import Clock,STOP
from joint_latent_parse import Arithmetic,Refused
from latent_rule_provenance import Arena
from latent_content_code import Code,Test
import latent_stack_language as LSP
import latent_stack_old as OLD
import latent_stack_keyed as LK
import latent_stack_effect_circuit as FX

@dataclass(frozen=True)
class Router:
    op:int # actual structural physical operation ID/default
    args:tuple # 0 current, 1..arity actual saved code of input block
    rows:tuple # code tuple (-1 wildcard,0 missing,labels shifted +1) -> shared op ID
    def __post_init__(self):
        if type(self.op)is not int or self.op<0 or type(self.args)is not tuple or not self.args or len(set(self.args))!=len(self.args)or any(type(i)is not int or i<0 for i in self.args)or type(self.rows)is not tuple or tuple(sorted(self.rows))!=self.rows or len({k for k,i in self.rows})!=len(self.rows)or any(type(k)is not tuple or len(k)!=len(self.args)or any(type(x)is not int or x< -1 for x in k)or type(i)is not int or i<0 for k,i in self.rows):raise ValueError("actual typed shared content router")
    def check(self,M,labels):
        a=M.ops[index(self.op,len(M.ops))];S=(a.mode,a.inputs,a.output)
        if any(i>len(a.inputs)for i in self.args):raise ValueError("actual content argument position")
        for k,i in self.rows:
            b=M.ops[index(i,len(M.ops))]
            if (b.mode,b.inputs,b.output)!=S or any(x>0 and x-1 not in labels for x in k):raise ValueError("actual same-signature content operation and class")
    def wire(self):
        return u(self.op)+u(len(self.args))+b"".join(map(u,self.args))+u(len(self.rows))+b"".join(b"".join(u(x+1)for x in k)+u(i)for k,i in self.rows)
    @classmethod
    def read(cls,R):
        i=R.uint();A=tuple(R.uint()for _ in range(R.uint()));return cls(i,A,tuple((tuple(R.uint()-1 for _ in A),R.uint())for _ in range(R.uint())))
    def resolve(self,key,parents,L):
        if len(key)!=len(self.args):raise ValueError("actual content call arity")
        # Fixed specificity from actual ancestor depths, NOT distance
        # from current class. This also supports paid wildcard -1
        # arguments and preserves EVERY old decision under a neutral
        # code split, even when old rows wildcard different positions.
        D=[];depth={-1:-1,0:0}
        def ancestors(x):
            T=[];v=x
            while True:
                L.charge();T.append(v)
                if v not in parents:break
                v=parents[v]
            for j,v in enumerate(T):depth[v]=len(T)-j-1
            return set(T)
        for x in key:
            if type(x)is not int or x<0:raise ValueError("actual current code value")
            D.append(ancestors(x))
        best=None;out=self.op
        for k,i in self.rows:
            L.charge(1+len(k))
            if any(x!=-1 and x not in T for T,x in zip(D,k)):continue
            z=tuple(depth[x]for x in k);a=-sum(z),tuple(-v for v in z),k,i
            if best is None or a<best:best=a;out=i
        return out

class Model:
    """Portable complete content code plus shared typed op routing.
    Class parent inheritance is part of actual semantics, not inferred
    from source IDs at runtime."""
    def __init__(self,base,code,inherit=(),routers=()):
        if not isinstance(base,LK.Model)or not isinstance(code,Code):raise ValueError("actual content-aware typed stack")
        self.base=base;self.code=code;self.inherit=tuple(inherit);self.routers=tuple(routers);S=set(code.labels);code.check(len(base.features))
        if tuple(sorted(self.inherit))!=self.inherit or len({i for i,j in self.inherit})!=len(self.inherit)or any(type(i)is not int or type(j)is not int or i not in S or j not in S or not 0<=j<i for i,j in self.inherit):raise ValueError("actual acyclic learned class inheritance")
        if any(not isinstance(r,Router)for r in self.routers)or tuple(sorted(r.op for r in self.routers))!=tuple(r.op for r in self.routers)or len({r.op for r in self.routers})!=len(self.routers):raise ValueError("actual shared typed content router bank")
        for r in self.routers:r.check(base,S)
        self.parents={i+1:j+1 for i,j in self.inherit};self.D={r.op:r for r in self.routers}
    def __getattr__(self,n):return getattr(self.base,n)
    def structural(self):return self.base.structural(),self.code,self.inherit,self.routers
    def wire(self):
        return b"LCP1"+blob(self.base.wire())+blob(self.code.wire())+u(len(self.inherit))+b"".join(u(i)+u(j)for i,j in self.inherit)+u(len(self.routers))+b"".join(r.wire()for r in self.routers)
    @classmethod
    def read(cls,w):
        R=CodeReader(w)
        if R.raw(4)!=b"LCP1":raise ValueError("actual content operator checkpoint")
        B=LK.Model.read(R.blob());z=R.blob();Q=CodeReader(z);C=Code.read(Q);finish(Q,C.wire())
        M=cls(B,C,tuple((R.uint(),R.uint())for _ in range(R.uint())),tuple(Router.read(R)for _ in range(R.uint())));finish(R,M.wire());return M
    def split(self,leaf,test):
        """Exact all-history neutral code birth: code refinement alone
        inherits old class routing for current AND retained saved call
        arguments. No copying of exponentially many router rows."""
        C,new=self.code.split(leaf,test);return Model(self.base,C,self.inherit+((new,leaf),),self.routers),new
    def with_ops(self,O):
        """Actual shared numerical operation bank replacement; route
        signatures checked anew. Public base structure preserved."""
        B=self.base.base
        X=LSP.Model(B.old,B.bank,B.features,B.reset,B.segment_limit,B.types,B.initial,B.prior,B.heads,tuple(O),B.programs,B.rules,B.mode)
        return Model(LK.Model(X,self.base.policy),self.code,self.inherit,self.routers)
    def expand_router(self,op,args):
        """Add public argument positions with wildcard defaults. Actual
        old mapping specificity and order unchanged for ALL values."""
        A=tuple(args);r=self.D.get(op)
        if r is None:return Model(self.base,self.code,self.inherit,tuple(sorted(self.routers+(Router(op,A,()),),key=lambda x:x.op)))
        if tuple(x for x in A if x in r.args)!=r.args or len(set(A))!=len(A):raise ValueError("actual retained router arguments")
        R=[]
        for k,i in r.rows:
            D=dict(zip(r.args,k));R.append((tuple(D.get(x,-1)for x in A),i))
        q=Router(op,A,tuple(sorted(R)));return Model(self.base,self.code,self.inherit,tuple(sorted(tuple(x for x in self.routers if x.op!=op)+(q,),key=lambda x:x.op)))
    def clone(self,op,args,key,L,*,require_neutral=True):
        """Clone actual selected physical op at a new content override.
        Same numerical rows initially. For arbitrary multi-arg ancestor
        interactions, certify unchanged ALL finite code tuples before
        claiming neutral lift; refusal is not exclusion of candidate.
        """
        r=self.D.get(op,Router(op,tuple(args),()))
        if r.args!=tuple(args)or len(key)!=len(args)or any(type(x)is not int or x<0 for x in key):raise ValueError("actual fixed router argument signature")
        q=r.resolve(tuple(key),self.parents,L);i=len(self.ops);D=dict(r.rows);D[tuple(key)]=i
        S=Router(op,r.args,tuple(sorted(D.items())));R=tuple(sorted((x for x in self.routers if x.op!=op),key=lambda x:x.op))+(S,);R=tuple(sorted(R,key=lambda x:x.op))
        P=self.with_ops(self.ops+(self.ops[q],));P=Model(P.base,P.code,P.inherit,R)
        if require_neutral:
            A=(0,)+tuple(x+1 for x in self.code.labels)
            for X in product(A,repeat=len(args)):
                L.charge(1+len(X))
                if self.ops[r.resolve(X,self.parents,L)]!=P.ops[S.resolve(X,P.parents,L)]:raise ValueError("actual clone changes inherited operation law")
        return P,i

@dataclass(frozen=True)
class Invocation:
    structural:int
    physical:int
    current:int
    saved:tuple
    args:tuple

class Public:
    """Per-reader content metadata aligned to actual public stack.
    Push saves current compact code, replace retains oldest consumed
    block's code. Current code affects actual post-symbol operation,
    never current pre-observation emission. Key raw addresses separate."""
    def __init__(self,M,L):
        self.M=M;self.L=L;self.keys=[0];self.A=Arena(L);self.A.add(1);self.valid=True;self.stats=Counter()
    def plan(self,T,P,c,record=False):
        if not self.valid or len(T)!=len(self.keys):raise ValueError("actual aligned content/typed stack")
        M=self.M;L=self.L;A=Arena(L);V=list(self.keys);Q=[];U=[]
        try:
            A.add(len(V));L.charge(len(V))
            for j in P:
                o=M.ops[j];n=len(o.inputs);K=tuple(V[-n:]);r=M.D.get(j);args=()
                if r is None:i=j
                else:
                    X=(c,)+K;args=tuple(X[a]for a in r.args);i=r.resolve(args,M.parents,L)
                if record:A.add(4+len(K)+len(args));U.append(Invocation(j,i,c,K,args))
                Q.append(i)
                if o.mode:V.append(c);A.add(1)
                else:del V[-n:];V.append(K[0])
            return tuple(Q),tuple(V),tuple(U)
        finally:A.close()
    def commit(self,V,reset):
        if not self.valid:raise Refused("actual content metadata invalidated")
        try:
            V=(0,)if reset else V;self.A.add(len(V));self.A.drop(len(self.keys));self.keys=list(V);self.stats["peak_codes"]=max(self.stats["peak_codes"],len(V))
        except BaseException:self.valid=False;raise
    def close(self):self.valid=False;self.keys.clear();self.A.close()

class Dispatch:
    """Actual per-reader raw key scheduler and content metadata.
    Structural public op IDs selected first, then same-signature op
    replacements. Both clocks reset on same actual observed STOP."""
    def __init__(self,M,L,fields=0,record=False):
        self.actual=M;self.L=L;self.fields=fields;self.key=LK.Scheduler(M.base,L)
        try:self.content=Public(M,L)
        except BaseException:self.key.close();raise
        self.last=();self.valid=True;self.record=bool(record)
    def __getattr__(self,n):return getattr(self.actual,n)
    def dispatch(self,T,V,y,L):
        if not self.valid:raise Refused("actual content scheduler invalidated")
        try:
            P=self.key.plan(T,V,y);c=self.actual.code.value(V,y,L)+1;Q,C,U=self.content.plan(T,P.program,c,record=self.record)
            S=self.actual.shape(T,Q)
            if S is None or len(S)!=P.keep+len(P.append)or len(S)!=len(C):raise AssertionError("actual same typed content and raw key shape")
            if y==STOP:self.fields+=1
            reset=bool(y==STOP and self.actual.reset and self.fields%self.actual.reset==0)
            self.key.commit(P,reset);self.content.commit(C,reset);self.last=U;return Q
        except BaseException:self.valid=False;raise
    def close(self):self.valid=False;self.key.close();self.content.close()

class Engine(LSP.Engine):
    def __init__(self,M,A,*,fields=0):
        if fields and(not M.reset or fields%M.reset):raise ValueError("actual fresh/reset content boundary")
        self.proxy=Dispatch(M,A.L,fields)
        try:super().__init__(self.proxy,A);self.clock.fields=fields
        except BaseException:self.proxy.close();raise
    def close(self):
        try:super().close()
        finally:self.proxy.close()

class Trace(FX.Trace):
    def __init__(self,M,L,source_token):
        self.proxy=Dispatch(M,L)
        try:super().__init__(self.proxy,L,source_token)
        except BaseException:self.proxy.close();raise
    def close(self):
        try:super().close()
        finally:self.proxy.close()

def reader(cp,old_limits,latent_limits,*,old=None,owner_certified_boundary=False):
    M=Model.read(cp);w=M.base.wire();R=LK.reader(w,old_limits,latent_limits,old=old,owner_certified_boundary=owner_certified_boundary);n=R.local.R.fields;charged=len(w)
    try:
        R.E.close();R.E=Engine(M,Arithmetic(latent_limits),fields=n);OLD.adjust_external(R.old,len(cp)-charged);charged=len(cp);R.cp=bytes(cp);R.M=M;return R
    except BaseException:
        if old is None:R.close()
        else:R.E.close();OLD.adjust_external(R.old,-charged,check=False)
        raise
