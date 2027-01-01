"""Exact persistent coupling EXCESS over same neutral public control.

For the actual neutral source law and actual local emitted ratio
g_i=P_emit(z_i|args)/pi_i(z_i)>=0, compile positive marked partition
Z(t)=E prod_i(1+t_i*g_i) using existing reusable arithmetic DAG.
A unique marker per actual emitted use gives U_i=E g_i by one
reverse pass at t=0. Degree-2 positive coefficient transform gives
C2=sum_{i<j} E g_i*g_j. Detached D2=sum U_i*U_j. Weighted first
coefficient with frozen w_i=sum_{j!=i}U_j has exact gradient of D2
at incumbent. No pair enumeration, no signed native kernel, exact
all-use tied operation/provider directions on actual causal carrier.

Independent neutral ancestor components factorize. Full-vs-detached
ratio at actual finite alpha uses t=alpha/(1-alpha); same reserve
factors cancel. Cold or second-order gain alone never accepts a CP.
Hard/confidence public controls require their own actual post-observation
state law (do not replace current reward target posterior by hard).
No raw/query/source execution here.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,Counter
from array import array
from itertools import product
from persistent_cold_reward import (Builder,Compiled,default_menu,Menu,extent,ix,
    box,add,sub,mul,ZERO,ONE,result_boxes)
from predictive_state_operations import Refused,ticks

def merge(C,roots):
    """Actual scalar product with multiplicities returned by RFG
    factor contraction, logarithmic exponentiation."""
    a=1
    for q,n in roots:
        if type(n)is not int or n<1:raise ValueError('actual factor root multiplicity')
        b=q
        while n:
            if n&1:a=C.op(4,a,b)
            n//=2
            if n:b=C.op(4,b,b)
    return a

def jets(C,roots,markers,degree=2):
    """Transform demanded nodes of existing immutable arithmetic
    DAG to coefficients along actual marker line t_j=lambda*w_j.
    markers: leaf SLOT->node ID of nonnegative weight. Other leaves
    constant. Every actual original arithmetic node visited once,
    O(degree²*size), no pairwise marker enumeration. C owns source
    graph plus new hash-consed positive nodes; external cap applies.
    """
    if degree not in(1,2):raise ValueError('actual first/second marker jet')
    R=tuple(roots);n=C.n;M=dict(markers)
    if any(type(k)is not int or not 0<=k<len(C.K)or type(v)is not int or not 0<=v<n for k,v in M.items())or any(type(r)is not int or not 0<=r<n for r in R):raise ValueError('actual marker DAG roots/slots')
    seen=set();stack=[(q,False)for q in reversed(R)];order=[];base=C.temp;D={}
    try:
        while stack:
            q,done=stack.pop()
            if done:order.append(q);continue
            if q in seen:continue
            seen.add(q);stack.append((q,True))
            op,a,b=C.A[3*q:3*q+3]
            if op>=3:stack.extend(((b,False),(a,False)))
            C.temp=base+24*len(seen)+16*len(stack)+8*len(order);C.guard()
        # Depth-first postorder topological order. Shared children
        # are completed before every demanded parent.
        for q in order:
            op,a,b=C.A[3*q:3*q+3]
            C.temp=base+24*len(seen)+8*len(order)+(24+8*(degree+1))*len(D);C.guard()
            if op==0:
                z=(0,M[a])+(0,)*(degree-1)if a in M else(q,)+(0,)*degree
            elif op in(1,2):z=(q,)+(0,)*degree
            elif op==3:z=tuple(C.op(3,x,y)for x,y in zip(D[a],D[b]))
            elif op==4:
                A=D[a];B=D[b];Q=[]
                for j in range(degree+1):
                    t=0
                    for k in range(j+1):t=C.op(3,t,C.op(4,A[k],B[j-k]))
                    Q.append(t)
                z=tuple(Q)
            else:raise ValueError('actual positive scalar circuit node')
            D[q]=z
        return tuple(D[r]for r in R)
    finally:C.temp=base;C.guard()

class Union:
    def __init__(self):self.p={};self.sz={}
    def add(self,i):
        if i in self.p:raise ValueError('actual fresh latent identity')
        self.p[i]=i;self.sz[i]=1
    def root(self,i):
        p=self.p
        while p[i]!=i:
            p[i]=p[p[i]];i=p[i]
        return i
    def join(self,A):
        A=tuple(A)
        if not A:return
        i=self.root(A[0])
        for j in A[1:]:
            k=self.root(j)
            if i==k:continue
            if self.sz[i]<self.sz[k]:i,k=k,i
            self.p[k]=i;self.sz[i]+=self.sz[k];del self.sz[k]

@dataclass(frozen=True)
class Component:
    root:int
    markers:tuple # actual marker leaf slots
    c1:int
    c2:int
    weighted:int

class MarkedBuilder(Builder):
    """Actual BPM source gate stream -> positive factor DAG. Unlike
    cold one-pass component marginal, uses full marked reward graph
    with same neutral target identity in future persistent operations.
    Per-document actual factorization and optional exact demand mask.
    """
    def __init__(self,C,L,*,factor_cells,table_records,project_forced=True):
        super().__init__(C,L,component_cells=factor_cells,ancestry_records=0)
        if type(table_records)is not int or table_records<1:raise ValueError('actual retained factor table record cap')
        self.table_records=table_records;self.tables=[];self.table_cells=0;self.table_bytes=0
        self.domains={};self.uf=Union();self.markers={};self.index={};self.component_roots=[]
        self.weights={};self.reward_count=0;self.docs=0;self.last_id=-1
        self.project_forced=bool(project_forced);self.forced={};self.marker_table={};self.projected_forced=0
    def named(self):
        return super().named()+self.table_bytes+40*len(self.domains)+40*(len(self.markers)+len(self.index))+16*(len(self.forced)+len(self.marker_table))+40*len(self.component_roots)+40*len(self.weights)
    def sync(self):
        self.C.temp=self.named();self.C.guard()
    def variable(self,V):
        if type(V.id)is not int or V.id<=self.last_id:raise ValueError('actual increasing causal latent variable IDs')
        self.last_id=V.id;self.domains[V.id]=V.dim;self.uf.add(V.id)
        self.sync()
    def table(self,S,A):
        from reusable_factor_graph import Table
        S=tuple(S);n=len(A)
        if n!=extent(tuple(self.domains[i]for i in S),self.cap)or len(self.tables)>=self.table_records or self.table_cells+n>self.cap:raise Refused('actual marked factor table payload')
        T=Table(S,A if isinstance(A,array)and A.typecode=='Q'else array('Q',A));self.tables.append(T);self.table_cells+=n;self.table_bytes+=T.named
        self.uf.join(S);self.sync()
    def choices(self,V,M,marker=None,prior=None):
        C=self.C;P=M.parents()
        if M.dim!=V.dim or any(i>=V.id or i not in self.domains for i in P):raise ValueError('actual causal union provider args')
        D=tuple(self.domains[i]for i in P);I={i:j for j,i in enumerate(P)}
        z=extent(D+(V.dim,),self.cap)
        if self.table_cells+z>self.cap:raise Refused('actual marked factor table cell cap')
        # Temporary array and existing factor tables charged before
        # each added symbolic scalar operation (named proxy).
        A=array('Q');W=self.choice_weights(M);old=self.table_bytes;self.table_bytes+=8*z
        try:
            self.sync()
            for x in product(*(range(d)for d in D)):
                row=self.law(M,x,I,W)
                if marker is None:A.extend(row)
                else:
                    for a,p in zip(row,prior):
                        g=C.op(4,a,self.const(1/p));A.append(C.op(3,1,C.op(4,marker,g)))
                self.L.work(len(P)+V.dim+1,self.table_cells+len(A),'actual marked local factor rows')
        finally:self.table_bytes=old
        self.table(P+(V.id,),A)
    def emitted_factor(self,r,V,M,C,U):
        pi=tuple(map(F,C.prior));U=tuple(map(box,U))
        if len(pi)!=V.dim or len(U)!=V.dim or any(p<=0 for p in pi)or sum(pi)!=1 or any(not 0<=a<=b<=1/p for (a,b),p in zip(U,pi))or not sum(p*a for p,(a,b)in zip(pi,U))<=1<=sum(p*b for p,(a,b)in zip(pi,U)):raise ValueError('actual neutral directed carrier posterior')
        # Actual neutral root is the same latent target variable used
        # by future writes. Its local reward factor is separate.
        A=[]
        if self.project_forced:
            from persistent_factor_projection import neutral_point
            point=neutral_point(pi,U)
        else:point=None
        if point is not None:
            self.forced[V.id]=point;self.projected_forced+=1
            A=[int(z==point)for z in range(V.dim)]
        else:
            for z,(p,v) in enumerate(zip(pi,U)):
                A.append(self.leaf(('neutral-root',r.doc,r.pos,r.role,V.id,z),(p*v[0],p*v[1])))
        self.table((V.id,),A)
        if r.program is None:return
        key=(r.doc,r.pos,r.role,V.id)
        q=self.leaf(('marker',key),0,True);slot=self.C.slot(('marker',key))
        if slot in self.markers:raise ValueError('actual unique reward marker')
        self.markers[slot]=(V.id,key,(r.program,pi),F(1,min(pi)))
        w=self.leaf(('detached-weight',key),0,True);ws=self.C.slot(('detached-weight',key));self.weights[slot]=(ws,w)
        self.choices(V,M,q,pi);self.marker_table[slot]=len(self.tables)-1;self.reward_count+=1;self.sync()
    def flush(self):
        """Exact factorization after source-proven deterministic
        observed-role projection. A forced role remains fixed under
        EVERY emitted factor on same channel: zero support cannot
        resurrect. Projection may split arbitrary persistent graph.
        Unused descendants retained only overmerge, never false split.
        """
        if not self.domains:return
        C=self.C
        if self.forced:
            from persistent_factor_projection import restrict
            D0=self.domains;F0=self.forced
            for i,T in enumerate(self.tables):
                if not any(v in F0 for v in T.scope):continue
                n=extent(tuple(D0[v]for v in T.scope if v not in F0),self.cap)
                old=self.table_bytes;self.table_bytes+=8*n;self.sync()
                Q=restrict(T,D0,F0,self.cap,getattr(self.L,'W',None));self.tables[i]=Q
                self.table_bytes=old-T.named+Q.named;self.table_cells+=len(Q.cells)-len(T.cells);del T,Q;self.sync()
            self.domains={i:d for i,d in D0.items()if i not in F0}
        self.uf=Union()
        for i in self.domains:self.uf.add(i)
        for T in self.tables:self.uf.join(T.scope)
        A=defaultdict(list);D=defaultdict(dict);G=defaultdict(list)
        for i,d in self.domains.items():D[self.uf.root(i)][i]=d
        marker_at={i:j for j,i in self.marker_table.items()}
        def component(q,J):
            J=tuple(sorted(J));z=jets(C,(q,),{j:1 for j in J},2)[0]
            w=jets(C,(q,),{j:self.weights[j][1]for j in J},1)[0]
            self.component_roots.append(Component(q,J,z[1],z[2],w[1]))
        for i,T in enumerate(self.tables):
            if T.scope:
                k=self.uf.root(T.scope[0]);A[k].append(T)
                if i in marker_at:G[k].append(marker_at[i])
            else:
                q=int(T.cells[0])
                if i in marker_at:component(q,(marker_at[i],))
                elif q!=1:raise ArithmeticError('actual projected proper scalar factor')
                self.table_bytes-=T.named;self.table_cells-=len(T.cells)
        self.tables=[]
        for k in tuple(D):
            T=A.pop(k,[]);F0=D[k];J=tuple(sorted(G.get(k,())))
            size=sum(t.named for t in T);cells=sum(len(t.cells)for t in T)
            self.table_bytes-=size;self.table_cells-=cells;self.sync()
            if J:
                R=C.contract(F0,T);component(merge(C,R),J)
            del T
        if self.table_cells or self.table_bytes:raise ArithmeticError('actual released projected factor inventory')
        self.domains={};self.uf=Union();self.last_id=-1;self.index.update(self.markers);self.markers={};self.marker_table={};self.forced={};self.docs+=1;self.sync()
    def collect_marked(self,M,gates,unary,*,menu=None,demand=None):
        """demand must include every active reward target variable
        ITSELF as well as union-parent ancestor closure. Same actual
        immutable public provider stream; no omitted target reward."""
        if getattr(M,'mode',0)or self.doc is not None:raise ValueError('fresh actual joint marked source')
        counts=Counter()
        for r in gates:
            if self.doc!=r.doc:self.flush();self.doc=r.doc
            V=r.gate
            if V is None:continue
            self.gates+=1;counts[r.doc]+=1
            keep=demand is None or demand.needed(r.doc,V.id)
            if r.role is not None:self.events+=1
            active=r.role is not None and r.program is not None
            if active and not keep:raise ValueError('actual marked demand omitted reward target variable')
            if not keep:continue
            Q=default_menu(M,V)if menu is None else menu(r,V)
            if not isinstance(Q,Menu):raise ValueError('actual typed marked provider menu')
            self.variable(V);self.uses[self.signature(Q)]+=1
            if r.role is None:self.choices(V,Q)
            else:
                C=M.channels[M.roles[r.role].channel]
                self.emitted_factor(r,V,Q,C,unary(r,C))
            self.sync()
        self.flush()
        if demand is not None and (dict(counts)!=demand.counts or self.reward_count!=demand.rewards):raise ValueError('actual same complete marked demand source')
        return self
    def finish_marked(self):
        C=self.C;zero=one=two=weighted=1
        # Positive offsets keep reverse log roots well-defined, even
        # when degree2 exactly zero. Same fixed shift derivative.
        for r in self.component_roots:
            zero=C.op(3,zero,r.root);one=C.op(3,one,r.c1);two=C.op(3,two,r.c2);weighted=C.op(3,weighted,r.weighted)
        P=C.finish()
        B=Compiled(P,one,{},self.fixed,self.mutable,self.rows,self.selectors,self.ops,self.uses,None,self.events,self.gates,self.reward_count)
        return Marked(B,tuple(self.component_roots),dict(self.index),dict(self.weights),zero,one,two,weighted,self.projected_forced)

class Marked:
    def __init__(self,B,components,markers,weights,zero,one,two,weighted,projected_forced=0):
        self.B=B;self.P=B.P;self.components=components;self.markers=markers;self.weights=weights
        self.zero=zero;self.one=one;self.two=two;self.weighted=weighted;self.projected_forced=projected_forced
        # Gradient slots of actual parameter values only; markers
        # and detached derivative weights are scoring instrumentation.
        zz=set(markers)|{x[0]for x in weights.values()}
        self.parameter_slots=tuple(sorted(set(B.mutable)-zz))
    def geometry(self):
        return dict(forced_roles=self.projected_forced,reward_components=dict(Counter(len(x.markers)for x in self.components)),reward_count=len(self.markers))
    @property
    def no_latent_excess(self):return all(len(r.markers)<=1 for r in self.components)
    def request(self,kind,L,*,scratch_cap,end,retain_support=False):
        if kind=='full':R=tuple((x.root,1)for x in self.components)
        else:
            q={'means':self.zero,'cold':self.one,'pair':self.two,'detached_gradient':self.weighted}[kind]
            R=((q,1),)
        return self.P.request(R,L,scratch_cap=scratch_cap,end=end,retain_support=retain_support)
    def values(self,rows=(),selectors=(),*,alphas=None,means=None):
        D=self.B.values(rows,selectors)
        for j,(_,key,g,m)in self.markers.items():
            a=F(0)if alphas is None else F(alphas.get(g,0))
            if not 0<=a<1:raise ValueError('actual positive emitted reserve')
            t=a/(1-a);D[j]=(t,t)
        for j,(k,w)in self.weights.items():D[k]=ZERO
        if means is not None:
            if set(means)!=set(self.markers):raise ValueError('actual complete incumbent neutral reward means')
            for r in self.components:
                l=sum((means[j][0]for j in r.markers),F(0));h=sum((means[j][1]for j in r.markers),F(0))
                for j in r.markers:
                    a,b=means[j];D[self.weights[j][0]]=(l-a,h-b)
        return D
    def request_values(self,R,rows=(),selectors=(),*,alphas=None,means=None):
        D=self.values(rows,selectors,alphas=alphas,means=means)
        return {j:D[j]for j in R.slots if j not in self.B.fixed}
    def abs_grad(self,R,result,L,slots,root):
        if tuple(R.roots)!=((root,1),)or result.gradient is None:raise Refused('actual positive marked root reverse required')
        U=result_boxes(R,result,L)[root];D={}
        for j in slots:
            if j not in result.gradient:raise ValueError('actual complete requested marked adjoint')
            d=tuple(map(L.dyadic,result.gradient[j]))if result.dyad else box(result.gradient[j])
            D[j]=mul(U,d)
        return D
    def neutral_means(self,R,result,L):
        """MUST evaluate means request with ALL markers exactly0,
        same actual candidate rows/selector. Derivative U_i=E g_i."""
        A=self.abs_grad(R,result,L,self.markers,self.zero)
        D={}
        for j,(a,b)in A.items():
            m=self.markers[j][3]
            if a>m or b<0:raise ValueError('actual impossible neutral mean box')
            D[j]=(max(F(0),a),min(m,b))
        return D
    def coupling_gradient(self,R2,Z2,R1,Z1,L):
        """Exact derivative of sum per-component pair covariance,
        directional on proper row simplexes. R1 evaluated using
        frozen weights computed from SAME incumbent neutral means.
        R2 and R1 use same rows/selector values/source."""
        A=self.abs_grad(R2,Z2,L,self.parameter_slots,self.two)
        B=self.abs_grad(R1,Z1,L,self.parameter_slots,self.weighted)
        return {j:sub(A[j],B[j])for j in A}
    def excess_pair(self,R2,result,means,L):
        if tuple(R2.roots)!=((self.two,1),)or set(means)!=set(self.markers):raise ValueError('actual marked pair score')
        z=result_boxes(R2,result,L)[self.two];C=(max(F(0),z[0]-1),max(F(0),z[1]-1));D=ZERO
        for r in self.components:
            t=ZERO
            for j in r.markers:D=add(D,mul(t,means[j]));t=add(t,means[j])
        return sub(C,D),dict(pair=C,detached_pair=D,components=len(self.components),reward_factors=len(self.markers))
    def finite(self,R,result,means,alphas,bits,L,*,joint_fee_bytes,detached_fee_bytes):
        """Exact directed full vs same detached for actual chosen
        markers t=alpha/(1-alpha), actual immutable source. Full
        decoding/replay still required before CP acceptance. Paid
        fee here actual full enclosing CP difference in bytes.
        """
        if set(means)!=set(self.markers):raise ValueError('actual complete neutral means')
        A=result_boxes(R,result,L);l=h=dl=dh=0;reserve_l=reserve_h=0
        for r in self.components:
            a,b=A[r.root];a=max(F(1),a);b=max(F(1),b)
            l+=ticks(a,bits)[0];h+=ticks(b,bits)[1]
            for j in r.markers:
                g=self.markers[j][2];s=F(alphas.get(g,0))
                if not 0<=s<1:raise ValueError('actual positive emitted reserve')
                t=s/(1-s);v,w=means[j]
                x,y=ticks(1+t*v,bits);dl+=x;dh+=ticks(1+t*w,bits)[1]
                q,p=ticks(1-s,bits);reserve_l+=q;reserve_h+=p
        S=1<<bits;f=8*joint_fee_bytes*S;d=8*detached_fee_bytes*S
        # Common exact reserve cancels; no needless doubled rounding.
        return dict(joint_raw=(l+reserve_l,h+reserve_h),detached_raw=(dl+reserve_l,dh+reserve_h),joint_paid=(l+reserve_l-f,h+reserve_h-f),detached_paid=(dl+reserve_l-d,dh+reserve_h-d),excess_paid=(l-dh-f+d,h-dl-f+d),scope='same neutral public control; actual hard/confidence separate')

def propose(M,G,*,reserve=F(0)):
    """Endogenous proper tied row/one-hot provider direction for
    coupling excess itself (not just cold gain). Source candidate
    ranking only, actual full finite score + code remain authority."""
    from persistent_cold_reward import endogenous_rows
    if set(G)!=set(M.parameter_slots):raise ValueError('actual complete coupling excess adjoints')
    return endogenous_rows(M.B,G,reserve=reserve)

def finite_lower_from_pairs(M,R2,result,means,alphas,bits,L):
    """Cheap rigorous coupling-excess lower using positive truncated
    numerator and exact detached denominator. Pair coefficients are
    unweighted, so applies COMMON alpha per independent component;
    differing rates component must use exact full marked roots.
    Pair-zero not all-rate exclusion (higher-order interactions).
    """
    A=result_boxes(R2,result,L);lo=hi=0;partial=0
    for r in M.components:
        a={F(alphas.get(M.markers[j][2],0))for j in r.markers}
        if len(a)!=1:partial+=1;continue
        alpha=next(iter(a))
        if not 0<=alpha<1:raise ValueError('actual positive finite emitted reserve')
        if len(r.markers)<=1 or alpha==0:continue
        t=alpha/(1-alpha)
        if r.c2 not in A or r.c1 not in A:raise ValueError('actual component coefficient request required')
        u,v=A[r.c1];x,y=A[r.c2];z=1+t*max(F(0),u)+t*t*max(F(0),x)
        lo+=ticks(z,bits)[0]
        for j in r.markers:lo-=ticks(1+t*means[j][1],bits)[1]
    return dict(lower=None if partial else lo,partial_components=partial,
                scope='common-rate component positive degree2 truncation lower; no upper, no acceptance authority')

def coefficient_request(M,L,*,scratch_cap,end):
    R=tuple((q,1)for r in M.components for q in (r.c1,r.c2))
    return M.P.request(R,L,scratch_cap=scratch_cap,end=end)

@dataclass(frozen=True)
class RateComponent:
    n:int
    c1:tuple
    c2:tuple
    means:tuple
    def __post_init__(self):
        if type(self.n)is not int or self.n<1 or len(self.means)!=self.n:raise ValueError('actual component reward extent')
        C=box(self.c1);D=box(self.c2);U=tuple(map(box,self.means))
        if C[0]<0 or D[0]<0 or any(a<0 for a,b in U):raise ValueError('actual positive component coefficients')
        # Both independent directed enclosures must overlap because
        # C1 = sum of actual neutral individual reward means.
        a=max(C[0],sum((x[0]for x in U),F(0)));b=min(C[1],sum((x[1]for x in U),F(0)))
        if a>b:raise ArithmeticError('actual first coefficient/marker adjoint mismatch')
        object.__setattr__(self,'c1',(a,b));object.__setattr__(self,'c2',D);object.__setattr__(self,'means',U)
    def value(self,a,bits,side):
        """Actual degree<=2 positive truncation, never overstates
        full relative likelihood. Detached interval separate."""
        a=F(a)
        if not 0<=a<1:raise ValueError('actual positive emission reserve')
        q=1-a;u=self.c1[side];v=self.c2[side]
        if self.n==1:z=q+a*u;loss=0
        else:z=q*q+a*q*u+a*a*v;loss=(self.n-2)*ticks(q,bits)[side]
        f=loss+ticks(z,bits)[side]
        d=sum(ticks(q+a*w[side],bits)[side]for w in self.means)
        return f,d
    def upper(self,l,h,bits,*,excess=False):
        """Box upper on degree<=2 proposal objective. If n<=2,
        degree<=2 is EXACT full likelihood; otherwise this is NOT a
        true raw/coupling exclusion. Independent term maxima safe."""
        u=self.c1[1];v=self.c2[1];q=1-l
        if self.n==1:z=max(1-l+l*u,1-h+h*u);loss=0
        else:
            a=max(l*(1-l),h*(1-h),F(1,4)if l<=F(1,2)<=h else F(0))
            z=q*q+a*u+h*h*v;loss=(self.n-2)*ticks(q,bits)[1]
        f=loss+ticks(z,bits)[1]
        if not excess:return f
        d=sum(ticks(min(1-l+l*w[0],1-h+h*w[0]),bits)[0]for w in self.means)
        return f-d

def rate_components(M,R,Z,means,L):
    A=result_boxes(R,Z,L);Q=[]
    for r in M.components:
        a,b=A[r.c1];c,d=A[r.c2]
        Q.append(RateComponent(len(r.markers),(max(F(0),a),max(F(0),b)),
                               (max(F(0),c),max(F(0),d)),tuple(means[j]for j in r.markers)))
    return tuple(Q)

def rate_value(C,a,bits,*,excess=False):
    lo=hi=dl=dh=0
    for r in C:
        z,d=r.value(a,bits,0);w,e=r.value(a,bits,1)
        lo+=z;hi+=w;dl+=d;dh+=e
    return (lo-dh,hi-dl)if excess else(lo,hi)

def common_rate_offer(C,field_bits,bits,W,*,excess=False,gap_ticks=0,fee_floor=0,price=None):
    """Endogenous common alpha from actual positive first/second
    coefficients. Finite branch boxes over primitive physical
    numerator/denominator cap; rational endpoint neighbors, no
    rate grid. Score upper on OPTIMIZED DEGREE-2 OBJECTIVE; true
    full raw/excess only if every actual component has <=2 rewards.
    If a caller materializes full CP in price(a), actual price is
    charged once. Branch fee floor must be a real lower bound.
    Resource refusal preserves witnessed best and unresolved bound.
    """
    from heapq import heappush,heappop
    from pim_gate_select import pred,succ
    C=tuple(C)
    if type(field_bits)is not int or field_bits<1 or gap_ticks<0 or fee_floor<0:raise ValueError('actual physical rate search contract')
    B=(1<<field_bits)-1;S=1<<bits;A=B-1
    if A<1 or not C:return dict(rate=F(0),paid=(0,0),upper=0,complete=True,true_full=all(x.n<=2 for x in C),evaluations=0)
    top=F(A,B);seen={F(0):(0,0)};best=F(0);lo=0;H=[];n=0;reason=None;upper=None
    def ub(l,h):
        W.charge(len(C),len(H)+len(seen),'actual positive degree2 rate box')
        return sum(r.upper(l,h,bits,excess=excess)for r in C)-fee_floor*8*S
    def offer(a):
        nonlocal best,lo,n
        if a is None or not 0<a<=top or a.numerator>A or a.denominator>B or a in seen:return
        W.charge(len(C),len(H)+len(seen),'actual finite degree2 rate candidate')
        f=fee_floor if price is None else price(a)
        if f is None:return # certified physically infeasible ONLY; unknown price must raise Refused
        if type(f)is not int or f<fee_floor:raise ValueError('actual complete CP fee callback')
        q=rate_value(C,a,bits,excess=excess);z=(q[0]-8*f*S,q[1]-8*f*S)
        seen[a]=z;n+=1
        if (z[0],-a)>(lo,-best):best=a;lo=z[0]
    rootU=None
    try:
        rootU=ub(F(0),top)
        # Actual term modes k/n and actual aggregate cold direction
        # are endogenous starting offers (not mandatory cutoff).
        offer(top)
        for k in sorted({F(j,r.n)for r in C for j in(1,2)if j<r.n}):
            for q in(pred(k,A,B,W),succ(k,A,B,W)):offer(q)
        n0=sum(r.n for r in C);u0=sum((r.c1[0]for r in C),F(0));z=max(F(0),min(top,(u0-n0)/n0))
        if z:
            for q in(pred(z,A,B,W),succ(z,A,B,W)):offer(q)
        heappush(H,(-rootU,F(0),top))
        while H:
            U,l,h=heappop(H);U=-U
            if U<=lo+gap_ticks:
                upper=max(lo,U,upper if upper is not None else lo,max((-x[0]for x in H),default=lo));break
            # Strict interior primitive predecessor/successor. If no
            # interior rate, endpoints already offered on parent.
            p=pred(h,A,B,W,True)
            if p is None or p<=l:continue
            m=(l+h)/2
            p=pred(m,A,B,W);q=succ(m,A,B,W)
            for r in(p,q):offer(r)
            # Rational cut must actually split representable values;
            # if no mid neighbor inside, box has no unseen interior.
            interior=[r for r in(p,q)if r is not None and l<r<h]
            if not interior:
                p=pred(h,A,B,W,True)
                if p is None or p<=l:continue
                interior=[p];offer(p)
            m=min(interior,key=lambda x:abs(x-(l+h)/2))
            for a,b in((l,m),(m,h)):
                p=pred(b,A,B,W,True)
                if p is not None and p>a:
                    z=ub(a,b)
                    if z>lo+gap_ticks:heappush(H,(-z,a,b))
                    else:upper=max(lo,z,upper if upper is not None else lo)
        if upper is None:upper=lo
        upper=max(upper,max((q[1]for q in seen.values()),default=lo),max((-x[0]for x in H),default=lo))
    except (Refused,MemoryError,RecursionError)as e:
        upper=None if rootU is None else max(lo,rootU);reason=type(e).__name__+': '+str(e)
    return dict(rate=best,paid=seen[best],upper=upper,complete=reason is None and upper is not None and upper<=lo,
                true_full=all(r.n<=2 for r in C),evaluations=n,reason=reason,
                scope='degree2 proposal objective; no full raw exclusion beyond exact small components')

def grouped_means(M,U):
    G={}
    for j,(v,key,g,m)in M.markers.items():
        n,a,k=G.get(g,(0,ZERO,m))
        if m!=k:raise ValueError('actual compatible emission group')
        G[g]=(n+1,add(a,U[j]),m)
    return G

def direction_menu(M,G,*,reserve=F(0),include_all_providers=True):
    """Source-derived linked candidate edits. Tied operation IDs
    and actual provider choices, full all-use score required.
    No per-cell integer enumeration. Joint all-row direction and
    one actual definition at a time; all other combinations unresolved.
    """
    rows,selectors,rank=propose(M,G,reserve=reserve)
    # Mixed provider weights are analysis only unless actual codec
    # implements them. This menu emits actual one-hot endpoints.
    selectors={k:q for k,q in selectors.items()if all(v in(0,1)for v in q.values())}
    by=defaultdict(dict)
    for k,r in rows.items():by[k[0]][k]=r
    for k in by:yield by[k],{},('op',k)
    for k,q in selectors.items():yield {},{k:q},('provider',k)
    if rows or selectors:yield rows,selectors,('joint',)
    if include_all_providers:
        for k,(_,J)in M.B.selectors.items():
            p=M.B.selector0(k)
            for a in J:
                q={x:F(int(x==a))for x in J}
                if q!=p:yield {},{k:q},('provider endpoint',k,a)

def at_center_direction(M,G,rows,selectors,*,reserve=F(0)):
    """Re-optimize tied actual operation cells after a real provider
    endpoint has been activated. Sleeping op rows acquire actual
    gradient BEFORE rate choice; no fake previous zero-gradient
    exclusion. Return complete overrides relative original carrier."""
    X=M.B.values(rows,selectors);A=dict(rows);v=F(reserve)
    if not 0<=v<=1:raise ValueError('actual operation reserve')
    for k,J in M.B.rows.items():
        p=tuple(X[j][0]for j in J);best=None
        for i in range(len(J)):
            q=tuple(v*x+(1-v)*int(i==j)for j,x in enumerate(p));z=ZERO
            for j,a,b in zip(J,q,p):z=add(z,mul(G[j],(a-b,a-b)))
            if best is None or (z[0],z[1],-i)>best[0]:best=(z[0],z[1],-i),q
        if best is not None and best[0][1]>0:A[k]=best[1]
    return A,dict(selectors)

def default_rate_menu(M,means,components,field_bits,bits,W,*,common_search=False,gap_ticks=0):
    """Rates from actual cold group optimum and positive degree2
    component modes. No preset rate grid, no raw exclusion if
    proposals fail. Optional common-rate B&B charges same work."""
    from persistent_cold_reward import optimal_alphas
    from pim_gate_select import pred,succ
    B=(1<<field_bits)-1;A=B-1
    if A<1:return
    G=grouped_means(M,means);top=F(A,B)
    def admissible(r):
        r=min(top,max(F(0),F(r)))
        if not r:return (F(0),)
        E={q for q in(pred(r,A,B,W),succ(r,A,B,W))if q is not None and 0<q<=top}
        return tuple(sorted(E))if E else(F(0),)
    a=optimal_alphas(G);R={}
    for k,v in a.items():
        T=admissible(v)
        # Closest proposal to actual continuous lower optimum.
        R[k]=min(T,key=lambda q:abs(q-v))
    if any(R.values()):yield R
    E=set()
    n=sum(x.n for x in components);u=sum((x.c1[0]for x in components),F(0))
    if n and u>n:E.update(admissible((u-n)/n))
    for c in components:
        if c.n<2:continue
        # Robust pair excess on this actual independent component.
        t=F(0);d=F(0)
        for x,y in c.means:d+=t*y;t+=y
        if c.c2[0]>d:
            for k in(1,2):
                z=F(k,c.n)
                if z>0:E.update(admissible(z))
    if common_search:
        for excess in(False,True):
            q=common_rate_offer(components,field_bits,bits,W,excess=excess,gap_ticks=gap_ticks)
            E.add(q['rate'])
    for v in sorted(E):
        if v:yield {k:v for k in G}

@dataclass(frozen=True)
class Verified:
    """Independent decoded actual complete source replay receipt.
    Caller issues ONLY from real verifier with exact same immutable
    source and corrected old CP; not arbitrary claimed scores."""
    cp:bytes
    old:bytes
    source_token:object
    bits:int
    raw:tuple
    paid:tuple
    extent:int
    mode:object
    complete:bool=True
    def check(self,cp,old,source_token,bits,extent,mode):
        if not self.complete or self.cp!=cp or self.old!=old or self.source_token is not source_token or self.bits!=bits or self.extent!=extent or self.mode!=mode:raise ValueError('actual independent decoded complete source binding')
        if len(self.raw)!=2 or len(self.paid)!=2 or any(type(x)is not int for x in (*self.raw,*self.paid))or self.raw[0]>self.raw[1]:raise ValueError('actual directed replay score')
        f=8*(len(cp)-len(old))*(1<<bits)
        if self.paid!=(self.raw[0]-f,self.raw[1]-f):raise ValueError('actual complete physical CP debit')
        return self

def fit_marked(M,evaluate,L,W,*,old,source_token,extent,bits,field_bits,scratch_cap,end,
               build,verify,required_paid=0,reserve=F(0),rate_menu=None,
               controls=('detached','hard','confidence'),can_continue=None,
               require_latent=False,reoptimize_provider=True,on_verified=None):
    """Generic actual finite candidate search using SAME positive
    marked circuit across all linked operation/argument edits.

    evaluate(request, values, gradient_slots=...) existing RFG
    native/reference on fixed actual evidence. build(rows,selectors,
    alphas,mode)->actual portable CP or None (undeployable). It must
    preserve the common causal carrier law, use emitted-only mix
    and actual provider endpoints; verify independently decodes and
    scores same full source for joint and every offered control.
    No optimizer/source-only interval may accept by itself.

    Exact paired latent objective is separate from source paid gain;
    confidence/hard must be actual proper causal model CPs. Missing
    control => latent superiority unresolved. Work/resource refusal
    preserves best already independently verified candidate.
    """
    if type(old)is not bytes or type(extent)is not int or extent<0:raise ValueError('actual old source scope')
    R={k:M.request(k,L,scratch_cap=scratch_cap,end=end)for k in ('means','pair','detached_gradient','cold','full')}
    RC=coefficient_request(M,L,scratch_cap=scratch_cap,end=end)
    best=None;bestlo=required_paid;verified_joint=None;provisional=None;pending=[];seen=set();offers=0;full_trials=0;verifications=0;reason=None
    def check_work():
        if can_continue is not None and not can_continue():raise Refused('actual independent replay resource reserve')
    def key(rows,selectors):
        return frozenset((k,tuple(v))for k,v in rows.items()),frozenset((k,frozenset(v.items()))for k,v in selectors.items())
    def call(R0,X,gradient_slots=()):
        # Exact existing RFG demanded nonfixed slot ABI.
        return evaluate(R0,{j:X[j]for j in R0.slots if j not in M.B.fixed},gradient_slots=gradient_slots)
    def cold(rows,selectors,with_gradient=False):
        check_work();X=M.values(rows,selectors)
        Z=call(R['means'],X,gradient_slots=tuple(M.markers))
        U=M.neutral_means(R['means'],Z,L)
        Q=call(RC,X,gradient_slots=())
        C=rate_components(M,RC,Q,U,L)
        if not with_gradient:return U,C,None,None
        P=call(R['pair'],X,gradient_slots=M.parameter_slots)
        D=call(R['detached_gradient'],M.values(rows,selectors,means=U),gradient_slots=M.parameter_slots)
        G=M.coupling_gradient(R['pair'],P,R['detached_gradient'],D,L)
        Z=call(R['cold'],X,gradient_slots=M.parameter_slots)
        H=M.abs_grad(R['cold'],Z,L,M.parameter_slots,M.one)
        return U,C,G,H
    def offer(rows,selectors,U,C,origin):
        nonlocal best,bestlo,verified_joint,provisional,offers,full_trials,verifications
        rates=default_rate_menu(M,U,C,field_bits,bits,W)if rate_menu is None else rate_menu(M,U,C,W)
        for a in rates:
            check_work();cp=build(rows,selectors,a,'joint');dc=build(rows,selectors,a,'detached')
            if cp is None or dc is None:continue
            if hasattr(cp,'wire'):cp=cp.wire()
            if hasattr(dc,'wire'):dc=dc.wire()
            if type(cp)is not bytes or type(dc)is not bytes:raise ValueError('actual full portable CP callback')
            f=len(cp)-len(old);d=len(dc)-len(old)
            if min(f,d)<0:raise ValueError('actual retained-old physical CP')
            offers+=1
            Z=call(R['full'],M.values(rows,selectors,alphas=a),gradient_slots=())
            V=M.finite(R['full'],Z,U,a,bits,L,joint_fee_bytes=f,detached_fee_bytes=d);full_trials+=1
            if provisional is None or V['joint_paid'][0]>provisional['score']['joint_paid'][0]:
                provisional=dict(cp=cp,detached=dc,score=V,origin=origin)
            if V['joint_paid'][0]<=bestlo or require_latent and V['excess_paid'][0]<=0:continue
            # Independent full decoded verification, actual lower
            # STRICTLY better than strongest verified incumbent.
            check_work();J=verify(cp,'joint').check(cp,old,source_token,bits,extent,'joint');verifications+=1
            if max(J.raw[0],V['joint_raw'][0])>min(J.raw[1],V['joint_raw'][1]):raise ArithmeticError('actual marked/decoded joint law disagreement')
            if J.paid[0]<=bestlo:continue
            K={}
            record=dict(joint=J,controls=K,latent_superiority=False,
                        latent_predictive_better=False,latent_paid_better=False,
                        origin=origin,score=V,rows=rows,selectors=selectors,alphas=a)
            if verified_joint is None or J.paid[0]>verified_joint['joint'].paid[0]:
                verified_joint=record
            # Preserve an independently verified source gain even if
            # later control scoring aborts. It is NOT a latent claim.
            if not require_latent:
                best=record;bestlo=J.paid[0]
                if on_verified is not None:on_verified(best)
            for mode in controls:
                check_work();z=dc if mode=='detached'else build(rows,selectors,a,mode)
                if z is None:continue
                if hasattr(z,'wire'):z=z.wire()
                if type(z)is not bytes:raise ValueError('actual portable public control CP')
                q=verify(z,mode).check(z,old,source_token,bits,extent,mode);verifications+=1
                if mode=='detached'and max(q.raw[0],V['detached_raw'][0])>min(q.raw[1],V['detached_raw'][1]):raise ArithmeticError('actual marked/decoded detached law disagreement')
                K[mode]=q
            complete_controls=set(('detached','hard','confidence'))<=set(K)
            pay=complete_controls and J.paid[0]>max(q.paid[1]for q in K.values())
            raw=complete_controls and J.raw[0]>max(q.raw[1]for q in K.values())
            record.update(latent_superiority=pay and raw,latent_predictive_better=raw,
                          latent_paid_better=pay,controls_complete=complete_controls)
            if require_latent and pay and raw:
                best=record;bestlo=J.paid[0]
                if on_verified is not None:on_verified(best)

    try:
        U,C,G,H=cold({}, {},True)
        # Baseline actual internal operation bank and both endogenous
        # cold/coupling directions. Source only candidate generation.
        pending=[({}, {},('current',),U,C)]
        for name,D in (('coupling',G),('cold',H)):
            for a,b,o in direction_menu(M,D,reserve=reserve):
                W.charge(1,len(pending)+1,'actual pending linked marked proposal');pending.append((a,b,(name,*o),None,None))
        i=0
        while i<len(pending):
            rows,selectors,origin,U,C=pending[i];i+=1
            k=key(rows,selectors)
            if k in seen:continue
            seen.add(k);W.charge(1,len(seen)+len(pending),'actual unique marked tied candidate')
            adapt=reoptimize_provider and bool(selectors)and not rows
            if U is None:
                U,C,G,H=cold(rows,selectors,adapt)
                if adapt:
                    for name,D in (('active provider coupling',G),('active provider cold',H)):
                        a,b=at_center_direction(M,D,rows,selectors,reserve=reserve)
                        if key(a,b)!=k:W.charge(1,len(pending)+1,'actual activated provider proposal');pending.append((a,b,(name,*origin),None,None))
            offer(rows,selectors,U,C,origin)
    except (Refused,MemoryError,RecursionError)as e:reason=type(e).__name__+': '+str(e)
    return dict(best=best,verified_joint_best=verified_joint,provisional=provisional,offers=offers,full_circuit_trials=full_trials,
                independent_replays=verifications,visited=len(seen),reason=reason,
                scope='finite actual linked direction/provider/rate proposal menu; all other structures unresolved; strict decoded lower acceptance')

