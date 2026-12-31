
"""Proper latent reference marks inside copied query segments. Shared
raw span roles, two-mark state chart, exact across-segment LMR plus
within-segment containment/order tensor. No corpus, no semantic labels.
"""
from fractions import Fraction as F
from collections import defaultdict
from dataclasses import dataclass
from math import gcd
from pretrain_architecture_joint_endpoint_20261231 import EndpointLaw,Boundary,positive,take,dotd,add
from pretrain_architecture_raw_relation_fit_20261231 import Cap,put,get,bounds

def asmat(A):
    q=defaultdict(dict);r=defaultdict(dict)
    for (i,j),v in A.items():
        if v:q[i][j]=v;r[j][i]=v
    return q,r
def mwork(A,B):
    ar,ac=asmat(A);br,bc=asmat(B)
    return sum(len(x)*len(br.get(k,{})) for k,x in ac.items())
def mul(A,B,ledger):
    ar,ac=asmat(A);br,bc=asmat(B);w=sum(len(x)*len(br.get(k,{})) for k,x in ac.items())
    ledger.tick(w);ledger.slots(min(w,len(ar)*len(bc)))
    out=defaultdict(F)
    for k,col in ac.items():
        for i,x in col.items():
            for j,y in br.get(k,{}).items():out[i,j]+=x*y
    return dict(out)
class Ledger:
    """Named scalar multiply/add visits and largest individual temporary
    matrix slots. Not total process RAM, graph inverse, limbs or wall."""
    def __init__(self,work=None,cells=None):
        self.max_work=work;self.max_cells=cells;self.work=0;self.cells=0;self.routes=defaultdict(int)
    def tick(self,w):
        if self.max_work is not None and self.work+w>self.max_work:raise Cap(('nested_work',self.work+w))
        self.work+=w
    def slots(self,c):
        if self.max_cells is not None and c>self.max_cells:raise Cap(('nested_slot',c))
        self.cells=max(self.cells,c)
def outer_plan(L,W,R):
    lr,lc=asmat(L);wr,wc=asmat(W);rr,rc=asmat(R)
    wl=mwork(L,W);rw=mwork(W,R)
    # Structural upper for second join (no expensive exact support enumeration).
    l2=sum(min(len(lr),sum(len(lc.get(k,{})) for k in wc.get(v,{})))*len(b) for v,b in rr.items())
    r2=sum(len(a)*min(len(rc),sum(len(rr.get(v,{})) for v in wr.get(u,{}))) for u,a in lc.items())
    return {'direct':len(L)*len(R),'left':wl+l2,'right':rw+r2}
def outer(L,W,R,ledger,mode='auto'):
    """Return outer-boundary matrix L W R. Sparse exact direct streaming
    or associative factor contractions; no name-pair matrix required."""
    P=outer_plan(L,W,R)
    nr=len({a for a,u in L});nc=len({b for v,b in R})
    midl=min(mwork(L,W),nr*len({v for u,v in W}));midr=min(mwork(W,R),len({u for u,v in W})*nc)
    end=min(len(L)*len(R),nr*nc)
    C={'direct':end,'left':max(midl,end),'right':max(midr,end)}
    opts=[(w,C[k],k) for k,w in P.items() if (mode=='auto' or mode==k) and (ledger.max_work is None or ledger.work+w<=ledger.max_work) and (ledger.max_cells is None or C[k]<=ledger.max_cells)]
    if not opts:raise Cap(('nested_outer',P,C))
    _,_,k=min(opts);ledger.routes[k]+=1
    if k=='left':return mul(mul(L,W,ledger),R,ledger)
    if k=='right':return mul(L,mul(W,R,ledger),ledger)
    assert k=='direct';ledger.tick(P[k]);ledger.slots(min(len(L)*len(R),len({p for p,u in L})*len({b for v,b in R})))
    Z=defaultdict(F)
    for (a,u),x in L.items():
        for (v,b),y in R.items():
            if (u,v) in W:Z[a,b]+=x*W[u,v]*y
    return dict(Z)
def sumrows(R,allowed=None,w=None):
    return {p:z for p,row in R.items() if (z:=sum(v*(1 if w is None else w.get(k,1)) for k,v in row.items() if allowed is None or k in allowed))}
def byname(R,w=None):
    D=defaultdict(dict)
    for p,row in R.items():
        for k,v in row.items():D[k][p]=v*(1 if w is None else w.get(k,1))
    return dict(D)
def rect(A,n):
    """R[p,q]=sum_{a>=p,b<=q} A[a,b], all boundaries 0..n."""
    X=[[F(0)]*(n+1) for _ in range(n+1)]
    for p in range(n,-1,-1):
        for q in range(n+1):
            a=X[p+1][q] if p<n else 0;b=X[p][q-1] if q else 0;c=X[p+1][q-1] if p<n and q else 0
            X[p][q]=a+b-c+A.get((p,q),0)
    return tuple(map(tuple,X))
def cover(A,n):
    """C[a,b]=sum_{p<=a,q>=b} A[p,q]."""
    X=[[F(0)]*(n+1) for _ in range(n+1)]
    for p in range(n+1):
        for q in range(n,-1,-1):
            a=X[p-1][q] if p else 0;b=X[p][q+1] if q<n else 0;c=X[p-1][q+1] if p and q<n else 0
            X[p][q]=a+b-c+A.get((p,q),0)
    return {(p,q):X[p][q] for p in range(n+1) for q in range(n+1) if X[p][q]}
def prefix(A,n):
    X=defaultdict(F);out={}
    for p in range(n+1):
        for q in range(n+1):
            X[q]+=A.get((p,q),0)
            if X[q]:out[p,q]=X[q]
    return out
def suffix(A,n):
    X=defaultdict(F);out={}
    for q in range(n,-1,-1):
        for p in range(n+1):
            X[p]+=A.get((p,q),0)
            if X[p]:out[p,q]=X[p]
    return out

class NestedTensor:
    """Same copied segment: J_{st} contribution sum ell(a,u,s) r(v,b,t)
    W(u,v) C(a,b). Both positions inside a single actually copied segment;
    rows may optionally include uncertain name alias with its own mass.
    """
    def __init__(self,n,L,R,W,C):
        self.n=n;self.L={p:positive(r) for p,r in L.items() if r};self.R={p:positive(r) for p,r in R.items() if r}
        assert all(0<=a<b<=n for a,b in (*self.L,*self.R))
        self.W=positive(W);self.C=positive(C)
        assert all(0<=u<=v<=n for u,v in self.W) and all(0<=a<=n and 0<=b<=n for a,b in self.C)
        self.namesL=byname(self.L);self.namesR=byname(self.R);self._total=None
    def mass(self,O=None,I=None,ledger=None):
        full=O is None and I is None and ledger is None
        if full and self._total is not None:return self._total
        if ledger is None:ledger=Ledger()
        z=dotd(outer(sumrows(self.L,O),self.W,sumrows(self.R,I),ledger),self.C)
        if full:self._total=z
        return z
    def diag_outer(self,w=None,names=None,ledger=None):
        if ledger is None:ledger=Ledger()
        Z=defaultdict(F)
        for k in self.namesL.keys()&self.namesR.keys():
            if names is not None and k not in names:continue
            B=self.namesR[k] if w is None else {p:v*w.get(k,1) for p,v in self.namesR[k].items()}
            add(Z,outer(self.namesL[k],self.W,B,ledger))
        ledger.slots(len(Z));return dict(Z)
    def diag(self,names=None,ledger=None):return dotd(self.diag_outer(names=names,ledger=ledger),self.C)
    def pairs(self,max_products=None):
        w=sum(len(x) for x in self.L.values())*sum(len(x) for x in self.R.values())
        if max_products is not None and w>max_products:raise Cap(('nested_pairs',w))
        P=defaultdict(F)
        for (a,u),L in self.L.items():
            for (v,b),R in self.R.items():
                q=self.W.get((u,v),0)*self.C.get((a,b),0)
                if q:
                    for s,x in L.items():
                        for t,y in R.items():P[s,t]+=q*x*y
        return dict(P)
    def projections(self,B,w,ledger):
        A=[defaultdict(F) for _ in B.U];R=[defaultdict(F) for _ in B.S]
        for p,row in self.L.items():
            for k,x in row.items():
                v=B.u.get(k,{});ledger.tick(len(v))
                for i,q in v.items():A[i][p]+=x*q
        for p,row in self.R.items():
            for k,x in row.items():
                v=B.s.get(k,{});ledger.tick(len(v))
                for i,q in v.items():R[i][p]+=x*w[k]*q
        # Report summed projected slot payload, not process overhead.
        ledger.slots(sum(map(len,A))+sum(map(len,R)))
        return tuple(map(dict,A)),tuple(map(dict,R))
    def graph_outer(self,B,mode='auto',max_work=None,max_cells=None):
        """V[a,b]=sum_{u,v,s,t} ell(a,u,s) W(u,v) r(v,b,t) GreenHit(s,t).
        One output O(Q^2) outer matrix can score ALL parent intervals via
        rect(V), so no per-parent pair enumeration or inverse solve.
        """
        ledger=Ledger(max_work,max_cells);B._den={}
        ledger.tick(sum(len(B.u.get(t,{}))*len(B.s.get(t,{})) for t in self.namesR))
        w={t:1/B.den(t) for t in self.namesR}
        l=sum(len(r) for r in self.L.values());r=sum(len(r) for r in self.R.values())
        du=sum(len(B.u.get(k,{})) for row in self.L.values() for k in row);ds=sum(len(B.s.get(k,{})) for row in self.R.values() for k in row)
        direct=l*r+du*ds
        # Structural projections (no rational allocation) to choose tensor
        # fold vs literal fallback, then exact scalar contraction.
        AL=[set() for _ in B.U];BR=[set() for _ in B.S]
        for p,row in self.L.items():
            for s in row:
                for i in B.u.get(s,{}):AL[i].add(p)
        for p,row in self.R.items():
            for t in row:
                for j in B.s.get(t,{}):BR[j].add(p)
        C=[set() for _ in BR];D=[set() for _ in AL]
        pl=pr=0
        for i,A in enumerate(AL):
            for j,R in enumerate(BR):
                if B.T[i][j] and A and R:C[j].update(A);D[i].update(R);pl+=len(A);pr+=len(R)
        diagwork=sum(min(outer_plan(self.namesL[k],self.W,self.namesR[k]).values()) for k in self.namesL.keys()&self.namesR.keys())
        lwork=du+ds+pl+diagwork+sum(min(outer_plan(dict.fromkeys(a,1),self.W,dict.fromkeys(b,1)).values()) for a,b in zip(C,BR))
        rwork=du+ds+pr+diagwork+sum(min(outer_plan(dict.fromkeys(a,1),self.W,dict.fromkeys(b,1)).values()) for a,b in zip(AL,D))
        plans={'direct':(direct,(self.n+1)**2),'fold_left':(lwork,max((self.n+1)**2,sum(map(len,AL))+sum(map(len,BR))+sum(map(len,C)))),'fold_right':(rwork,max((self.n+1)**2,sum(map(len,AL))+sum(map(len,BR))+sum(map(len,D))))}
        feasible=[(z,c,k) for k,(z,c) in plans.items() if (mode=='auto' or mode==k) and (max_work is None or ledger.work+z<=max_work) and (max_cells is None or c<=max_cells)]
        if not feasible:raise Cap(('nested_graph',plans))
        _,_,k=min(feasible);Z=defaultdict(F)
        if k=='direct':
            ledger.tick(direct)
            for (a,u),L in self.L.items():
                for (v,b),R in self.R.items():
                    z=self.W.get((u,v),0)
                    if z:
                        for s,x in L.items():
                            for t,y in R.items():Z[a,b]+=z*x*y*B.kernel(s,t)
        else:
            A,R=self.projections(B,w,ledger);add(Z,self.diag_outer(w=w,ledger=ledger))
            if k=='fold_left':
                X=[defaultdict(F) for _ in R]
                for i,a in enumerate(A):
                    for j,b in enumerate(R):
                        z=B.T[i][j]
                        if z and a and b:ledger.tick(len(a));add(X[j],a,z)
                ledger.slots(sum(map(len,A))+sum(map(len,R))+sum(map(len,X)))
                for a,b in zip(X,R):add(Z,outer(a,self.W,b,ledger))
            else:
                X=[defaultdict(F) for _ in A]
                for i,a in enumerate(A):
                    for j,b in enumerate(R):
                        z=B.T[i][j]
                        if z and a and b:ledger.tick(len(b));add(X[i],b,z)
                ledger.slots(sum(map(len,A))+sum(map(len,R))+sum(map(len,X)))
                for a,b in zip(A,X):add(Z,outer(a,self.W,b,ledger))
        ledger.slots(len(Z))
        return dict(outer=dict(Z),route=k,work=ledger.work,cells=ledger.cells,plans=plans,contractions=dict(ledger.routes))
    def as_factors(self,Z,mode='auto',max_work=None,max_cells=None):
        """Exact general SCC fallback: project the Kronecker containment/
        order kernel onto the opposite name axis; one RHS per used span
        position on chosen side, not one factor per literal endpoint pair.
        Actual projected support can still be large; refuse before work by
        named projection bound, no claim all inputs cheaper.
        """
        if not self.C or not self.W or not self.L or not self.R:
            return EndpointLaw({},(),{},(),Z),dict(route='empty',work=0,cells=0)
        ledger=Ledger(max_work,max_cells)
        WT={(v,u):x for (u,v),x in self.W.items()}
        A=tuple(self.L);B=tuple(self.R)
        LP=len(A)*len(self.namesR);RP=len(B)*len(self.namesL)
        lw=sum(min(outer_plan(self.C,{(b,v):x for (v,b),x in r.items()},WT).values())+len(A) for r in self.namesR.values())
        rw=sum(min(outer_plan(WT,{(u,a):x for (a,u),x in l.items()},self.C).values())+len(B) for l in self.namesL.values())
        plans={'left':(lw,max(LP,(self.n+1)**2)+sum(map(len,self.L.values()))+len(A)),
               'right':(rw,max(RP,(self.n+1)**2)+sum(map(len,self.R.values()))+len(B))}
        opts=[(w,c,k) for k,(w,c) in plans.items() if (mode=='auto' or mode==k) and (max_work is None or w<=max_work) and (max_cells is None or c<=max_cells)]
        if not opts:raise Cap(('nested_factor_projection',plans))
        _,_,k=min(opts)
        if k=='left':
            R=[{} for _ in A]
            for t,r in self.namesR.items():
                Y=outer(self.C,{(b,v):x for (v,b),x in r.items()},WT,ledger);ledger.tick(len(A))
                for i,p in enumerate(A):
                    if p in Y:R[i][t]=Y[p]
            L=tuple(self.L[p] for p in A)
        else:
            L=[{} for _ in B]
            for s,l in self.namesL.items():
                Y=outer(WT,{(u,a):x for (a,u),x in l.items()},self.C,ledger);ledger.tick(len(B))
                for i,p in enumerate(B):
                    if p in Y:L[i][s]=Y[p]
            R=tuple(self.R[p] for p in B)
        M={(i,i):F(1) for i,(l,r) in enumerate(zip(L,R)) if l and r}
        ledger.slots(sum(map(len,L))+sum(map(len,R))+len(M))
        J=EndpointLaw({},L,M,R,Z)
        assert self._total is None or J.total==self._total
        return J,dict(route=k,work=ledger.work,cells=ledger.cells,plans=plans,rank=len(M))
    def hit(self,B,mode='auto',max_work=None,max_cells=None):
        z=self.graph_outer(B,mode,max_work,max_cells);z['hit']=dotd(z['outer'],self.C)
        # Outer matrix optionally exposed for exact all-parent interval credit.
        return z
    def parent_credit(self,B,**caps):
        z=self.graph_outer(B,**caps);z['parent_hit']=rect(z['outer'],self.n)
        return z

@dataclass(frozen=True)
class Segment:
    p:int
    q:int
    weight:F
    copy:bool
    t0:tuple=(1,1,1)
    t1:tuple=(1,1)

def mode(w,T,feasible):
    q=tuple(F(x) if a else F(0) for x,a in zip(T,feasible));assert len(q)==len(T)==len(feasible) and min(q)>=0 and min(T)>=0
    z=sum(q)
    # Declared no-mark fallback even if all tickets zero or unavailable.
    return (F(w),)+(F(0),)*(len(T)-1) if not z else tuple(F(w)*x/z for x in q)
class Marked:
    def __init__(self,cross,tensor,Z,meta):
        self.cross,self.tensor,self.Z,self.meta=cross,tensor,F(Z),meta
        self.total=cross.total+tensor.mass();self.missing=self.Z-self.total
        assert 0<=self.total<=self.Z
    def diagmass(self,S=None):return self.cross.diagmass(S)+self.tensor.diag(S)
    def block(self,O,I):return self.cross.block(O,I)+self.tensor.mass(O,I)
    def bounds(self,O,I=None,sigma=1):
        I=O if I is None else I;sig=F(sigma);assert 0<=sig<=1
        lo=self.diagmass();off=self.block(O,I)-self.diagmass(O&I)
        assert off>=0
        return lo,lo+sig*off
    def hit(self,B,cross_mode='auto',tensor_mode='auto',max_work=None,max_cells=None):
        z=B.hit(self.cross,cross_mode,max_work,max_cells);remain=None if max_work is None else max_work-z['work']
        t=self.tensor.hit(B,tensor_mode,remain,max_cells);h=z['hit']+t['hit'];assert 0<=h<=self.total
        return dict(hit=h,cross=z,tensor=t)
    def as_factors(self,**caps):
        Y,info=self.tensor.as_factors(self.Z,**caps);X=self.cross
        M=dict(X.M);M.update({(i+len(X.L),j+len(X.R)):w for (i,j),w in Y.M.items()})
        J=EndpointLaw(X.D,(*X.L,*Y.L),M,(*X.R,*Y.R),self.Z);assert J.total==self.total
        return J,info
    def probability(self,H,p_hit,p_fail,p_fallback=None):
        h=F(H);a,b=F(p_hit),F(p_fail);c=b if p_fallback is None else F(p_fallback)
        assert 0<=h<=self.total and min(a,b,c)>=0 and max(a,b,c)<=1
        return (h*a+(self.total-h)*b+self.missing*c)/self.Z
    def pairs(self,max_products=None):
        P=defaultdict(F,self.cross.pairs(max_products));add(P,self.tensor.pairs(max_products));return dict(P)

def marks(n,segments,L,R,W,stop=1,single_to_diag=False,max_work=None,max_cells=None):
    """All-segmentation observed raw graph; each segment p<q and weight
    proper original query path mass. Marks drawn after segment emission;
    do not change query law. Mark mode 0 none/first/pair and mode1
    none/second; mode2 absorbs additional marks. One-mark fallback by default.
    """
    seg=tuple(segments);Zstop=F(stop);assert Zstop>0
    assert all(0<=e.p<e.q<=n and e.weight>=0 for e in seg)
    L={p:positive(r) for p,r in L.items() if r};R={p:positive(r) for p,r in R.items() if r};W=positive(W)
    assert all(0<=a<b<=n for a,b in (*L,*R)) and all(0<=u<=v<=n for u,v in W)
    ledger=Ledger(max_work,max_cells);ledger.slots(3*(n+1)**2)
    lm,rm=sumrows(L),sumrows(R)
    AL,AR=rect(lm,n),rect(rm,n);AP=rect(outer(lm,W,rm,ledger),n)
    E=[[] for _ in range(n+1)]
    for e in seg:
        p,q=e.p,e.q
        a=mode(e.weight,e.t0,(True,e.copy and AL[p][q]>0,e.copy and AP[p][q]>0));b=mode(e.weight,e.t1,(True,e.copy and AR[p][q]>0))
        E[p].append((q,F(e.weight),*a,*b))
    f=[[F(0)]*3 for _ in range(n+1)];f[0][0]=1
    for p in range(n):
        for q,w,z0,x,y,z1,t in E[p]:
            a,b,c=f[p];f[q][0]+=a*z0;f[q][1]+=a*x+b*z1;f[q][2]+=a*y+b*t+c*w
    s=[F(0)]*(n+1);s[n]=Zstop
    for p in range(n-1,-1,-1):
        s[p]=sum(w*s[q] for q,w,z0,x,y,z1,t in E[p])
    Z=s[0];assert Z>0 and Z==sum(f[n])*Zstop
    # Middle state1 no-mark transfer; compute once for each starting boundary.
    M={}
    ledger.tick((n+1)*len(seg))
    for j in range(n+1):
        a=[F(0)]*(n+1);a[j]=1
        for p in range(j,n):
            for q,w,z0,x,y,z1,t in E[p]:a[q]+=a[p]*z1
        for k in range(j,n+1):
            if a[k]:M[j,k]=a[k]
    cL=defaultdict(F);cR=defaultdict(F);cP=defaultdict(F)
    for p in range(n):
        for q,w,z0,x,y,z1,t in E[p]:
            if x:cL[p,q]+=f[p][0]*x/AL[p][q]
            if t:cR[p,q]+=t*s[q]/AR[p][q]
            if y:cP[p,q]+=f[p][0]*y*s[q]/AP[p][q]
    CL=prefix(cL,n);CR=suffix(cR,n);C=cover(cP,n)
    LL=[defaultdict(F) for _ in range(n+1)];RR=[defaultdict(F) for _ in range(n+1)]
    lwork=sum((n-u+1)*len(row) for (a,u),row in L.items());rwork=sum((v+1)*len(row) for (v,b),row in R.items());ledger.tick(lwork+rwork)
    for (a,u),row in L.items():
        for q in range(u,n+1):
            if (a,q) in CL:add(LL[q],row,CL[a,q])
    for (v,b),row in R.items():
        for p in range(v+1):
            if (p,b) in CR:add(RR[p],row,CR[p,b])
    D=defaultdict(F)
    if single_to_diag:
        for j,row in enumerate(LL):add(D,row,M.get((j,n),0)*Zstop)
    ledger.slots(sum(map(len,LL))+sum(map(len,RR))+len(M)+len(D)+len(C))
    X=EndpointLaw(D,LL,M,RR,Z);Y=NestedTensor(n,L,R,W,C)
    ans=Marked(X,Y,Z,dict(mode_terminal=tuple(v*Zstop/Z for v in f[n]),segments=len(seg),span_roles=(sum(map(len,L.values())),sum(map(len,R.values()))),middle_cells=len(M),containment_cells=len(C),work=ledger.work,cells=ledger.cells,single_to_diag=single_to_diag,normalizers=(AL,AR,AP)))
    assert ans.total==Zstop*(f[n][2]+(f[n][1] if single_to_diag else 0))
    return ans

class MarkPolicy:
    """One actual low-bit shared mode/ordered-gap codec; role overrides
    are the caller's existing Params.role entries and must also be paid.
    General marks accepts other source-defined mode rows/kernels separately.
    """
    def __init__(self,t0=(1,1,1),t1=(1,1),default=1,gaps=None,single=False):
        self.t0=tuple(t0);self.t1=tuple(t1);self.default=default;self.gaps={} if gaps is None else {k:v for k,v in gaps.items() if v!=default};self.single=bool(single)
        assert len(self.t0)==3 and len(self.t1)==2 and min((*self.t0,*self.t1,self.default,*self.gaps.keys(),*self.gaps.values()))>=0
        assert all(isinstance(v,int) for v in (*self.t0,*self.t1,self.default,*self.gaps.keys(),*self.gaps.values()))
    def wire(self):
        return b'MRK1'+bytes([self.single])+b''.join(put(v) for v in (*self.t0,*self.t1,self.default,len(self.gaps)))+b''.join(put(k)+put(v) for k,v in sorted(self.gaps.items()))
    @classmethod
    def read(cls,w):
        assert w[:4]==b'MRK1' and w[4] in (0,1);p=5;a=[]
        for _ in range(7):v,p=get(w,p);a.append(v)
        g={}
        for _ in range(a[6]):k,p=get(w,p);v,p=get(w,p);g[k]=v
        z=cls(a[:3],a[3:5],a[5],g,bool(w[4]));assert p==len(w) and z.wire()==w;return z
    def kernel(self,n):
        return {(u,v):self.gaps.get(v-u,self.default) for u in range(n+1) for v in range(u,n+1) if self.gaps.get(v-u,self.default)}
    def construct(self,query,segments,params,name,stop=1,**caps):
        """segments=(p,q,raw path mass,copy?); name(a,b) returns exact
        source identity of query substring, or None if ineligible."""
        q=bytes(query);n=len(q);F0=bounds(q,params.tok);L={};R={}
        for a in range(n):
            for b in range(a+1,n+1):
                k=name(a,b)
                if k is not None:
                    L[a,b]={k:params.role(4,F0[a],b-a,F0[b])}
                    R[a,b]={k:params.role(5,F0[a],b-a,F0[b])}
        E=[Segment(a,b,F(w),copy,self.t0,self.t1) for a,b,w,copy in segments]
        return marks(n,E,L,R,self.kernel(n),stop,self.single,**caps)

