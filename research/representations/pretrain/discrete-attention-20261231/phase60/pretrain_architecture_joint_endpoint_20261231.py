
"""Exact ordered latent endpoint contraction for arbitrary source graph.
J=diag(D)+L M R^T, nonnegative rational mass, normalization includes
no-endpoint fallback. No literal pair expansion required.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter
from pretrain_architecture_raw_relation_fit_20261231 import Cap,inverse,components,mm,vm,dot

def positive(row):
    z={k:F(v) for k,v in row.items() if v}
    assert all(v>0 for v in z.values())
    return z
def add(out,row,w=F(1)):
    if w:
        for k,v in row.items():out[k]+=w*v
def dotd(a,b):
    if len(a)>len(b):a,b=b,a
    return sum(v*b.get(k,0) for k,v in a.items())
def overlap(a,b,w=None):
    if len(a)>len(b):a,b=b,a
    return sum(v*b.get(k,0)*(1 if w is None else w.get(k,1)) for k,v in a.items())
def take(D,A=None):
    return sum(v for k,v in D.items() if A is None or k in A)

class EndpointLaw:
    def __init__(self,D,L,M,R,Z=1):
        self.D=positive(D);self.L=tuple(map(positive,L));self.R=tuple(map(positive,R));self.M=positive(M);self.Z=F(Z)
        assert self.Z>0 and all(0<=i<len(self.L) and 0<=j<len(self.R) for i,j in self.M)
        self.ml=tuple(map(sumvals,self.L));self.mr=tuple(map(sumvals,self.R))
        self.total=sum(self.D.values())+sum(v*self.ml[i]*self.mr[j] for (i,j),v in self.M.items())
        assert 0<=self.total<=self.Z
        self.missing=self.Z-self.total
        self.activeL={i for i,j in self.M};self.activeR={j for i,j in self.M}
        self.starts=set().union(*(self.L[i] for i in self.activeL))
        self.targets=set().union(*(self.R[j] for j in self.activeR))
        self._dc=None
    def diagonals(self):
        if self._dc is None:
            D=defaultdict(F,self.D)
            for (i,j),v in self.M.items():
                a=self.L[i];b=self.R[j]
                if len(a)>len(b):a,b=b,a
                for k,x in a.items():
                    if k in b:D[k]+=v*x*b[k]
            self._dc=dict(D)
        return self._dc
    def diagmass(self,S=None):return take(self.diagonals(),S)
    def block(self,A=None,B=None):
        L=tuple(take(x,A) for x in self.L);R=tuple(take(x,B) for x in self.R)
        return sum(v for k,v in self.D.items() if (A is None or k in A) and (B is None or k in B))+sum(v*L[i]*R[j] for (i,j),v in self.M.items())
    def bounds(self,O,I=None,sigma=1):
        I=O if I is None else I;sig=F(sigma);assert 0<=sig<=1
        lo=self.diagmass();off=self.block(O,I)-self.diagmass(O&I)
        assert off>=0
        return lo,lo+sig*off
    def targetmass(self):
        D=defaultdict(F,self.D)
        for (i,j),v in self.M.items():add(D,self.R[j],v*self.ml[i])
        return dict(D)
    def pairs(self,max_products=None):
        w=sum(len(self.L[i])*len(self.R[j]) for i,j in self.M)
        if max_products is not None and w>max_products:raise Cap(('joint_pair_products',w))
        D=defaultdict(F,{(k,k):v for k,v in self.D.items()})
        for (i,j),v in self.M.items():
            for s,x in self.L[i].items():
                for t,y in self.R[j].items():D[s,t]+=v*x*y
        return dict(D)
    def probability(self,H,p_hit,p_fail,p_fallback=None):
        # H is UNNORMALIZED query joint hit mass; all raw answer laws proper.
        H=F(H);h,f=F(p_hit),F(p_fail);b=f if p_fallback is None else F(p_fallback)
        assert 0<=H<=self.total and min(h,f,b)>=0 and max(h,f,b)<=1
        return (H*h+(self.total-H)*f+self.missing*b)/self.Z
    def global_hit(self,g,sigma):
        sig=F(sigma);mass=sum(g.values());assert 0<=sig<1 and all(F(x)>=0 for x in g.values()) and mass<=1
        D=self.diagonals();T=self.targetmass()
        return sum(D.values())+sum((v-D.get(t,0))*sig*F(g.get(t,0))/(1-sig*(mass-F(g.get(t,0)))) for t,v in T.items())
def sumvals(row):return sum(row.values())

def index(rows):
    z=defaultdict(dict)
    for i,row in enumerate(rows):
        for k,v in row.items():
            if v:z[k][i]=F(v)
    return dict(z)
def project(factors,ids,w=None):
    R=[]
    for a in factors:
        z=defaultdict(F)
        for k,v in a.items():
            if k in ids:add(z,ids[k],v*(1 if w is None else w.get(k,1)))
        R.append(dict(z))
    return tuple(R)
def fold(L,M,R,left):
    if left:
        P=[defaultdict(F) for _ in R]
        for (i,j),v in M.items():add(P[j],L[i],v)
        return tuple(map(dict,P)),R
    P=[defaultdict(F) for _ in L]
    for (i,j),v in M.items():add(P[i],R[j],v)
    return L,tuple(map(dict,P))
def supports(Factors,idx):
    return tuple(set().union(*(idx.get(k,{}) for k in a)) for a in Factors)
def inner(a,T,b):
    return sum(x*T[i][j]*y for i,x in a.items() for j,y in b.items())

class Boundary:
    """U_i(s), S_j(t), T=(I-KG)^-1 K. Full original normalized source
    graph is represented; arbitrary nonnegative endpoint law separate."""
    def __init__(self,U,S,T):
        self.U=tuple(map(positive,U));self.S=tuple(map(positive,S));self.T=tuple(tuple(map(F,r)) for r in T)
        self.m=len(self.U);self.n=len(self.S)
        assert len(self.T)==self.m and all(len(r)==self.n for r in self.T) and all(v>=0 for r in self.T for v in r)
        self.u=index(self.U);self.s=index(self.S)
        self._den={}
    def den(self,t):
        a=self.u.get(t,{});b=self.s.get(t,{})
        # Signature quotient preserves Green diagonal; target identity
        # contribution still distinct, not merged into the graph flow.
        k=tuple(a.items()),tuple(b.items())
        if k not in self._den:self._den[k]=F(1)+inner(a,self.T,b)
        return self._den[k]
    def kernel(self,s,t):
        return (F(s==t)+inner(self.u.get(s,{}),self.T,self.s.get(t,{})))/self.den(t)
    def plan(self,J):
        U,S,m,n=self.u,self.s,self.m,self.n
        al=supports(J.L,U);br=supports(J.R,S)
        den=sum(len(U.get(t,{}))*len(S.get(t,{})) for t in J.targets)
        dmem=len(J.targets)+sum(len(U.get(t,{}))+len(S.get(t,{})) for t in J.targets)
        pl=sum(len(U.get(k,{})) for a in J.L for k in a)
        pr=sum(len(S.get(k,{})) for a in J.R for k in a)
        # Work proxy counts scalar accumulation/product term visits, not bigint limbs.
        ldu=tuple(sum(len(U.get(k,{})) for k in a) for a in J.L)
        rds=tuple(sum(len(S.get(k,{})) for k in a) for a in J.R)
        direct=sum(len(J.L[i])*len(J.R[j])+ldu[i]*rds[j] for i,j in J.M)
        base=den+pl+pr+sum(min(len(J.L[i]),len(J.R[j])) for i,j in J.M)
        mem=dmem+sum(map(len,al))+sum(map(len,br))
        C=[set() for _ in br];D=[set() for _ in al]
        for i,j in J.M:C[j].update(al[i]);D[i].update(br[j])
        # Exact support upper because all original factors nonnegative.
        return {
          'direct':(den+direct,dmem),
          'fold_left':(base+sum(len(al[i]) for i,j in J.M)+sum(len(c)*len(b) for c,b in zip(C,br)),mem+sum(map(len,C))),
          'fold_right':(base+sum(len(br[j]) for i,j in J.M)+sum(len(a)*len(d) for a,d in zip(al,D)),mem+sum(map(len,D))),
          'right_apply':(base+m*sum(map(len,br))+sum(len(al[i]) for i,j in J.M),mem+m*sum(bool(b) for b in br)),
          'left_apply':(base+n*sum(map(len,al))+sum(len(br[j]) for i,j in J.M),mem+n*sum(bool(a) for a in al))}
    def _weights(self,J):
        return {t:1/self.den(t) for t in J.targets}
    def _projections(self,J,w):
        return project(J.L,self.u),project(J.R,self.s,w)
    def _dc(self,J,w):
        return sum(v*overlap(J.L[i],J.R[j],w) for (i,j),v in J.M.items())
    def _applyR(self,B):
        return tuple({i:sum(self.T[i][j]*v for j,v in b.items()) for i in range(self.m)} if b else {} for b in B)
    def _applyL(self,A):
        return tuple({j:sum(self.T[i][j]*v for i,v in a.items()) for j in range(self.n)} if a else {} for a in A)
    def hit(self,J,mode='auto',max_work=None,max_cells=None):
        plans=self.plan(J)
        feasible=[(w,c,k) for k,(w,c) in plans.items() if (mode=='auto' or k==mode) and (max_work is None or w<=max_work) and (max_cells is None or c<=max_cells)]
        if not feasible:raise Cap(('joint_boundary',plans))
        work,cells,route=min(feasible)
        # Reset denominator cache to its named query scope; no free cross-query retention.
        self._den={}
        w=self._weights(J);base=sum(J.D.values());v=F(0)
        if route=='direct':
            for (i,j),k in J.M.items():
                for s,a in J.L[i].items():
                    for t,b in J.R[j].items():v+=k*a*b*(F(s==t)+inner(self.u.get(s,{}),self.T,self.s.get(t,{})))*w[t]
        else:
            A,B=self._projections(J,w);v=self._dc(J,w)
            if route.startswith('fold'):
                a,b=fold(A,J.M,B,route=='fold_left')
                v+=sum(inner(x,self.T,y) for x,y in zip(a,b))
            elif route=='right_apply':
                TB=self._applyR(B);v+=sum(k*dotd(A[i],TB[j]) for (i,j),k in J.M.items())
            else:
                AT=self._applyL(A);v+=sum(k*dotd(AT[i],B[j]) for (i,j),k in J.M.items())
        z=base+v;assert 0<=z<=J.total
        return dict(hit=z,route=route,work=work,cells=cells,den_signatures=len(self._den),plans=plans)
    def credits(self,J,pairs=None,keysL=None,keysR=None,max_cells=None,max_work=None):
        """All requested middle coefficients and L/R-entry derivatives.
        Dense all-pair source posterior is never constructed. No-copy
        diagonal D derivative is exactly one. External Z handled separately.
        """
        pairs=tuple(J.M) if pairs is None else tuple(set(pairs))
        KL=tuple(tuple(a) for a in J.L) if keysL is None else tuple(tuple(a) for a in keysL)
        KR=tuple(tuple(a) for a in J.R) if keysR is None else tuple(tuple(a) for a in keysR)
        assert len(KL)==len(J.L) and len(KR)==len(J.R)
        assert all(0<=i<len(J.L) and 0<=j<len(J.R) for i,j in pairs)
        # Structural upper for named output/projection/temporary slots; no
        # arbitrary literal-pair expansion. Caller may request sparse sets.
        cells=len(pairs)+sum(map(len,KL))+sum(map(len,KR))+4*self.m*len(J.L)+4*self.n*len(J.R)+self.m*len(J.R)+self.n*len(J.L)+len(J.targets)+sum(map(len,KL))+sum(map(len,KR))
        # Conservative operation visits include actual requested support joins.
        work=sum(len(self.u.get(t,{}))*len(self.s.get(t,{})) for t in set().union(*J.R,*KL,*KR))
        work+=sum(len(self.u.get(k,{})) for a in J.L for k in a)+sum(len(self.s.get(k,{})) for a in J.R for k in a)
        work+=len(J.M)*(self.m+self.n)+2*self.m*self.n*(len(J.L)+len(J.R))+sum(min(len(J.L[i]),len(J.R[j]))+max(self.m,self.n) for i,j in pairs)
        work+=sum(len(a)*(self.m+sum(i==k for k,j in J.M)) for i,a in enumerate(KL))+sum(len(a)*(self.n+sum(j==k for i,k in J.M)) for j,a in enumerate(KR))
        if (max_cells is not None and cells>max_cells) or (max_work is not None and work>max_work):raise Cap(('joint_credits',work,cells))
        self._den={};w={t:1/self.den(t) for t in J.targets|set().union(*J.R)}
        A,B=self._projections(J,w)
        # K_ij = L_i^T F R_j; choose cheaper projected matrix application.
        if self.m*sum(map(len,B))+sum(len(A[i]) for i,j in pairs)<=self.n*sum(map(len,A))+sum(len(B[j]) for i,j in pairs):
            TB=self._applyR(B);K={(i,j):overlap(J.L[i],J.R[j],w)+dotd(A[i],TB[j]) for i,j in pairs}
        else:
            AT=self._applyL(A);K={(i,j):overlap(J.L[i],J.R[j],w)+dotd(AT[i],B[j]) for i,j in pairs}
        # M-fold of projected opposite side for each local role derivative.
        C=[defaultdict(F) for _ in A];D=[defaultdict(F) for _ in B];ij=[[] for _ in A];ji=[[] for _ in B]
        for (i,j),v in J.M.items():add(C[i],B[j],v);add(D[j],A[i],v);ij[i].append((j,v));ji[j].append((i,v))
        TC=self._applyR(tuple(C));DT=self._applyL(tuple(D));gL={};gR={}
        for i,keys in enumerate(KL):
            for s in keys:gL[i,s]=sum(v*J.R[j].get(s,0) for j,v in ij[i])/self.den(s)+dotd(self.u.get(s,{}),TC[i])
        for j,keys in enumerate(KR):
            for t in keys:gR[j,t]=(sum(v*J.L[i].get(t,0) for i,v in ji[j])+dotd(DT[j],self.s.get(t,{})))/self.den(t)
        return dict(middle=K,left=gL,right=gR,work=work,cells=cells)

def scc_joint(names,A,d,J,sigma,mode='auto',max_work=None,max_cells=None):
    """Exact sparse fallback with shared SCC inverses, multiple RHS batched
    by declared memory; no independent target condition or pair materialization.
    A uses positional integer state ids, nonnegative raw edge weights, d
    original row degrees (possibly leaked mass). Missing endpoint names
    appended isolated; no renormalization.
    """
    names=list(names);assert len(names)==len(set(names))==len(A)==len(d)
    ix={k:i for i,k in enumerate(names)};A=list(map(positive,A));d=list(map(F,d));sig=F(sigma)
    assert 0<=sig<1 and all(0<=i<len(A) for row in A for i in row) and all(q>=sum(row.values()) for q,row in zip(d,A))
    for k in J.starts|J.targets:
        if k not in ix:ix[k]=len(names);names.append(k);A.append({});d.append(F(0))
    n=len(names);base=sum(J.D.values())
    if J.total==base or not sig:return dict(hit=J.diagmass(),route='scc_zero',work=0,cells=0)
    a=[F(0)]*n;b=[F(0)]*n
    for k in J.starts:a[ix[k]]=F(1)
    for k in J.targets:b[ix[k]]=F(1)
    C=components(A,a,b);ci={i:j for j,q in enumerate(C) for i in q};nn=len(ci)
    invwork=sum(len(q)**3 for q in C);invcells=sum(len(q)**2 for q in C);one=max((len(q)**2 for q in C),default=0)
    cross=sum(1 for i,j in ci.items() for t in A[i] if t in ci and ci[t]>j)
    visits=sum(len(A[i]) for i in ci);per=invcells+visits+nn
    R0=[]
    for left in (True,False):
        # Actual active factor count and structural combination support.
        moved=J.L if left else J.R;stay=J.R if left else J.L
        groups=defaultdict(set);w=0
        for i,j in J.M:
            p,q=(i,j) if left else (j,i);groups[q].update(moved[p]);w+=len(moved[p])
        ids=[q for q,S in groups.items() if S and stay[q]]
        r=len(ids);fmem=sum(len(groups[q])+len(stay[q]) for q in ids)
        if not r:continue
        # SCC outer rank batch (inverse repeated across batches); or store
        # all inverses, one RHS at a time. Named payload includes both
        # projected factor descriptors and worst-case dense flow slots.
        if max_cells is None:batch=r
        else:batch=min(r,max(0,(max_cells-fmem-one)//max(1,nn)))
        if batch:
            cells=fmem+one+batch*nn;work=w+((r+batch-1)//batch)*invwork+r*per
            if (mode in ('auto','batch')) and (max_work is None or work<=max_work):R0.append((work,cells,left,'batch',batch,r,ids))
        cells=fmem+invcells+nn;work=w+invwork+r*per
        if mode in ('auto','cache') and (max_cells is None or cells<=max_cells) and (max_work is None or work<=max_work):R0.append((work,cells,left,'cache',1,r,ids))
    if not R0:raise Cap(('joint_scc',invwork,invcells,one,nn,cross))
    work,cells,left,route,batch,r,ids=min(R0)
    selected=set(ids);P0={j:defaultdict(F) for j in ids}
    for (i,j),v in J.M.items():
        p,q=(i,j) if left else (j,i)
        if q in selected:add(P0[q],(J.L if left else J.R)[p],v)
    P,Q=(P0,J.R) if left else (J.L,P0)
    P=tuple({ix[k]:v for k,v in P[j].items() if ix[k] in ci} for j in ids)
    Q=tuple({ix[k]:v for k,v in Q[j].items() if ix[k] in ci} for j in ids)
    def inv(q):
        M=tuple(tuple(F(i==k)-(sig*A[i].get(k,0)/d[i] if d[i] else 0) for k in q) for i in q)
        return ((1/M[0][0],),) if len(q)==1 else inverse(M)
    cache=tuple(inv(q) for q in C) if route=='cache' else None;h=base;calls=0
    for a in range(0,r,batch):
        flows=[defaultdict(F,x) for x in P[a:a+batch]];right=Q[a:a+batch]
        for j,q in enumerate(C):
            W=cache[j] if cache is not None else inv(q)
            if cache is None:calls+=1
            for flow,rr in zip(flows,right):
                z=vm(tuple(flow.pop(i,F(0)) for i in q),W)
                for k,(i,v) in enumerate(zip(q,z)):
                    h+=rr.get(i,0)*v/W[k][k]
                    for t,g in A[i].items():
                        if d[i] and v and t in ci and ci[t]>j:flow[t]+=sig*v*g/d[i]
    if cache is not None:calls=len(C)
    assert 0<=h<=J.total
    return dict(hit=h,route='scc_'+route,fold='left' if left else 'right',rank_rhs=r,batch=batch,work=work,cells=cells,inversions=calls,components=len(C))

