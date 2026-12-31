"""Training-only normalized recognition for changed latent state spaces.
Exact variational paid objective; per-visit independent clone channels;
proper causal deployed LST1 model has no recognition side input.
"""
from pretrain_architecture_structural_em_20261231 import *
from collections import defaultdict,Counter
from fractions import Fraction as F

class Recognition:
    """One fixed old causal model, fixed raw documents, fixed parent map.
    R conditioned on whole observed raw doc, current old state/time, only at
    training. Distinct raw docs may have multiplicity; exact posterior shared.
    """
    def __init__(self,old,docs,parent,R=None):
        self.old=old;self.docs=tuple(docs.items());self.parent=tuple(parent);self.m=len(parent);self.K=old.K
        assert set(parent)==set(range(old.n))
        self.groups=[tuple(i for i,p in enumerate(parent) if p==s) for s in range(old.n)]
        self.st=[];self.keys=[];self.R={};self.old_score=defaultdict(F);self.multiplicity=sum(docs.values())
        self.pi=[F(0)]*self.m;self.rows=[[F(0)]*(self.K*self.m) for _ in range(self.m)]
        self.route_score=defaultdict(F);self.count_edits=0
        for d,(w,mult) in enumerate(self.docs):
            y=old.ids(w);f,b,Z=fb(old,y)
            gamma=[[F(mult*f[t][s]*b[t][s],Z) for s in range(old.n)] for t in range(len(y)+1)]
            xi=[[[F(mult*f[t][s]*old.T[x][s][u]*b[t+1][u],Z) for u in range(old.n)] for s in range(old.n)] for t,x in enumerate(y)]
            for t,mat in enumerate(xi):
                assert [sum(row) for row in mat]==gamma[t]
                assert [sum(mat[s][u] for s in range(old.n)) for u in range(old.n)]==gamma[t+1]
            self.st.append((y,gamma,xi))
            for t,g in enumerate(gamma):
                for s,wgt in enumerate(g):
                    if not wgt:continue
                    k=d,t,s;self.keys.append(k);law=((self.groups[s][0],F(1)),) if R is None else tuple(R(d,t,s,self.groups[s]))
                    self.check_law(s,law);self.R[k]=law
                    for j,p in law:
                        if p:addterm(self.route_score,wgt*p,p)
                    if t==0:
                        addterm(self.old_score,wgt,F(old.pi[s],old.D))
                        for j,p in law:self.pi[j]+=wgt*p
            for t,x in enumerate(y):
                for s,row in enumerate(xi[t]):
                    for u,wgt in enumerate(row):
                        if wgt:
                            addterm(self.old_score,wgt,F(old.T[x][s][u],old.D))
                            self.add_edge(x,wgt,self.R[d,t,s],self.R[d,t+1,u])
        self.raw_bytes=sum(len(w)*mult for w,mult in self.docs)
        self.validate()
    def check_law(self,s,law):
        assert len({i for i,p in law})==len(law) and all(i in self.groups[s] and p>=0 for i,p in law) and sum(p for i,p in law)==1
    def add_edge(self,x,w,A,B):
        for i,p in A:
            for j,q in B:
                if w*p*q:
                    self.rows[i][x*self.m+j]+=w*p*q;self.count_edits+=1
    def validate(self):
        assert sum(self.pi)==self.multiplicity and min(self.pi)>=0 and all(min(row)>=0 for row in self.rows)
        assert sum(sum(row) for row in self.rows)==self.raw_bytes
    def reference_score(self):return dict(termdiff(self.old_score,{p:-x for p,x in self.route_score.items()}))
    def paid(self,Q):
        assert Q.a==self.old.a and Q.n==self.m
        v=complete_score(Q,(self.pi,self.rows))
        if v is None:return None
        S=defaultdict(F,termdiff(v,self.reference_score()));S[2]-=8*(len(Q.pack())-len(self.old.pack()));return dict(S)
    def edit(self,key,law):
        d,t,s=key;y,gamma,xi=self.st[d];old=self.R[key];self.check_law(s,law)
        w=gamma[t][s]
        for i,p in old:
            if p:addterm(self.route_score,-w*p,p)
        for i,p in law:
            if p:addterm(self.route_score,w*p,p)
        if t==0:
            for i,p in old:self.pi[i]-=w*p
            for i,p in law:self.pi[i]+=w*p
        if t>0:
            x=y[t-1]
            for r in range(self.old.n):
                q=xi[t-1][r][s]
                if q:
                    A=self.R[d,t-1,r]
                    self.add_edge(x,-q,A,old);self.add_edge(x,q,A,law)
        if t<len(y):
            x=y[t]
            for u,q in enumerate(xi[t][s]):
                if q:
                    B=self.R[d,t+1,u]
                    self.add_edge(x,-q,old,B);self.add_edge(x,q,law,B)
        self.R[key]=tuple(law)
    def coefficients(self,Q,key):
        """Unnormalized expected log-Q coefficient per clone i, with exact
        old posterior edge occupancies. Forbidden zero Q support omitted."""
        d,t,s=key;y,gamma,xi=self.st[d];a={};D=Q.D
        for i in self.groups[s]:
            v=defaultdict(F);feasible=True
            if t==0:
                if Q.pi[i]:addterm(v,gamma[t][s],F(Q.pi[i],D))
                else:feasible=False
            if t>0:
                x=y[t-1]
                for r in range(self.old.n):
                    w=xi[t-1][r][s]
                    if not w:continue
                    for j,p in self.R[d,t-1,r]:
                        if not p:continue
                        q=Q.T[x][j][i]
                        if not q:feasible=False;break
                        addterm(v,w*p,F(q,D))
            if t<len(y):
                x=y[t]
                for u,w in enumerate(xi[t][s]):
                    if not w:continue
                    for j,p in self.R[d,t+1,u]:
                        if not p:continue
                        q=Q.T[x][i][j]
                        if not q:feasible=False;break
                        addterm(v,w*p,F(q,D))
            if feasible:a[i]=dict(v)
        return a,gamma[t][s]
    def optimize_coord(self,Q,key,tickets,prepared=None):
        """Global exact discrete coordinate optimum via concave entropy
        marginal. Valid finite starting objective required; no zero-support
        label can receive mass. Recognition tickets not deployed."""
        assert tickets>=1;A,w=self.coefficients(Q,key) if prepared is None else prepared
        if not A:return None
        k={i:0 for i in A}
        def margin(i):
            v=defaultdict(F,A[i]);r=k[i]
            if r:addterm(v,w*r,F(r))
            addterm(v,-w*(r+1),F(r+1))
            return v
        for _ in range(tickets):
            j=None;z=None
            for i in A:
                v=margin(i)
                if j is None or sign(termdiff(v,z))>0:j=i;z=v
            k[j]+=1
        return tuple((i,F(n,tickets)) for i,n in k.items() if n)
    def local_delta(self,Q,key,new,prepared=None):
        """Exact changed objective from two adjacent factors and entropy;
        no global complete-data replay or row-count rescoring."""
        A,w=self.coefficients(Q,key) if prepared is None else prepared
        old=dict(self.R[key]);new=dict(new);out=defaultdict(F)
        if any(i not in A for i,p in list(old.items())+list(new.items()) if p):return None
        for i in set(old)|set(new):
            d=new.get(i,F(0))-old.get(i,F(0))
            if d:
                for p,c in A[i].items():out[p]+=d*c
        for i,p in old.items():
            if p:addterm(out,w*p,p)
        for i,p in new.items():
            if p:addterm(out,-w*p,p)
        return {p:v for p,v in out.items() if v}
    def sweep(self,Q,tickets):
        """Exact monotone coordinate pass with local score delta only.
        Accept strict paid improvement, leave ties unchanged."""
        n=0
        if self.paid(Q) is None:return {'status':'infeasible_start'}
        for key in self.keys:
            if len(self.groups[key[2]])==1:continue
            old=self.R[key];prepared=self.coefficients(Q,key)
            new=self.optimize_coord(Q,key,tickets,prepared)
            if new is None or new==old:continue
            delta=self.local_delta(Q,key,new,prepared)
            if delta is not None and sign(delta)>0:self.edit(key,new);n+=1
        self.validate();return {'status':'complete','accepted':n}
    def mstep(self,widths):
        best=None
        for b in widths:
            q=candidate_from_counts(self.old.a,b,(self.pi,self.rows))
            if q is None:continue
            v=self.paid(q)
            if best is None or sign(termdiff(v,best[1]))>0:best=(q,v)
        return best
    def alternate(self,Q,widths,tickets,max_sweeps=None,dp_limits=None):
        """Finite monotone paid surrogate coordinate search. Strict acceptance;
        exact state/precision menu, not global latent recognition optimum."""
        t=0;trace=[]
        if self.paid(Q) is None:return {'status':'infeasible_start'}
        while max_sweeps is None or t<max_sweeps:
            start=self.paid(Q);m=self.mstep(widths);changed=False
            if m is not None and sign(termdiff(m[1],start))>0:Q=m[0];changed=True
            r=self.sweep(Q,tickets) if dp_limits is None else choose_recognition_update(self,Q,tickets,*dp_limits)
            # Compact trace; full DP route and prime map are not needed after commit.
            improved=bool(r.get('accepted',0) or r.get('improved',False) or r.get('result',{}).get('accepted',0))
            trace.append((changed,{k:v for k,v in r.items() if k not in ('R','paid')}))
            t+=1
            if r.get('status')=='no_finite_grid_recognition':return {'status':'recognition_grid_infeasible','Q':Q,'trace':trace}
            if not changed and not improved:return {'status':'no_improving_declared_moves','Q':Q,'trace':trace}
        return {'status':'budget','Q':Q,'trace':trace}
    def information(self,prec=30):
        """Exact interval for predictive gains and recognition penalties,
        with whole-doc/time context U; no entropy estimate from normalized
        retained paths. For each old source state, outgoing B includes y,target.
        """
        J=[defaultdict(F) for _ in range(self.old.n)]
        initial=defaultdict(F);route_in=F(0);route_start=defaultdict(F);route_trans=defaultdict(F)
        for d,(y,gamma,xi) in enumerate(self.st):
            for s,w in enumerate(gamma[0]):
                if w:
                    for i,p in self.R[d,0,s]:
                        if p:initial[s,i]+=w*p;addterm(route_start,w*p,p)
            for t,x in enumerate(y):
                for s,row in enumerate(xi[t]):
                    for u,w in enumerate(row):
                        if not w:continue
                        for j,q in self.R[d,t+1,u]:
                            if not q:continue
                            addterm(route_trans,w*q,q)
                            for i,p in self.R[d,t,s]:
                                if p:J[s][i,(x,u),j]+=w*p*q
        def isum(ps):
            l=u=F(0)
            for c,p in ps:
                if c:
                    a,b=log2_i(p,prec);l+=min(c*a,c*b);u+=max(c*a,c*b)
            return l,u
        mi=[];entropy=[]
        for row in J:
            I=defaultdict(F);B=defaultdict(F);IB=defaultdict(F);N=sum(row.values())
            for (i,b,j),w in row.items():I[i]+=w;B[b]+=w;IB[i,b]+=w
            mi.extend((w,w*N/(I[i]*B[b])) for (i,b),w in IB.items())
            entropy.extend((-w,w/IB[i,b]) for (i,b,j),w in row.items())
        pred=isum(mi);cond=isum(entropy)
        # H(J|I,B) - E H(Rnext)
        a,b=interval(route_trans,prec);pen=(cond[0]+a,cond[1]+b)
        S=defaultdict(F)
        for (s,i),w in initial.items():S[s]+=w
        ent0=isum((-w,w/S[s]) for (s,i),w in initial.items());a,b=interval(route_start,prec);p0=(ent0[0]+a,ent0[1]+b)
        gain=(pred[0]-pen[1]-p0[1],pred[1]-pen[0]-p0[0])
        return {'prediction':pred,'transition_penalty':pen,'start_penalty':p0,'continuous_gain':gain}

def add_scores(*scores):
    z=defaultdict(F)
    for row in scores:
        for p,v in row.items():z[p]+=v
    return {p:v for p,v in z.items() if v}

def grid_laws(group,D):
    return tuple(tuple((i,F(n,D)) for i,n in zip(group,comp_unrank(k,D,len(group))) if n)
                 for k in range(comb(D+len(group)-1,len(group)-1)))

def recognition_plan(R,tickets):
    """Exact named layer/transition work before any grid materialization."""
    sizes=[];nodes=edges=0;peak_layer=0
    for y,gamma,xi in R.st:
        M=[math.prod(comb(tickets+len(R.groups[s])-1,len(R.groups[s])-1)
                     for s,w in enumerate(row) if w) for row in gamma]
        sizes.append(M);nodes+=sum(M);edges+=sum(a*b for a,b in zip(M,M[1:]));peak_layer=max(peak_layer,max(M))
    return {'nodes':nodes,'edges':edges,'peak_layer':peak_layer,'sizes':sizes}

def exact_recognition_dp(R,Q,tickets,max_nodes=None,max_edges=None,commit=True):
    """Exact globally optimal product-grid recognition at fixed causal Q.
    The grid variable is a joint *assignment of per-old-state distributions*
    per raw time. Adjacent factors + node entropies give a chain DP.
    Cap on named grid nodes/edges only, not total arithmetic bits/RSS.
    """
    assert tickets>=1 and Q.n==R.m and Q.a==R.old.a
    plan=recognition_plan(R,tickets)
    if (max_nodes is not None and plan['nodes']>max_nodes) or (max_edges is not None and plan['edges']>max_edges):
        return {'status':'unresolved_cap','plan':plan}
    from itertools import product
    total={};new={};law_cache={}
    for d,(y,gamma,xi) in enumerate(R.st):
        def layer(t):
            s=[s for s,w in enumerate(gamma[t]) if w]
            for j in s:
                if j not in law_cache:law_cache[j]=grid_laws(R.groups[j],tickets)
            return tuple(dict(zip(s,v)) for v in product(*(law_cache[j] for j in s)))
        def node(t,c):
            z=defaultdict(F)
            for s,law in c.items():
                w=gamma[t][s]
                for i,p in law:
                    if not p:continue
                    addterm(z,-w*p,p)
                    if t==0:
                        if not Q.pi[i]:return None
                        addterm(z,w*p,F(Q.pi[i],Q.D))
            return dict(z)
        def edge(t,A,B):
            z=defaultdict(F);x=y[t]
            for s,row in enumerate(xi[t]):
                for u,w in enumerate(row):
                    if not w:continue
                    for i,p in A[s]:
                        if not p:continue
                        for j,q in B[u]:
                            if not q:continue
                            k=Q.T[x][i][j]
                            if not k:return None
                            addterm(z,w*p*q,F(k,Q.D))
            return dict(z)
        layers=[layer(t) for t in range(len(gamma))]
        v=[node(0,c) for c in layers[0]];back=[]
        for t in range(len(y)):
            prev=layers[t];nxt=layers[t+1];nv=[];bp=[]
            for c in nxt:
                nc=node(t+1,c);best=None;jbest=None
                for j,a in enumerate(prev):
                    if v[j] is None:continue
                    z=edge(t,a,c)
                    if z is None:continue
                    u=add_scores(v[j],z,nc)
                    if best is None or sign(termdiff(u,best))>0:best=u;jbest=j
                nv.append(best);bp.append(jbest)
            v=nv;back.append(bp)
        best=None;jbest=None
        for j,z in enumerate(v):
            if z is not None and (best is None or sign(termdiff(z,best))>0):best=z;jbest=j
        if best is None:return {'status':'no_finite_grid_recognition','plan':plan}
        total=add_scores(total,best)
        for t in range(len(gamma)-1,-1,-1):
            for s,r in layers[t][jbest].items():new[d,t,s]=r
            if t:jbest=back[t-1][jbest]
    # DP optimizes log Q - log recognition; old reference and CP constant.
    z=defaultdict(F,termdiff(total,R.old_score));z[2]-=8*(len(Q.pack())-len(R.old.pack()));paid=dict(z)
    old=R.paid(Q);improved=(old is None or sign(termdiff(paid,old))>0)
    if commit and improved:
        for k,a in new.items():
            if a!=R.R[k]:R.edit(k,a)
        R.validate();assert sign(termdiff(R.paid(Q),paid))==0
    return {'status':'exact_grid','paid':paid,'R':new,'improved':improved,'plan':plan}

def choose_recognition_update(R,Q,tickets,max_nodes,max_edges):
    """Select exact grid DP if actual problem fits named budget; otherwise
    exact monotone coordinate fallback. Cap exhaustion is not an optimum."""
    p=recognition_plan(R,tickets)
    if p['nodes']<=max_nodes and p['edges']<=max_edges:
        return exact_recognition_dp(R,Q,tickets,max_nodes,max_edges,True)
    return {'status':'coordinate_only','plan':p,'result':R.sweep(Q,tickets)}

