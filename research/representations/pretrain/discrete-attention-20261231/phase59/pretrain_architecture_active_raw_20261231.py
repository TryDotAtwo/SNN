"""Exact all-byte-span source graph restricted ONLY by positive cue
bridge support (default zero). Inactive names never incident to any edge,
query spans/isolated identity mass retained. No tokenizer mask needed.
"""
from collections import defaultdict
from fractions import Fraction as F
from pretrain_architecture_relation_graph_20261231 import SAM
from pretrain_architecture_raw_relation_fit_20261231 import Params,Tok,bounds,dot,mm,vm,inverse,Cap,sparse_hit

class ActiveDoc:
    def __init__(self,source,query):
        self.source=bytes(source);self.query=bytes(query);self.N=len(source);self.sam=SAM(self.source);self.tok=Tok()
        self.F=bounds(self.source,self.tok);self.Q=bounds(self.query,self.tok);self.query_spans=[]
        for a in range(len(query)):
            s=0
            for b in range(a+1,len(query)+1):
                x=query[b-1]
                if s>=0:s=self.sam.go[s].get(x,-1)
                k=(0,s,b-a) if s>=0 else (1,query[a:b])
                self.query_spans.append((a,b,k))
        self.qcache={}
    def prior(self,P):
        key=tuple(sorted((k,v) for k,v in P.roles.items() if k[0]>=4))
        if key in self.qcache:return self.qcache[key]
        a=defaultdict(int);b=defaultdict(int)
        for p,q,k in self.query_spans:
            a[k]+=P.role(4,self.Q[p],q-p,self.Q[q]);b[k]+=P.role(5,self.Q[p],q-p,self.Q[q])
        x=sum(a.values());y=sum(b.values())
        if not x or not y:z=({}, {})
        else:z=({k:F(v,x) for k,v in a.items() if v},{k:F(v,y) for k,v in b.items() if v})
        self.qcache[key]=z;return z
    def same(self,P):
        a,b=self.prior(P);return sum(x*b.get(k,0) for k,x in a.items())
    def occurrences(self,g):
        if not g:
            for p in range(1,self.N):yield p,p
        else:
            p=self.source.find(g,1)
            while p>=0 and p+len(g)<self.N:
                yield p,p+len(g);p=self.source.find(g,p+1)
    def prepare(self,P,max_incidence=None,max_join_products=None,max_edge_products=None):
        assert P.mode==0 and not P.tok.merges and P.default==0
        jobs=[];L=set();R=set()
        for (r,g),q in P.cues.items():
            v=P.gap(r,g)
            if not v:continue
            for p,z in self.occurrences(g):
                a,b=((r,p),(r,z)) if r==0 else ((r,z),(r,p))
                jobs.append((a,b,v));L.add(a);R.add(b)
        m=tuple(sorted(L));n=tuple(sorted(R));mi={k:i for i,k in enumerate(m)};ni={k:i for i,k in enumerate(n)}
        upper=sum(p if r==0 else self.N-p for r,p in m)+sum(self.N-p if r==0 else p for r,p in n)
        if max_incidence is not None and upper>max_incidence:raise Cap(('active_incidence',upper))
        def row(r,p,source):
            end=(r==0)==source
            ids=self.sam.endkeys(p) if end else self.sam.startkeys(p)
            role=2*r+int(not source);V={}
            for s,l in ids:
                q=P.role(role,self.F[p],l)
                if q:V[0,s,l]=F(q)
            return V
        E=tuple(row(r,p,True) for r,p in m);S=tuple(row(r,p,False) for r,p in n)
        W=defaultdict(F)
        for a,b,w in jobs:
            i=mi[a];j=ni[b]
            if E[i] and S[j]:W[i,j]+=w
        T=tuple(sum(row.values()) for row in S);z=[F(0)]*len(E)
        for (i,j),w in W.items():z[i]+=w*T[j]
        d=defaultdict(F);A=defaultdict(list);B=defaultdict(list)
        for i,row in enumerate(E):
            if z[i]:
                for k,q in row.items():d[k]+=q*z[i]
        U=[]
        for i,row in enumerate(E):
            a={k:q/d[k] for k,q in row.items() if d[k]};U.append(a)
            for k,q in a.items():A[k].append((i,q))
        for j,row in enumerate(S):
            for k,q in row.items():B[k].append((j,q))
        a,b=self.prior(P);Gwork=sum(len(A[k])*len(B.get(k,())) for k in A);J=sum(len(E[i])*len(S[j]) for i,j in W)
        return ActiveGraph(tuple(U),S,dict(W),dict(d),dict(A),dict(B),a,b,P.sigma,upper,J,Gwork,max_join_products,max_edge_products)

class ActiveGraph:
    def __init__(self,U,S,W,d,A,B,a,b,sigma,inc,J,Gwork,max_join,max_edges):
        self.U,self.S,self.W,self.d,self.A,self.B,self.a,self.b,self.sigma=U,S,W,d,A,B,a,b,sigma
        self.inc=inc;self.J=J;self.Gwork=Gwork;self.max_join=max_join;self.max_edges=max_edges
        self.m=len(U);self.n=len(S);self.same=sum(v*b.get(k,0) for k,v in a.items())
        self.au=tuple(sum(a.get(k,0)*v for k,v in row.items()) for row in U);self.sb=tuple(sum(b.get(k,0)*v for k,v in row.items()) for row in S)
    def plan(self):
        m,n=self.m,self.n;p=min(m,n)
        # Actual named boundary construction + local inverse proxy.
        boundary=self.Gwork+p*p*max(m,n)+p**3+len(self.b)*m*n
        names=len(self.d.keys()|self.B.keys()|self.a.keys()|self.b.keys())
        return dict(incidence=self.inc,edge_products=self.J,join_products=self.Gwork,source_coords=m,target_coords=n,names=names,boundary_proxy=boundary,
          name_upper_proxy=self.J+names**3,solve_cells=p*p,factor_cells=3*m*n)
    def direct(self):
        q=sum(w*self.au[i]*self.sb[j] for (i,j),w in self.W.items());r=F(0)
        both=self.a.keys()&self.b.keys()
        for (i,j),w in self.W.items():
            r+=w*sum(self.a[k]*self.b[k]*self.U[i].get(k,0)*self.S[j].get(k,0) for k in both)
        h=self.same+self.sigma*(q-r);assert 0<=h<=1;return h
    def global_hit(self):
        den=sum(self.d.values())
        if not den:return self.same
        # raw E totals reconstruct U_i(X) d(X), only rows with active
        # positive bridge; inactive zero-degree rows no outgoing mass.
        tot=tuple(sum(q*self.d[k] for k,q in row.items()) for row in self.U)
        g=defaultdict(F)
        for (i,j),w in self.W.items():
            for k in self.b:
                if k in self.S[j]:g[k]+=w*tot[i]*self.S[j][k]/den
        return self.same+sum(v*(1-self.a.get(k,0))*self.sigma*g[k]/(1-self.sigma*(1-g[k])) for k,v in self.b.items())
    def lifted(self,max_solve_cells=None,max_solve_proxy=None,max_factor_cells=None):
        if not self.W or not self.a or not self.b or not self.sigma:return dict(hit=self.same,route='zero',work=0)
        plan=self.plan();m,n=self.m,self.n;p=min(m,n)
        if (max_solve_cells is not None and p*p>max_solve_cells) or (max_solve_proxy is not None and plan['boundary_proxy']>max_solve_proxy) or (max_factor_cells is not None and plan['factor_cells']>max_factor_cells) or (self.max_join is not None and self.Gwork>self.max_join):raise Cap(('active_boundary',plan))
        G=[[F(0)]*m for _ in range(n)]
        for k,E in self.A.items():
            for j,s in self.B.get(k,()):
                for i,e in E:G[j][i]+=s*e
        G=tuple(map(tuple,G));K=tuple(tuple(self.sigma*self.W.get((i,j),0) for j in range(n)) for i in range(m))
        if m<=n:
            Q=mm(K,G);N=inverse(tuple(tuple(F(i==j)-x for j,x in enumerate(row)) for i,row in enumerate(Q)));T=mm(N,K)
        else:
            Q=mm(G,K);N=inverse(tuple(tuple(F(i==j)-x for j,x in enumerate(row)) for i,row in enumerate(Q)));T=mm(K,N)
        h=F(0);cache={}
        for k,v in self.b.items():
            y=tuple(self.S[j].get(k,0) for j in range(n))
            if not any(y):h+=v*self.a.get(k,0);continue
            if y not in cache:cache[y]=tuple(dot(row,y) for row in T)
            z=cache[y];u=tuple(row.get(k,0) for row in self.U)
            h+=v*(self.a.get(k,0)+dot(self.au,z))/(1+dot(u,z))
        assert 0<=h<=1
        return dict(hit=h,route='active_boundary',work=plan['boundary_proxy'])
    def sparse(self,max_solve_cells=None,max_solve_proxy=None):
        if self.max_edges is not None and self.J>self.max_edges:raise Cap(('active_edge_products',self.J))
        K=tuple(sorted(self.d.keys()|self.B.keys()|self.a.keys()|self.b.keys()));ids={k:i for i,k in enumerate(K)};n=len(K)
        A=[defaultdict(F) for _ in K];d=[self.d.get(k,F(0)) for k in K]
        for (i,j),w in self.W.items():
            for x,a in self.U[i].items():
                for y,b in self.S[j].items():A[ids[x]][ids[y]]+=a*self.d[x]*w*b
        z=dict(A=tuple(dict(row) for row in A),d=tuple(d),a=tuple(self.a.get(k,F(0)) for k in K),b=tuple(self.b.get(k,F(0)) for k in K))
        t=sparse_hit(z,type('P',(),{'sigma':self.sigma})(),'multi',max_solve_cells,max_solve_proxy)
        return dict(hit=t['hit'],route='active_scc',work=self.J+t['solve_proxy'])
    def multi(self,max_solve_cells=None,max_solve_proxy=None,max_factor_cells=None,allow_sparse=True):
        if not self.W or not self.a or not self.b or not self.sigma:return dict(hit=self.same,route='zero',work=0)
        p=self.plan();prefer_sparse=allow_sparse and p['name_upper_proxy']<p['boundary_proxy']
        order=('sparse','boundary') if prefer_sparse else ('boundary','sparse') if allow_sparse else ('boundary',)
        for k in order:
            try:
                return self.sparse(max_solve_cells,max_solve_proxy) if k=='sparse' else self.lifted(max_solve_cells,max_solve_proxy,max_factor_cells)
            except Cap:pass
        raise Cap(('active_no_route',p))

