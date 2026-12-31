"""Exact weighted path marks and tied all-use credit. Standard library only."""
from collections import defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd, lcm, comb
from time import monotonic

class Refused(RuntimeError): pass

class Budget:
    """Named logical work/record accounting, not a hard wall/RSS/limb cap."""
    def __init__(self, work=None, records=None, deadline=None):
        self.wcap=work; self.rcap=records; self.deadline=deadline
        self.work=0; self.peak_records=0
    def take(self,n=1,records=0):
        self.work+=n; self.peak_records=max(self.peak_records,records)
        if self.wcap is not None and self.work>self.wcap: raise Refused("work")
        if self.rcap is not None and self.peak_records>self.rcap: raise Refused("records")
        if self.deadline is not None and monotonic()>self.deadline: raise Refused("deadline")

def q(x):
    if type(x) not in (int,F): raise ValueError("exact rational required")
    return F(x)

def proper(row):
    r=tuple(map(q,row))
    if not r or min(r)<0 or sum(r)!=1: raise ValueError("proper row")
    return r

def norm_sparse(row):
    """Canonical primitive integer weights, or empty no-path row."""
    z=defaultdict(F)
    for e,w in row:
        if type(e)!=int or e<0 or q(w)<0: raise ValueError("edge id or mass")
        z[e]+=q(w)
    z={e:w for e,w in z.items() if w}
    if not z: return ()
    d=lcm(*(v.denominator for v in z.values()))
    out=[(e,int(v*d)) for e,v in sorted(z.items())]
    g=gcd(*(v for _,v in out))
    return tuple((e,v//g) for e,v in out)

@dataclass(frozen=True)
class Edge:
    u:int
    v:int
    key:int
    w:F=F(1)
    alias:object=None

class PathDAG:
    """Finite DAG with source/terminal specified; terminal absorbing for paths."""
    def __init__(self,n,edges,s,t,B=None):
        B=B or Budget(); self.n=n; self.s=s; self.t=t
        if type(n)!=int or n<1 or not (0<=s<n and 0<=t<n): raise ValueError("vertices")
        self.edges=[]; self.out=[[] for _ in range(n)]; self.inc=[[] for _ in range(n)]
        for e in edges:
            B.take(records=n+len(self.edges)+1)
            if not (0<=e.u<e.v<n and e.key>=0 and type(e.key)==int and q(e.w)>0):
                raise ValueError("edge")
            if e.u==t: continue
            e=Edge(e.u,e.v,e.key,q(e.w),e.alias)
            i=len(self.edges); self.edges.append(e); self.out[e.u].append(i);self.inc[e.v].append(i)
        a=[F(0)]*n;b=[F(0)]*n
        mn=[None]*n;mx=[None]*n
        a[s]=F(1);mn[s]=mx[s]=0;b[t]=F(1)
        for u in range(n):
            for i in self.out[u]:
                B.take(records=6*n+len(self.edges))
                e=self.edges[i];a[e.v]+=a[u]*e.w
                if mn[u] is not None:
                    m=mn[u]+1;M=mx[u]+1
                    mn[e.v]=m if mn[e.v] is None else min(m,mn[e.v])
                    mx[e.v]=M if mx[e.v] is None else max(M,mx[e.v])
        for u in reversed(range(n)):
            for i in self.out[u]:
                B.take(records=6*n+len(self.edges))
                e=self.edges[i];b[u]+=e.w*b[e.v]
        self.a=a;self.b=b;self.Z=a[t];self.mn=mn;self.mx=mx
        self.live=tuple(i for i,e in enumerate(self.edges) if a[e.u] and b[e.v])
        self.L=mn[t] if mn[t]==mx[t] else None
        self.B=B
    @classmethod
    def shortest(cls,edges,s,t,B=None):
        """Directed multigraph raw edge worlds already fixed. All shortest paths."""
        B=B or Budget(); edges=tuple(edges); out=defaultdict(list); inc=defaultdict(list)
        # Original endpoints may be arbitrary hashable names, not IDs.
        for e in edges: 
            B.take(records=3*len(edges));out[e.u].append(e);inc[e.v].append(e)
        def dists(start,adj,reverse):
            d={start:0}; todo=deque([start])
            while todo:
                u=todo.popleft()
                for e in adj[u]:
                    B.take(records=3*len(edges)+len(d)+len(todo))
                    v=e.u if reverse else e.v
                    if v not in d: d[v]=d[u]+1;todo.append(v)
            return d
        d=dists(s,out,False)
        if t not in d:
            return cls(2,(),0,1,B)
        r=dists(t,inc,True);L=d[t]
        vertices=[v for v in d if v in r and d[v]+r[v]==L]
        vertices.sort(key=lambda v:d[v]); idx={v:i for i,v in enumerate(vertices)}
        ee=[Edge(idx[e.u],idx[e.v],e.key,e.w,e.alias) for e in edges
            if e.u in idx and e.v in idx and d[e.u]+1==d[e.v]]
        return cls(len(vertices),ee,idx[s],idx[t],B)
    def route(self,mode,B=None):
        """0 first, 1 last, 2 uniform edge OCCURRENCE conditional on path."""
        B=B or self.B
        if mode not in (0,1,2): raise ValueError("mode")
        if not self.Z or self.s==self.t: return ()
        z=defaultdict(F); n=self.n
        if mode<2 or self.L is not None:
            for i in self.live:
                e=self.edges[i];B.take(records=n+len(z)+len(self.edges))
                if mode==0 and e.u!=self.s or mode==1 and e.v!=self.t:continue
                z[e.key]+=self.a[e.u]*e.w*self.b[e.v]/(self.L if mode==2 else 1)
        else:
            # Exact length-conditioned convolution. No ratio of average lengths.
            A=[defaultdict(F) for _ in range(n)];D=[defaultdict(F) for _ in range(n)]
            A[self.s][0]=D[self.t][0]=F(1);nr=2
            for u in range(n):
                for i in self.out[u]:
                    e=self.edges[i]
                    if not self.a[u] or not self.b[e.v]:continue
                    for l,x in A[u].items():
                        if l+1 not in A[e.v]: nr+=1
                        B.take(records=nr+len(self.edges)+2*n)
                        A[e.v][l+1]+=x*e.w
            for u in reversed(range(n)):
                for i in self.out[u]:
                    e=self.edges[i]
                    if not self.a[u] or not self.b[e.v]:continue
                    for l,x in D[e.v].items():
                        if l+1 not in D[u]:nr+=1
                        B.take(records=nr+len(self.edges)+2*n)
                        D[u][l+1]+=x*e.w
            for i in self.live:
                e=self.edges[i]
                for l,x in A[e.u].items():
                    for k,y in D[e.v].items():
                        B.take(records=nr+len(self.edges)+2*n+len(z))
                        z[e.key]+=x*e.w*y/(l+1+k)
        if sum(z.values())!=self.Z: raise AssertionError("route conservation")
        return norm_sparse(z.items())
    def routes(self,B=None): return tuple(self.route(i,B) for i in range(3))
    def independent_alias_safe(self,k,omega,B=None):
        """Persistent same-state draws: exact support check for fixed depth.
        True means no two equal non-None alias occurrences can be jointly marked.
    None must explicitly certify an unshared occurrence, never an unknown identity.
        A false result is conservative refusal, not a proof all tied laws differ.
        """
        B=B or self.B
        if k<2:return True
        if self.L is None or len(omega)!=self.L:raise Refused("variable depth")
        by=defaultdict(list)
        for i in self.live:
            e=self.edges[i]
            if e.alias is not None and omega[self.mn[e.u]]:by[e.alias].append(i)
        # For each possible earlier occurrence, visit only reachable nodes;
        # repeated global alias on incomparable branches is harmless.
        total=sum(map(len,by.values()))
        for ids in by.values():
            if len(ids)<2:continue
            ids=sorted(ids,key=lambda i:self.edges[i].u)
            for a,i in enumerate(ids[:-1]):
                e=self.edges[i];reach={e.v};todo=[e.v]
                while todo:
                    u=todo.pop()
                    for j in self.out[u]:
                        v=self.edges[j].v
                        B.take(records=len(reach)+len(todo)+total)
                        if self.b[v] and v not in reach: reach.add(v);todo.append(v)
                if any(self.edges[j].u in reach for j in ids[a+1:]):return False
        return True

def zvec(n):return [F(0)]*n
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def addto(d,s,w=F(1)):
    for i,x in enumerate(s):d[i]+=w*x

class MarkBank:
    """Dedup normalized route priors and contexts, incremental exact edge edits.
    Output gradient is unconstrained d objective / d proper output row.
    No implicit independent raw-observation likelihood.
    """
    def __init__(self,contexts,B=None):
        B=B or Budget();self.B=B
        rows=[];rid={};sigs=[];sid={};ctx=[];inv=defaultdict(list)
        for rr in contexts:
            ids=[]
            for r in rr:
                r=norm_sparse(r); B.take(records=len(rows)+len(sigs)+len(ctx))
                if r not in rid:
                    j=len(rows);rid[r]=j;rows.append(r)
                    d=sum(w for e,w in r)
                    for e,w in r:inv[e].append((j,F(w,d)))
                ids.append(rid[r])
            if not ids or (sigs and len(ids)!=len(sigs[0])):raise ValueError("mode count")
            ids=tuple(ids)
            if ids not in sid:sid[ids]=len(sigs);sigs.append(ids)
            ctx.append(sid[ids])
        if not ctx: raise ValueError("empty contexts")
        self.rows=tuple(rows);self.sigs=tuple(sigs);self.ctx=tuple(ctx);self.inv=dict(inv)
        ri=defaultdict(list)
        for i,s in enumerate(self.sigs):
            for r in set(s):ri[r].append(i)
        self.si=dict(ri)
        self.current=None;self.candidate=None
    def run(self,E,g,B0,R=None,B=None):
        B=B or self.B;self.candidate=None
        E=tuple(map(proper,E));g=proper(g);B0=proper(B0)
        C=len(B0);H=len(E[0]) if E else C
        if any(len(x)!=H for x in E) or (self.inv and max(self.inv)>=len(E)):
            raise ValueError("edge rows")
        if R is None:
            if H!=C:raise ValueError("readout")
            R=tuple(tuple(F(i==j) for j in range(C)) for i in range(H))
        else:R=tuple(map(proper,R))
        if len(R)!=H or any(len(r)!=C for r in R) or len(g)!=len(self.sigs[0]):
            raise ValueError("readout or gate")
        old=self.current; nrows=len(self.rows);width=nrows*(H+C)+len(self.sigs)*C+len(E)*H
        if old is not None and len(old["E"])==len(E) and old["H"]==H:
            latent=list(old["latent"]);updates={}
            for e,(p,p0) in enumerate(zip(E,old["E"])):
                if p==p0:continue
                delta=[x-y for x,y in zip(p,p0)]
                for r,w in self.inv.get(e,()):
                    B.take(H,records=2*width)
                    if r not in updates:updates[r]=list(latent[r])
                    addto(updates[r],delta,w)
            changes=set()
            for r,x in updates.items():
                x=tuple(x)
                if x!=latent[r]:latent[r]=x;changes.add(r)
            dirty=len(changes)
        else:
            latent=[];dirty=nrows;changes=set(range(nrows))
            for row in self.rows:
                if not row:latent.append(None);continue
                v=zvec(H);d=sum(n for _,n in row)
                for e,n in row:
                    B.take(H,records=width);addto(v,E[e],F(n,d))
                latent.append(tuple(v))
        reuse=old is not None and old["C"]==C and old["H"]==H
        route=list(old["route"]) if reuse else [None]*nrows
        if not reuse or R!=old["R"]:changes.update(i for i,v in enumerate(latent) if v is not None)
        if not reuse or B0!=old["B"]:changes.update(i for i,v in enumerate(latent) if v is None)
        changed_routes=set()
        for i in changes:
            v=latent[i]
            x=B0 if v is None else None
            if v is not None:
                B.take(H*C,records=2*width)
                x=tuple(sum(v[h]*R[h][y] for h in range(H)) for y in range(C))
            if x!=route[i]:route[i]=x;changed_routes.add(i)
        dirty_sigs=set(range(len(self.sigs))) if (not reuse or g!=old["g"]) else {s for r in changed_routes for s in self.si.get(r,())}
        out=list(old["out"]) if reuse else [None]*len(self.sigs)
        changed_sigs=set()
        for i in dirty_sigs:
            s=self.sigs[i];r=zvec(C)
            for j,t in enumerate(s):B.take(C,records=2*width);addto(r,route[t],g[j])
            x=proper(r)
            if x!=out[i]:out[i]=x;changed_sigs.add(i)
        self.candidate=dict(E=E,g=g,B=B0,R=R,H=H,C=C,latent=tuple(latent),
                            route=tuple(route),out=tuple(out),dirty=dirty,dirty_routes=tuple(sorted(changed_routes)),
                            dirty_sigs=tuple(sorted(changed_sigs)))
        return tuple(out[i] for i in self.ctx)
    def changed_contexts(self):
        if self.candidate is None:raise Refused("no candidate")
        dirty=set(self.candidate["dirty_sigs"])
        return tuple(i for i,s in enumerate(self.ctx) if s in dirty)
    def commit(self):
        if self.candidate is None:raise Refused("no candidate")
        self.current=self.candidate;self.candidate=None
    def credit(self,G,candidate=False,B=None):
        B=B or self.B;S=self.candidate if candidate else self.current
        if S is None:raise Refused("no state")
        E,g,R,H,C=S["E"],S["g"],S["R"],S["H"],S["C"]
        G=tuple(tuple(map(q,r)) for r in G)
        if len(G)!=len(self.ctx) or any(len(r)!=C or min(r)<0 for r in G):raise ValueError("gradient")
        Sg=[zvec(C) for _ in self.sigs];Rg=[zvec(C) for _ in self.rows]
        eg=[zvec(H) for _ in E];rgrad=[zvec(C) for _ in R]
        gg=zvec(len(g));bg=zvec(C)
        width=len(E)*H+len(R)*C+len(self.sigs)*C+len(self.rows)*C+len(g)+C
        for i,r in zip(self.ctx,G):B.take(C,records=width);addto(Sg[i],r)
        for s,v in zip(self.sigs,Sg):
            for j,r in enumerate(s):
                B.take(2*C,records=width);addto(Rg[r],v,g[j]);gg[j]+=dot(v,S["route"][r])
        for i,(r,v) in enumerate(zip(self.rows,Rg)):
            if not r:addto(bg,v);continue
            B.take(2*H*C+len(r)*H,records=width)
            lg=[dot(v,row) for row in R]
            for h,a in enumerate(S["latent"][i]):addto(rgrad[h],v,a)
            d=sum(n for _,n in r)
            for e,n in r:addto(eg[e],lg,F(n,d))
        return dict(edge_adj=tuple(map(tuple,eg)),edge_counts=tuple(tuple(x*y for x,y in zip(a,b)) for a,b in zip(E,eg)),
                    route_grad=tuple(gg),route_counts=tuple(x*y for x,y in zip(g,gg)),
                    readout_grad=tuple(map(tuple,rgrad)),base_grad=tuple(bg))

def lexical_credit(edge_adj,profiles,rows):
    """Edge laws are exact mixture of lexical rows with input-derived weights."""
    rows=tuple(map(proper,rows))
    if not rows or any(len(x)!=len(rows[0]) for x in rows):raise ValueError("lexical rows")
    H=len(rows[0]);out=[zvec(H) for _ in rows]
    if len(edge_adj)!=len(profiles):raise ValueError("profiles")
    for gu,p in zip(edge_adj,profiles):
        gu=tuple(map(q,gu))
        if len(gu)!=H or min(gu)<0:raise ValueError("gradient")
        p=norm_sparse(p);d=sum(w for _,w in p)
        if not d:raise ValueError("empty profile")
        for f,w in p:
            if not 0<=f<len(rows):raise ValueError("profile id")
            addto(out[f],gu,F(w,d))
    return tuple(map(tuple,out))

def split_coefficients(bank,leaf_map,leaf_id,subset,g):
    """a,b subset/full old leaf exposure per context; no path re-evaluation."""
    g=proper(g); subset=set(subset);vals=[]
    if len(g)!=len(bank.sigs[0]):raise ValueError("mode")
    route=[]
    for r in bank.rows:
        d=sum(w for _,w in r)
        b=sum(w for e,w in r if leaf_map[e]==leaf_id)
        a=sum(w for e,w in r if leaf_map[e]==leaf_id and e in subset)
        route.append((F(a,d),F(b,d)) if d else (F(0),F(0)))
    for s in bank.sigs:
        vals.append(tuple(sum(g[j]*route[r][i] for j,r in enumerate(s)) for i in range(2)))
    return tuple(vals[i] for i in bank.ctx)

def split_invisible(ab):
    """Constant alpha/beta => no new continuous observable row family."""
    return len({a/b for a,b in ab if b})<=1

def split_law(old,ab,theta,p0,p1):
    theta,p0,p1=map(proper,(theta,p0,p1));out=[]
    if len(old)!=len(ab) or len(theta)!=len(p0) or len(theta)!=len(p1):raise ValueError("split shape")
    for r,(a,b) in zip(old,ab):
        if len(r)!=len(theta) or not 0<=a<=b<=1:raise ValueError("split")
        out.append(proper(tuple(x+(b-a)*(y-z)+a*(v-z) for x,y,v,z in zip(r,p0,p1,theta))))
    return tuple(out)

def event_upper(bank,changed,kappa,event):
    """Output event upper after pointwise <=kappa edge law change, fixed rest."""
    S=bank.current;kappa=q(kappa);event=set(event);changed=set(changed)
    if S is None or kappa<1:raise ValueError("state/cap")
    if any(not 0<=y<S["C"] for y in event):raise ValueError("event")
    rp=[sum(row[y] for y in event) for row in S["R"]];r=[]
    for rr in bank.rows:
        d=sum(w for _,w in rr)
        r.append(sum((F(w,d)*dot(S["E"][e],rp) for e,w in rr if e in changed),F(0)))
    out=[]
    for s,x in zip(bank.sigs,S["out"]):
        exposure=sum(S["g"][j]*r[i] for j,i in enumerate(s))
        out.append(min(F(1),sum(x[y] for y in event)+(kappa-1)*exposure))
    return tuple(out[i] for i in bank.ctx)

class MarkedFold:
    """Exact k selected ordered positions, independent draw at each mark.
    Path prior fixed independently of latent labels. Fixed positive depth.
    User supplies exact persistent alias identities (None means certified unshared),
    or explicitly declares independent use; unknown alias identity is out of scope.
    """
    def __init__(self,D,k,omega=None,persistent=False,B=None):
        B=B or D.B;self.B=B;self.D=D;self.k=k
        if D.L is None or not D.Z or D.L<1 or type(k)!=int or not 1<=k<=D.L:
            raise Refused("fixed nonempty depth and eligible mark count required")
        omega=tuple(map(q,omega if omega is not None else [1]*D.L))
        if len(omega)!=D.L or min(omega)<0 or sum(w>0 for w in omega)<k:raise ValueError("position prior")
        if persistent and not D.independent_alias_safe(k,omega,B):raise Refused("persistent alias frontier required")
        e=zvec(k+1);e[0]=F(1)
        for w in omega:
            for j in reversed(range(1,k+1)):e[j]+=w*e[j-1]
        self.omega=omega;self.Z=D.Z*e[k];self.state=None
    def run(self,E,K,R,B=None):
        B=B or self.B;D=self.D;k=self.k;self.state=None
        E=tuple(map(proper,E));R=tuple(map(proper,R))
        if not E or not R:raise ValueError("edge/readout")
        H=len(E[0]);C=len(R[0])
        if any(len(r)!=H for r in E) or len(R)!=H or any(len(r)!=C for r in R) or max(D.edges[i].key for i in D.live)>=len(E):
            raise ValueError("edge/readout")
        K=tuple(tuple(map(proper,a)) for a in K)
        if len(K)!=H or any(len(a)!=H or any(len(row)!=H for row in a) for a in K):raise ValueError("tensor")
        # f[u][0] scalar; f[u][j] vector for j>=1.
        width=D.n*(1+k*H);B.take(0,records=width)
        f=[[F(0)]+[zvec(H) for _ in range(k)] for _ in range(D.n)]
        f[D.s][0]=F(1)
        for u in range(D.n):
            for idx in D.out[u]:
                e=D.edges[idx];v=e.v
                if not D.a[u] or not D.b[v]:continue
                w=e.w;z=w*self.omega[D.mn[u]];p=E[e.key]
                f[v][0]+=w*f[u][0]
                for j in range(1,k+1):B.take(H,records=width);addto(f[v][j],f[u][j],w)
                B.take(H,records=width);addto(f[v][1],p,z*f[u][0])
                for j in range(1,k):
                    for a,aa in enumerate(f[u][j]):
                        if not aa:continue
                        for b,bb in enumerate(p):
                            if bb:B.take(H,records=width);addto(f[v][j+1],K[a][b],z*aa*bb)
        if sum(f[D.t][k])!=self.Z:raise AssertionError("mark mass")
        law=proper(tuple(sum(x*row[y] for x,row in zip(f[D.t][k],R))/self.Z for y in range(C)))
        self.state=(E,K,R,f,H,C)
        return law
    def credit(self,G,B=None):
        B=B or self.B;D=self.D;k=self.k
        if self.state is None:raise Refused("no fold")
        E,K,R,f,H,C=self.state;G=tuple(map(q,G))
        if len(G)!=C or min(G)<0:raise ValueError("gradient")
        width=2*D.n*(1+k*H)+len(E)*H+H**3+H*C;B.take(0,records=width)
        b=[[F(0)]+[zvec(H) for _ in range(k)] for _ in range(D.n)]
        b[D.t][k]=[dot(row,G)/self.Z for row in R]
        eg=[zvec(H) for _ in E];kg=[[zvec(H) for _ in range(H)] for _ in range(H)]
        rg=[[x*g/self.Z for g in G] for x in f[D.t][k]]
        for u in reversed(range(D.n)):
            for idx in D.out[u]:
                e=D.edges[idx];v=e.v
                if not D.a[u] or not D.b[v]:continue
                w=e.w;z=w*self.omega[D.mn[u]];p=E[e.key]
                b[u][0]+=w*b[v][0]
                for j in range(1,k+1):
                    B.take(H,records=width);addto(b[u][j],b[v][j],w)
                b[u][0]+=z*dot(p,b[v][1]);addto(eg[e.key],b[v][1],z*f[u][0])
                for j in range(1,k):
                    for a,aa in enumerate(f[u][j]):
                        for h,hh in enumerate(p):
                            B.take(H,records=width)
                            vdot=dot(K[a][h],b[v][j+1])*z
                            b[u][j][a]+=hh*vdot
                            eg[e.key][h]+=aa*vdot
                            addto(kg[a][h],b[v][j+1],z*aa*hh)
        return dict(edge_adj=tuple(map(tuple,eg)),kernel_adj=tuple(tuple(map(tuple,a)) for a in kg),
                    readout_grad=tuple(map(tuple,rg)))
