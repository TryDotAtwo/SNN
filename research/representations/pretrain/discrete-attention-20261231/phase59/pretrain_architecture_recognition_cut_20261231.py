"""Exact signed graph-cut backend for binary-clone trained recognition.
All capacities are rational linear combinations of logarithms of primes;
unique factorization + directed intervals give exact comparisons.
Old posterior fixed. No inference-side recognition or corpus.
"""
from pretrain_architecture_recognition_em_20261231 import *
from collections import deque,defaultdict
from fractions import Fraction as F

def clean(x):return {p:v for p,v in x.items() if v}
def scale(x,a):return {p:v*a for p,v in x.items() if v*a}
def minus(x,y):return clean(termdiff(x,y))
def logscore(p,w=F(1)):
    t=defaultdict(F);addterm(t,w,p);return clean(t)
def scmp(x,y):return sign(minus(x,y))

class ExactFlow:
    """Edmonds-Karp over ordered real log-score group, exact residual
    zero detection by prime coefficient equality, finite mincut certificate.
    Arithmetic bit/time costs separate from graph size."""
    def __init__(self,n):
        self.n=n;self.adj=[[] for _ in range(n)];self.original=[];self.comparisons=0
    def arc(self,u,v,cap):
        cap=clean(cap)
        if not cap:return
        assert u!=v and sign(cap)>0
        i=len(self.adj[u]);j=len(self.adj[v])
        self.adj[u].append([v,j,cap]);self.adj[v].append([u,i,{}])
        self.original.append((u,v,i,cap))
    def solve(self,s,t):
        total={};augment=0
        while True:
            P=[None]*self.n;P[s]=(-1,-1);q=deque([s])
            while q and P[t] is None:
                u=q.popleft()
                for k,(v,rev,c) in enumerate(self.adj[u]):
                    if c and P[v] is None:
                        P[v]=(u,k);q.append(v)
                        if v==t:break
            if P[t] is None:break
            v=t;mini=None;path=[]
            while v!=s:
                u,k=P[v];c=self.adj[u][k][2];path.append((u,k))
                if mini is None:mini=c
                else:
                    self.comparisons+=1
                    if scmp(c,mini)<0:mini=c
                v=u
            assert mini
            for u,k in path:
                e=self.adj[u][k];v,r,c=e
                e[2]=minus(c,mini);self.adj[v][r][2]=add_scores(self.adj[v][r][2],mini)
            total=add_scores(total,mini);augment+=1
        side={i for i,p in enumerate(P) if p is not None}
        cut={};balance=[{} for _ in range(self.n)]
        for u,v,k,c in self.original:
            residual=self.adj[u][k][2];f=minus(c,residual)
            # Exact certificate of feasible flow and capacities.
            assert sign(f)>=0 and sign(residual)>=0
            balance[u]=minus(balance[u],f);balance[v]=add_scores(balance[v],f)
            if u in side and v not in side:cut=add_scores(cut,c)
        assert all(not z for i,z in enumerate(balance) if i not in (s,t))
        assert minus(balance[t],total)=={} and add_scores(balance[s],total)=={} and minus(cut,total)=={}
        return {'side':side,'value':total,'augmentations':augment,'comparisons':self.comparisons,'certificate':True}

def extract_binary(R,Q):
    """Collect exact typed old posterior factors and candidate ticket cells.
    Active group domains one or two clones. All visibility is in declared y
    and parent map, no arithmetic-specific assumption."""
    assert Q.n==R.m and Q.a==R.old.a
    if any(len(g)>2 for g in R.groups):return {'status':'not_binary_clone'}
    var=list(R.keys);idx={k:i for i,k in enumerate(var)}
    groups=[R.groups[k[2]] for k in var];dom=[set(range(len(g))) for g in groups];weight=[];initial=[]
    E=[]
    for k in var:
        d,t,s=k;y,ga,xi=R.st[d];w=ga[t][s];weight.append(w)
        a=[Q.pi[i] if t==0 else Q.D for i in R.groups[s]]
        initial.append(a)
        dom[idx[k]]={j for j in dom[idx[k]] if a[j]}
    for d,(y,ga,xi) in enumerate(R.st):
        for t,x in enumerate(y):
            for s,row in enumerate(xi[t]):
                for u,w in enumerate(row):
                    if w:
                        a=idx[d,t,s];b=idx[d,t+1,u]
                        q=tuple(tuple(Q.T[x][i][j] for j in groups[b]) for i in groups[a])
                        E.append((a,b,w,q))
    # Every supported positive product assignment must avoid any zero pair.
    # Eliminate globally impossible unary labels by arc consistency.
    rounds=0
    while True:
        if any(not d for d in dom):return {'status':'no_finite_grid_recognition'}
        changed=False;rounds+=1
        for a,b,w,q in E:
            A={i for i in dom[a] if any(q[i][j] for j in dom[b])}
            B={j for j in dom[b] if any(q[i][j] for i in A)}
            if A!=dom[a] or B!=dom[b]:changed=True;dom[a]=A;dom[b]=B
        if not changed:break
    return {'status':'ready','var':var,'groups':groups,'dom':dom,'weight':weight,'initial':initial,'edges':E,'rounds':rounds}

def gauge(data):
    """Balanced sign condition after forced-domain simplification.
    All positive 2x2: parity from exact cross ratio. Partial positive row
    and column support: require forbidden cells off diagonal after flip.
    """
    dom=data['dom'];n=len(dom);adj=[[] for _ in dom];constraints=[]
    for a,b,w,q in data['edges']:
        if len(dom[a])!=2 or len(dom[b])!=2:continue
        zeros=[(i,j) for i in range(2) for j in range(2) if not q[i][j]]
        if zeros:
            p=1^zeros[0][0]^zeros[0][1]
            # Arc consistency leaves full rows/cols, so 1 or 2 zeros and
            # all forbidden cells require same parity (matching support).
            assert all(p==1^i^j for i,j in zeros)
        else:
            z=q[0][0]*q[1][1]-q[0][1]*q[1][0]
            if not z:continue
            p=int(z<0)
        adj[a].append((b,p));adj[b].append((a,p));constraints.append((a,b,p))
    flip=[None]*n;parent=[None]*n
    for r in range(n):
        if flip[r] is not None:continue
        flip[r]=0;q=deque([r])
        while q:
            a=q.popleft()
            for b,p in adj[a]:
                v=flip[a]^p
                if flip[b] is None:flip[b]=v;parent[b]=a;q.append(b)
                elif flip[b]!=v:
                    return {'status':'unbalanced','conflicting_edge':(a,b,p),'tree_parent':parent,'partial_flip':flip,'constraints':len(constraints)}
    return {'status':'balanced','flip':flip,'constraints':len(constraints)}

def ticket_of(tickets,key):
    D=tickets if isinstance(tickets,int) else tickets[key]
    assert int(D)==D and D>=1;return int(D)


def recognition_map_score(R,Q,routes):
    """Full exact variational score from ALREADY computed old posterior
    factors; no old forward/backward replay or candidate raw scoring."""
    z=defaultdict(F)
    for key in R.keys:
        d,t,s=key;y,ga,xi=R.st[d];w=ga[t][s]
        law=routes[key];R.check_law(s,law)
        for i,p in law:
            if not p:continue
            addterm(z,-w*p,p)
            if t==0:
                if not Q.pi[i]:return None
                addterm(z,w*p,F(Q.pi[i],Q.D))
    for d,(y,ga,xi) in enumerate(R.st):
        for t,x in enumerate(y):
            for s,row in enumerate(xi[t]):
                for u,w in enumerate(row):
                    if not w:continue
                    for i,p in routes[d,t,s]:
                        for j,q in routes[d,t+1,u]:
                            if not p*q:continue
                            a=Q.T[x][i][j]
                            if not a:return None
                            addterm(z,w*p*q,F(a,Q.D))
    ans=defaultdict(F,termdiff(z,R.old_score));ans[2]-=8*(len(Q.pack())-len(R.old.pack()));return dict(ans)

def graph_recognition(R,Q,tickets,max_nodes=None,max_arcs=None,commit=True):
    """Exact recognition optimum for declared binary clone product grid if
    balanced interaction graph admits mincut; otherwise explicit refusal.
    Tickets may vary per occurrence, full candidate code priced independently.
    """
    d=extract_binary(R,Q)
    if d['status']!='ready':return d
    g=gauge(d)
    if g['status']!='balanced':return g
    var=d['var'];dom=d['dom'];grp=d['groups'];flip=g['flip'];N=len(var)
    free=[v for v in range(N) if len(dom[v])==2];D={v:ticket_of(tickets,var[v]) for v in free}
    # Preanalyse finite arc counts and score factors before threshold graph.
    # unary[k] includes entropy and linear terms (no constant needed).
    linear={v:{} for v in free};pair=[];hard=[]
    def addlin(v,x):linear[v]=add_scores(linear[v],x)
    def logs(q,w):return logscore(F(q,Q.D),w)
    for v in free:
        a=d['initial'][v];w=d['weight'][v];f=flip[v]
        # Both labels supported by unary and pair consistency.
        addlin(v,scale(minus(logs(a[1^f],w),logs(a[f],w)),F(1,D[v])))
    for a,b,w,q in d['edges']:
        fa=len(dom[a])==2;fb=len(dom[b])==2
        if not fa and not fb:continue  # constant on feasible assignments.
        if fa and not fb:
            j=next(iter(dom[b]));f=flip[a]
            addlin(a,scale(minus(logs(q[1^f][j],w),logs(q[f][j],w)),F(1,D[a])));continue
        if fb and not fa:
            i=next(iter(dom[a]));f=flip[b]
            addlin(b,scale(minus(logs(q[i][1^f],w),logs(q[i][f],w)),F(1,D[b])));continue
        # Reorder by gauge. Off-diagonal forbidden cells can be assigned
        # arbitrary finite score satisfying zero cross difference; hard
        # implications force their original coefficient product to zero.
        x=[[q[i^flip[a]][j^flip[b]] for j in range(2)] for i in range(2)]
        assert x[0][0] and x[1][1]
        L=[[logs(v,w) if v else None for v in row] for row in x]
        if L[0][1] is None and L[1][0] is None:
            L[0][1]=L[0][0];L[1][0]=L[1][1]
        elif L[0][1] is None:L[0][1]=minus(add_scores(L[0][0],L[1][1]),L[1][0])
        elif L[1][0] is None:L[1][0]=minus(add_scores(L[0][0],L[1][1]),L[0][1])
        addlin(a,scale(minus(L[1][0],L[0][0]),F(1,D[a])))
        addlin(b,scale(minus(L[0][1],L[0][0]),F(1,D[b])))
        z=scale(minus(add_scores(L[0][0],L[1][1]),add_scores(L[0][1],L[1][0])),F(1,D[a]*D[b]))
        assert sign(z)>=0
        if z:pair.append((a,b,z))
        if not x[0][1]:hard.append(((b,1),(a,D[a])))
        if not x[1][0]:hard.append(((a,1),(b,D[b])))
    nodes=2+sum(D.values())
    arc_bound=sum(D.values())+sum(D[v]-1 for v in free)+sum(D[a]*D[b] for a,b,z in pair)+len(hard)
    plan={'nodes':nodes,'arc_upper':arc_bound,'free_variables':len(free),'forced_variables':N-len(free),
          'positive_bilinear_pairs':len(pair),'hard_implications':len(hard),'gauge_constraints':g['constraints'],'arc_consistency_rounds':d['rounds']}
    if (max_nodes is not None and nodes>max_nodes) or (max_arcs is not None and arc_bound>max_arcs):
        return {'status':'unresolved_cap','plan':plan}
    # Threshold variable z_{v,h}=1 iff k_v>=h. Unary entropy telescopes;
    # a positive pair beta k_a k_b adds beta*z_a and directed arc beta
    # to every threshold pair (equivalence beta zz'=beta z-beta z(1-z')).
    it={};n=2
    for v in free:
        for h in range(1,D[v]+1):it[v,h]=n;n+=1
    unary={}
    for v in free:
        w=d['weight'][v];m=D[v];last={}
        for h in range(1,m+1):
            z=defaultdict(F)
            for p in (F(h,m),F(m-h,m)):
                if p:addterm(z,-w*p,p)
            unary[v,h]=add_scores(linear[v],minus(z,last));last=dict(z)
    edges=[]
    for a,b,z in pair:
        for h in range(1,D[a]+1):
            unary[a,h]=add_scores(unary[a,h],scale(z,D[b]))
            for k in range(1,D[b]+1):edges.append((it[a,h],it[b,k],z))
    Fnet=ExactFlow(nodes);finite={};zero_cut={}
    for v,h in unary:
        z=unary[v,h];sg=sign(z)
        if sg>0:edges.append((0,it[v,h],z))
        elif sg<0:edges.append((it[v,h],1,scale(z,-1)))
    for a,b,z in edges:
        Fnet.arc(a,b,z);finite=add_scores(finite,z)
        if a==0:zero_cut=add_scores(zero_cut,z)
    M=add_scores(finite,{2:F(1)})
    for v in free:
        for h in range(1,D[v]):Fnet.arc(it[v,h+1],it[v,h],M)
    for a,b in hard:Fnet.arc(it[a],it[b],M)
    res=Fnet.solve(0,1)
    assert sign(minus(M,res['value']))>0 # all-zero/one gauge feasible cut
    side=res['side'];new={}
    for v,key in enumerate(var):
        if v in D:
            bits=[it[v,h] in side for h in range(1,D[v]+1)];assert bits==sorted(bits,reverse=True)
            k=sum(bits);p=F(k,D[v]);f=flip[v]
            new[key]=tuple((grp[v][j^f],w) for j,w in ((0,1-p),(1,p)) if w)
        else:new[key]=((grp[v][next(iter(dom[v]))],F(1)),)
    # Compute exact full surrogate from recovered recognition; verify all
    # hard supports directly. Do not rely on dropped constants for acceptance.
    value=recognition_map_score(R,Q,new);assert value is not None
    # Reconstruct objective constant from all-zero gauge assignment, verify
    # exact cut difference against the actual variational score.
    zr={key:((grp[v][flip[v] if v in D else next(iter(dom[v]))],F(1)),) for v,key in enumerate(var)}
    basevalue=recognition_map_score(R,Q,zr);assert basevalue is not None
    assert minus(value,basevalue)==minus(zero_cut,res['value'])
    before=R.paid(Q);improved=before is None or sign(termdiff(value,before))>0
    if commit and improved:
        for k,a in new.items():
            if a!=R.R[k]:R.edit(k,a)
        R.validate();assert sign(termdiff(R.paid(Q),value))==0
    plan['actual_arcs']=len(Fnet.original)
    return {'status':'exact_cut','paid':value,'R':new,'improved':improved,'plan':plan,
            'flow':{k:v for k,v in res.items() if k not in ('side','value')},'gauge':flip}

def coordinate_mixed(R,Q,tickets):
    """Exact monotone local fallback for heterogeneous ticket grids."""
    if R.paid(Q) is None:return {'status':'infeasible_start'}
    n=0
    for k in R.keys:
        if len(R.groups[k[2]])==1:continue
        z=R.coefficients(Q,k);a=R.optimize_coord(Q,k,ticket_of(tickets,k),z)
        if a is None:continue
        d=R.local_delta(Q,k,a,z)
        if d is not None and sign(d)>0:R.edit(k,a);n+=1
    R.validate();return {'status':'coordinate_only','accepted':n}

def choose_backend(R,Q,tickets,cut_nodes,cut_arcs,dp_nodes,dp_edges):
    """Data-dependent exact cut, then exact grid DP if uniform and fits,
    then exact monotone local updates. No cap pretends global optimum."""
    z=graph_recognition(R,Q,tickets,cut_nodes,cut_arcs,True)
    if z['status']=='exact_cut' or z['status']=='no_finite_grid_recognition':return z
    D=[ticket_of(tickets,k) for k in R.keys]
    if D and len(set(D))==1:
        p=recognition_plan(R,D[0])
        if p['nodes']<=dp_nodes and p['edges']<=dp_edges:
            a=exact_recognition_dp(R,Q,D[0],dp_nodes,dp_edges,True);a['cut_refusal']=z;return a
    a=coordinate_mixed(R,Q,tickets);a['cut_refusal']=z;return a

def one_step_shape_edit(old,docs,parent,init,widths,tickets,limits,replay_bits=None):
    """General source-only one structural step. Recognition channels are
    training-only; actual new Q wire and paid raw bound are authoritative.
    Fixed parent and candidate widths are declared; no joint global claim.
    """
    r=Recognition(old,docs,parent,init);z=r.mstep(widths)
    if z is None:return {'status':'no_initial_model'}
    q,v=z;route=choose_backend(r,q,tickets,*limits);w=r.mstep(widths)
    if w is not None and scmp(w[1],r.paid(q))>0:q=w[0]
    paid=r.paid(q);sg=sign(paid)
    if sg>0:return {'status':'certified_paid','Q':q,'paid':paid,'recognition':route}
    if replay_bits is not None:
        p=exact_paid_delta(old,q,docs,replay_bits)
        if p is not None:return {'status':'exact_replay_positive' if p>1 else 'not_improving_candidate','Q':q,'paid':paid,'ratio':p,'recognition':route}
    return {'status':'unresolved_raw_gain','Q':q,'paid':paid,'recognition':route}

def binary_extension(old,channel,initial=None):
    """Proper exact coarse-law extension for testing and constructive
    complexity reductions; channel(y,s,t,a) returns probability weights
    of target clone0,1 summing to4. Clones are 2*s,2*s+1."""
    n=old.n;m=2*n;D=old.D;pi=[]
    for s,p in enumerate(old.pi):
        weights=(2,2) if initial is None else initial(s)
        assert sum(weights)==4
        pi.extend(p*w for w in weights)
    T=[[[0]*m for _ in range(m)] for _ in range(old.K)]
    for y in range(old.K):
        for s in range(n):
            for t,q in enumerate(old.T[y][s]):
                if q:
                    for a in range(2):
                        v=channel(y,s,t,a);assert len(v)==2 and min(v)>=0 and sum(v)==4
                        for j,w in enumerate(v):T[y][2*s+a][2*t+j]=q*w
    return Model(old.a,old.b+2,pi,T),tuple(s for s in range(n) for _ in range(2))

def maxcut_instance(n,edges):
    """Polynomial exact proper dyadic old/Q source realizing graph MAXCUT
    in hard recognition of ONE observed byte. No raw quality claim.
    Left vertices original graph, right vertices edges, dummy non-a start.
    """
    edges=list(edges);assert n>0 and edges and all(0<=u<v<n for u,v in edges)
    m=len(edges);k=n+m+1;dummy=k-1;D=1<<(max(n,len(edges))+1).bit_length();b=D.bit_length()-1
    pi=[1]*n+[0]*m+[D-n];T=[[[0]*k for _ in range(k)] for _ in range(3)]
    for e,(u,v) in enumerate(edges):T[0][u][n+e]=T[0][v][n+e]=1
    for s in range(k):T[1][s][dummy]=D-sum(T[0][s])
    old=Model(b'ab',b,pi,T)
    def channel(y,s,t,a):
        if y==0 and s<n and n<=t<n+m:
            u,v=edges[t-n];want=a^int(s==v);return (3,1) if want==0 else (1,3)
        return 2,2
    Q,parent=binary_extension(old,channel)
    return old,Q,parent

