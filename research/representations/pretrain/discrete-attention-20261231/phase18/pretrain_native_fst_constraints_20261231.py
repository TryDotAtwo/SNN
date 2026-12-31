"""Structural finite-state acquisition; no penalized sparse-prefix proxy.
Inner FIT only, exact weighted future-output conflict lower bounds.
"""
import math,time,json,hashlib
from collections import Counter,defaultdict
from fractions import Fraction as F
import pretrain_native_fst_20261231 as T

def inner_fit(e):
    return T.split(e) and int.from_bytes(hashlib.sha256(b'NFT2\0'+T.field(e.a)+T.field(e.b)).digest(),'big')%5!=0
def inner_val(e):return T.split(e) and not inner_fit(e)

def empirical(C):
    n=sum(C.values());m=max(C.values())
    return n-m,sum(c*(math.log(c)-math.log(n)) for c in C.values())

def structure(S):
    # Trie rows at input-prefix p. Each row observed histogram C(s,u).
    # For each length L, each row has exactly one terminal input suffix t
    # with |t|=L if its path exists. Counts within fixed L disjoint.
    G=defaultdict(Counter);witness={};C0=defaultdict(Counter)
    E0=0;Pll=0.;obs=0;R=0;stack=[(0,(),(0,))]
    common=Counter();edges=0
    while stack:
        s,path,anc=stack.pop();assert len(anc)==len(path)+1
        for u,(C,d) in S[s].items():
            C0[u].update(C);n=sum(C.values());err,ll=empirical(C);E0+=err;Pll+=ll;obs+=n;R+=1
            z=sorted(C.items(),key=lambda x:(-x[1],x[0]));y,m=z[0];k=z[1][1] if len(z)>1 else 0;gap=m-k
            t=path+(u,)
            if gap:
                for i in range(len(t)):
                    suf=t[i:];G[suf][y]+=gap;witness.setdefault((suf,y),anc[i])
            if d is not None:edges+=1;stack.append((d,t,anc+(d,)))
    E1=L1=0;positive=False
    for C in C0.values():
        a,b=empirical(C);E1+=a;L1+=b
    # Exact non-equality of empirical row distributions, no float sign.
    for s,R0 in enumerate(S):
        for u,(C,d) in R0.items():
            n=sum(C.values());N0=sum(C0[u].values())
            if any(C.get(y,0)*N0!=v*n for y,v in C0[u].items()):positive=True
    B=defaultdict(lambda:[0]*(T.N+1));hard=1;proof=None
    for suf,C in G.items():
        z=sorted(C.values(),reverse=True);n=sum(z);p=0
        if len(z)>hard:
            hard=len(z);proof=(suf,tuple((y,witness[suf,y]) for y in sorted(C)))
        for k in range(1,T.N+1):
            if k<=len(z):p+=z[k-1]
            B[len(suf)][k]+=n-p
    curve=[max((a[k] for a in B.values()),default=0) for k in range(1,T.N+1)]
    K=next(k+1 for k,v in enumerate(curve) if v<=E0)
    assert E1>=E0 and curve[0]<=E1-E0
    return dict(states=len(S),rows=R,edges=edges,input_symbols=len(C0),observed_labels_by_input={u:len(c) for u,c in C0.items()},
        obs=obs,prefix_unavoidable_error=E0,stateless_error=E1,history_positive=positive,
        prefix_MLE_ll=Pll,stateless_MLE_ll=L1,history_ll_gap=Pll-L1,
        hard_modal_state_lb=hard,hard_witness=proof,extra_mode_error_lb_by_K=curve,
        K_noise_lb=K,suffix_groups=len(G),max_suffix_len=max(B,default=0))

def solver_size(S,K):
    # x_{p,c}, transition one-hot t_{c,u,d}, output one-hot y_{c,u,label}, row errors.
    U=defaultdict(set);rows=edges=0;soft=0
    for R in S:
        for u,(C,d) in R.items():U[u].update(C);rows+=1;edges+=d is not None
    for R in S:
        for u,(C,d) in R.items():soft+=len(U[u])*K
    vs=len(S)*K+len(U)*K*K+sum(len(Y)*K for Y in U.values())+rows
    cs=len(S)+2*len(U)*K+edges*K*K+soft
    return dict(binary=len(S)*K+len(U)*K*K+sum(len(Y)*K for Y in U.values()),variables=vs,constraints=cs)

def code_lower(Q,K):
    # Reachable K-state explicit M format, each nonroot requires incoming
    # explicit row (unknown returns root), min payload1, destination width.
    return 6+sum(len(T.uv(x)) for x in Q)+len(T.uv(K))+K+(K-1)*(T.PAIR_WIDTH+T.swidth(K)+1)

def screen(D,keys):
    allstats=[];t=time.perf_counter()
    for key in keys:
        E=[e for e in T.events(D,*key) if inner_fit(e) and e.c is not None]
        assert E;Q=T.qcounts(E);rows=[]
        for o in range(32):
            S=T.trie(E,o);r=structure(S);K=r['K_noise_lb'];r.update(key_hex=[x.hex() for x in key],orientation=o,fit_numeric=len(E),
                    solver_estimate=solver_size(S,K),min_reachable_code_bytes=code_lower(Q,K))
            rows.append(r);allstats.append(r)
        good=[r for r in rows if r['K_noise_lb']>1 and r['history_positive']]
        keyfun=lambda r:(-r['K_noise_lb'],F(r['obs']-r['prefix_unavoidable_error'],r['obs']),r['history_ll_gap'],-r['solver_estimate']['variables'],-r['orientation'])
        best=max(good,key=keyfun) if good else None
        print(json.dumps({'structural_group':{'key_hex':[x.hex() for x in key],'eligible_orientations':len(good),'best':best}}),flush=True)
    good=[r for r in allstats if r['K_noise_lb']>1 and r['history_positive']]
    best=max(good,key=lambda r:(-r['K_noise_lb'],F(r['obs']-r['prefix_unavoidable_error'],r['obs']),r['history_ll_gap'],-r['solver_estimate']['variables'],-r['orientation'])) if good else None
    return best,dict(interfaces=len(keys),orientations=len(allstats),eligible=len(good),screen_s=time.perf_counter()-t)


def nondominated_labels(S):
    R=defaultdict(list)
    for s,rows in enumerate(S):
        for u,(C,d) in rows.items():R[u].append(C)
    out={}
    for u,C in R.items():
        Y=sorted(set().union(*(set(x) for x in C)));v={y:tuple(c.get(y,0) for c in C) for y in Y}
        keep=[]
        for y in Y:
            if any(z!=y and all(b>=a for a,b in zip(v[y],v[z])) and (v[y]!=v[z] or z<y) for z in Y):continue
            keep.append(y)
        assert keep;out[u]=tuple(keep)
    return out

class MILP:
    """Exact integer constraint formulation. Numerical solver certificates
    are not trusted: verify feasible transitions and error by raw replay.
    """
    def __init__(self):
        self.lb=[];self.ub=[];self.integral=[];self.obj=[];self.I=[];self.J=[];self.V=[];self.LO=[];self.HI=[]
    def var(self,l=0,h=1,integer=1,c=0):
        i=len(self.lb);self.lb.append(l);self.ub.append(h);self.integral.append(integer);self.obj.append(c);return i
    def row(self,A,l=-math.inf,h=math.inf):
        i=len(self.LO);self.LO.append(l);self.HI.append(h)
        for j,v in A.items():
            if v:self.I.append(i);self.J.append(j);self.V.append(v)
    def eq(self,A,z):self.row(A,z,z)
    def solve(self,seconds):
        import numpy as np
        from scipy.optimize import milp,Bounds,LinearConstraint
        from scipy.sparse import coo_matrix
        A=coo_matrix((self.V,(self.I,self.J)),shape=(len(self.LO),len(self.lb))).tocsc()
        return milp(np.asarray(self.obj,dtype=float),integrality=np.asarray(self.integral,dtype=np.uint8),
                    bounds=Bounds(self.lb,self.ub),constraints=LinearConstraint(A,self.LO,self.HI),
                    options={'time_limit':float(seconds),'mip_rel_gap':0.0,'presolve':True})

def solve_partition(S,K,st,seconds):
    assert K>=2
    t=time.perf_counter();M=MILP();Y=nondominated_labels(S)
    edges=[(p,u,d) for p,R in enumerate(S) for u,(C,d) in R.items() if d is not None]
    U=sorted({u for p,u,d in edges});n=len(S)
    # Automatic native encoding: two colors admit one bit; general one-hot.
    binary=K==2
    if binary:
        z=[M.var(h=0 if p==0 else 1) for p in range(n)]
        d={(c,u):M.var() for c in range(K) for u in U}
        for p,u,q in edges:
            a,b=z[p],z[q];c0,c1=d[0,u],d[1,u]
            # if parent=0, child=t0; if parent=1, child=t1.
            M.row({b:1,c0:-1,a:-1},h=0);M.row({c0:1,b:-1,a:-1},h=0)
            M.row({b:1,c1:-1,a:1},h=1);M.row({c1:1,b:-1,a:1},h=1)
    else:
        z=[tuple(M.var(l=int(p==0 and c==0),h=int(p!=0 or c==0)) for c in range(K)) for p in range(n)]
        for r in z:M.eq({v:1 for v in r},1)
        d={(c,u):tuple(M.var() for a in range(K)) for c in range(K) for u in U}
        for r in d.values():M.eq({v:1 for v in r},1)
        for p,u,q in edges:
            for c in range(K):
                for a in range(K):M.row({z[p][c]:1,d[c,u][a]:1,z[q][a]:-1},h=1)
    o={}
    for c in range(K):
        for u,v in Y.items():
            if len(v)>1:
                r={y:M.var() for y in v};M.eq({x:1 for x in r.values()},1);o[c,u]=r
    err=[]
    for p,R in enumerate(S):
        for u,(C,q) in R.items():
            v=Y[u];mx=max(C.values());g={y:mx-C.get(y,0) for y in v}
            assert min(g.values())==0
            if not any(g.values()):continue
            e=M.var(h=max(g.values()),integer=0,c=1);err.append(e)
            for c in range(K):
                for y,a in g.items():
                    if a==0:continue
                    h=o[c,u][y]
                    if binary:
                        if c==0:M.row({h:a,z[p]:-a,e:-1},h=0)
                        else:M.row({h:a,z[p]:a,e:-1},h=a)
                    else:M.row({h:a,z[p][c]:a,e:-1},h=a)
    L=st['extra_mode_error_lb_by_K'][K-1] if K<=T.N else 0
    # Strict improvement over observed best deterministic one-state mode;
    # lower exact structural bound, not guessed optimization threshold.
    upper=st['stateless_error']-st['prefix_unavoidable_error']-1
    assert L<=upper
    M.row({e:1 for e in err},l=L,h=upper)
    prep=time.perf_counter()-t
    print(json.dumps({'solver_built':{'K':K,'binary_native':binary,'vars':len(M.lb),'constraints':len(M.LO),'nnz':len(M.V),
        'nondominated_labels':sum(len(v) for v in Y.values()),'prep_s':prep,'lower_extra':L,'upper_extra':upper}}),flush=True)
    t=time.perf_counter();r=M.solve(seconds);wall=time.perf_counter()-t
    diag=dict(K=K,binary_encoding=binary,variables=len(M.lb),constraints=len(M.LO),nnz=len(M.V),
        prep_s=prep,solver_s=wall,numerical_status=int(r.status),message=str(r.message),numerical_objective=None if r.fun is None else float(r.fun),
        numerical_gap=None if getattr(r,'mip_gap',None) is None else float(r.mip_gap),verified=False)
    if r.x is None:return None,diag
    x=r.x
    if binary:
        color=[int(x[a]>=0.5) for a in z]
        delta={(c,u):int(x[a]>=0.5) for (c,u),a in d.items()}
    else:
        color=[max(range(K),key=lambda c:x[a[c]]) for a in z]
        delta={(c,u):max(range(K),key=lambda b:x[a[b]]) for (c,u),a in d.items()}
    if color[0]!=0 or any(delta[color[p],u]!=color[q] for p,u,q in edges):
        diag['reason']='numeric assignment failed exact transition replay';return None,diag
    # Best output labels computed exactly from all assigned raw counts.
    C=defaultdict(Counter);succ={}
    for p,R in enumerate(S):
        c=color[p]
        for u,(h,q) in R.items():
            C[c,u].update(h)
            if q is not None:
                v=color[q];assert (c,u) not in succ or succ[c,u]==v;succ[c,u]=v
    error=sum(sum(h.values())-max(h.values()) for h in C.values())
    extra=error-st['prefix_unavoidable_error']
    if not L<=extra<=upper:
        diag.update(reason='numeric witness does not meet exact objective limits',exact_error=error);return None,diag
    diag.update(verified=True,exact_error=error,exact_extra=extra,used_states=len(set(color)),
                meets_noise_scale=extra<=st['prefix_unavoidable_error'])
    return (color,C,succ),diag

def probabilistic_from_partition(part,Em,o):
    color,C,succ=part;ids=sorted(set(color));assert ids[0]==0;M={c:i for i,c in enumerate(ids)};rows=[{} for c in ids]
    for (c,u),h in C.items():
        a,L,ll,b=Em.row(h);d=succ.get((c,u),0);rows[M[c]][u]=(M[d],a)
    return T.Model(o,'M',Em.Q,rows)


def ratio_ledger(C):
    H=Counter();e=0
    for v,m in C.items():
        a,k=T.Exact.twos(v.numerator);b,l=T.Exact.twos(v.denominator);e+=m*(k-l)
        if a>1:H[a]+=m
        if b>1:H[b]-=m
    return T.Exact.Ledger(tuple(sorted((a,m) for a,m in H.items() if m)),e)

def best_global_gate(hit,miss,q):
    cache={}
    def L(j):
        if j not in cache:
            g=F(j,256);C=Counter()
            if miss:C[1-g]+=miss
            for y,m in hit.items():
                if m:C[1-g+g/q[y]]+=m
            cache[j]=ratio_ledger(C)
        return cache[j]
    l=0;h=255
    while l<h:
        m=(l+h)//2
        if T.Exact.compare_ledgers(L(m+1),0,L(m),0,T.PREC)['sign']>0:l=m+1
        else:h=m
    return l,L(l)

def local_mode(C,q,j):
    g=F(j,256);n=sum(C.values());best=T.N;L=ratio_ledger(Counter({F(1):n}))
    if j==0:return best,L
    for y,h in C.items():
        R=Counter({1-g:n-h,1-g+g/q[y]:h})
        A=ratio_ledger(R)
        z=T.Exact.compare_ledgers(A,0,L,0,T.PREC)['sign']
        if z>0 or z==0 and y<best:best,L=y,A
    return best,L

def fit_modes(C,q,deadline=None):
    # Initialize deterministic modal counts (all raw labels retained);
    # alternate exact global gate and local modes/fallback, strict gain.
    mode={k:max(v,key=lambda y:(v[y],-y)) for k,v in C.items()}
    def global_(mode):
        hit=Counter();miss=0
        for k,v in C.items():
            y=mode[k]
            if y==T.N:continue
            h=v.get(y,0);hit[y]+=h;miss+=sum(v.values())-h
        return best_global_gate(hit,miss,q)
    j,L=global_(mode);iters=0;done=False
    while deadline is None or time.perf_counter()<deadline:
        mm={};Ls=[]
        for k,v in C.items():
            y,A=local_mode(v,q,j);mm[k]=y;Ls.append((A,1))
        J,A=global_(mm)
        z=T.Exact.compare_ledgers(A,0,L,0,T.PREC)['sign']
        if z<=0:done=True;break
        mode,j,L=mm,J,A;iters+=1
    return mode,j,L,dict(mode_iterations=iters,complete_coordinate_loop=done)

class SharedMode(T.Model):
    """Same normalized FST semantics, shared learned output-noise gate,
    auto dense bitpacked or sparse wire determined by actual table.
    """
    def __init__(self,o,kind,Q,rows,g):
        super().__init__(o,kind,Q,rows);self.g=g
    def cells(self):
        K=len(self.rows) if self.kind=='M' else 1
        w=max(1,(K*(T.N+1)-1).bit_length());payload=[];default=T.N
        for s,R in enumerate(self.rows):
            D={}
            for u,(d,a) in R.items():
                y=T.N if a.p==self.q else a.payload[1]
                v=(d if self.kind=='M' else 0)*(T.N+1)+y
                if v!=default:D[u]=v
            payload.append(D)
        return w,payload,default
    def wires(self):
        w,D,default=self.cells();H=b'NFM1'+self.kind.encode()+bytes([self.o,self.g])+b''.join(T.uv(c) for c in self.Q)+T.uv(len(D))
        # Dense bitstream in known full input-pair alphabet order.
        acc=bits=0;raw=bytearray()
        for R in D:
            for u in range(T.N*T.N):
                acc|=R.get(u,default)<<bits;bits+=w
                while bits>=8:raw.append(acc&255);acc>>=8;bits-=8
        if bits:raw.append(acc)
        a=H+b'\0'+bytes(raw)
        size=(w+7)//8;b=bytearray(H+b'\x01')
        for R in D:
            b+=T.uv(len(R))
            for u,v in sorted(R.items()):b+=u.to_bytes(T.PAIR_WIDTH,'little')+v.to_bytes(size,'little')
        return a,bytes(b)
    def pack(self):return min(self.wires(),key=lambda x:(len(x),x))
    @classmethod
    def unpack(cls,w):
        r=T.Reader(w);assert r.take(4)==b'NFM1';kind=r.take(1).decode();o,g=r.take(2);assert kind in 'UPM' and g<=255
        Q=tuple(r.u() for _ in range(T.N));q=T.qprob(Q);n=r.u();assert n>0
        K=n if kind=='M' else 1;bw=max(1,(K*(T.N+1)-1).bit_length());layout=r.take(1)[0];rows=[]
        acc=bits=0;size=(bw+7)//8
        def make(v):
            d,y=divmod(v,T.N+1);assert d<K
            if y==T.N or g==0:return d,T.Choice(b'\0',q)
            p=tuple((256-g)*v/256+(F(g,256) if i==y else 0) for i,v in enumerate(q))
            return d,T.Choice(bytes([1,y,g]),p)
        for s in range(n):
            R={}
            if layout==0:
                for u in range(T.N*T.N):
                    while bits<bw:acc|=r.take(1)[0]<<bits;bits+=8
                    v=acc&((1<<bw)-1);acc>>=bw;bits-=bw
                    if v!=T.N:R[u]=make(v)
            else:
                assert layout==1
                for _ in range(r.u()):
                    u=int.from_bytes(r.take(T.PAIR_WIDTH),'little');v=int.from_bytes(r.take(size),'little');assert u<T.N*T.N and u not in R
                    R[u]=make(v)
            rows.append(R)
        assert r.i==len(w) and (layout==1 or acc==0)
        return cls(o,kind,Q,rows,g)

def shared_from_counts(C,succ,Q,o,kind,n,deadline=None):
    q=T.qprob(Q);mode,j,L,diag=fit_modes(C,q,deadline)
    rows=[{} for _ in range(n)]
    for (s,u),y in mode.items():
        d=succ.get((s,u),0)
        if y==T.N or j==0:a=T.Choice(b'\0',q)
        else:a=T.Choice(bytes([1,y,j]),tuple((256-j)*v/256+(F(j,256) if i==y else 0) for i,v in enumerate(q)))
        if a.p==q and (kind!='M' or d==0):continue
        rows[s][u]=(d,a)
    M=SharedMode(o,kind,Q,rows,j);a,b=M.wires();diag.update(global_emission_gate_256=j,dense_bytes=len(a),sparse_bytes=len(b),
          chosen_bytes=len(M.pack()),cell_bits=M.cells()[0])
    assert SharedMode.unpack(M.pack()).pack()==M.pack()
    return M,diag

def shared_simple(E,o,Q,kind,deadline=None):
    C=defaultdict(Counter);last=0
    for e in E:
        if e.c is None:continue
        for i,(u,y) in enumerate(T.pairs(e.a,e.b,e.c,o)):
            s=0 if kind=='U' else i;last=max(last,s);C[s,u][y]+=1
    return shared_from_counts(C,{},Q,o,kind,last+1,deadline)

def shared_partition(part,Q,o,deadline=None):
    color,C,succ=part;ids=sorted(set(color));M={x:i for i,x in enumerate(ids)}
    C1={(M[c],u):v for (c,u),v in C.items()};d={(M[c],u):M[t] for (c,u),t in succ.items()}
    return shared_from_counts(C1,d,Q,o,'M',len(ids),deadline)


def solve_selected(D,selected,seconds):
    """Generic frozen structural selection manifest; no op-name dispatch."""
    key=tuple(bytes.fromhex(x) for x in selected['key_hex'])
    o=selected['orientation'];E=[e for e in T.events(D,*key) if inner_fit(e) and e.c is not None]
    S=T.trie(E,o);st=structure(S)
    for k in ('obs','prefix_unavoidable_error','stateless_error','K_noise_lb'):
        if k in selected:assert st[k]==selected[k]
    return solve_partition(S,st['K_noise_lb'],st,seconds)
