"""Closed deterministic symbolic language model. No neural state/gold tag in training or serving."""
import numpy as np,math,heapq,time,struct,zlib
from collections import Counter,defaultdict,deque
from pretrain_architecture_byte_classes_20261231 import byte_classes
L2=math.log(2);alpha=1/256
def var(k):
    out=bytearray()
    while k>=128:out.append(128+(k&127));k>>=7
    out.append(k);return bytes(out)
def fitrow(c):
    # Fixed 255 allocated tickets; one more ticket emits a uniform raw byte. By separable discrete concavity, globally maximizes LL for this row.
    w=np.zeros(256,dtype=np.uint8);ids=np.nonzero(c)[0]
    if not len(ids):w[:255]=1;return w
    q=[(-float(c[i])*math.log1p(1/alpha),int(i)) for i in ids];heapq.heapify(q)
    for _ in range(255):
        _,j=heapq.heappop(q);w[j]+=1;heapq.heappush(q,(-float(c[j])*math.log1p(1/(int(w[j])+alpha)),j))
    return w
def logrow(w):return np.log((w.astype(float)+alpha)/256)
def emitwire(w):
    ids=np.nonzero(w)[0];s=b's'+var(len(ids))+b''.join(bytes([int(i),int(w[i])]) for i in ids)
    return min((s,b'd'+w.tobytes()),key=len)
def opwire(fn):
    fn=tuple(map(int,fn));m=len(fn)
    if len(set(fn))==1:return b'r'+var(fn[0])
    if fn==tuple(range(m)):return b'i'
    cand=[b'd'+b''.join(var(i) for i in fn)]
    for base in (None,Counter(fn).most_common(1)[0][0]):
        ex=[(i,j) for i,j in enumerate(fn) if j!=(base if base is not None else i)]
        cand.append((b'p'+var(base) if base is not None else b'j')+var(len(ex))+b''.join(var(i)+var(j) for i,j in ex))
    return min(cand,key=len)
def pack(F,E):
    m=F.shape[1];out=bytearray(b'FWA1')+var(m);rows={};ids=[]
    for e in E:
        k=e.tobytes()
        if k not in rows:rows[k]=len(rows)
        ids.append(rows[k])
    out+=var(len(rows))+b''.join(emitwire(np.frombuffer(z,np.uint8)) for z in rows)+b''.join(var(j) for j in ids)
    ops={};ids=[]
    for z in F:
        k=tuple(map(int,z))
        if k not in ops:ops[k]=len(ops)
        ids.append(ops[k])
    out+=var(len(ops))+b''.join(opwire(z) for z in ops)
    base=Counter(ids).most_common(1)[0][0];ex=[(i,j) for i,j in enumerate(ids) if j!=base]
    out+=min((b'd'+b''.join(var(j) for j in ids),b's'+var(base)+var(len(ex))+b''.join(bytes([i])+var(j) for i,j in ex)),key=len)
    return bytes(out)
def trace(raw,F,width):
    # Rows are raw input operations, columns are current states. BOS reset at true page start.
    N=len(raw);S=np.empty(N,dtype=np.int64);R=[list(map(int,k)) for k in F];state=0
    for t,x in enumerate(raw):
        if t%width==0:state=0
        S[t]=state;state=R[x][state]
    return S
def fit_eval(raw,F,width,e0,rowcache=None):
    x=np.frombuffer(raw,np.uint8);S=trace(raw,F,width);m=F.shape[1];C=np.bincount(S*256+x,minlength=m*256).reshape(m,256);E=[];ll=0.;base=logrow(e0);wc=len(emitwire(e0))
    for n in C:
        key=n.tobytes();v=rowcache.get(key) if rowcache is not None else None
        if v is None:
            e=fitrow(n) if n.sum() else e0;s=float(n@logrow(e));s0=float(n@base)
            if np.array_equal(e,e0) or s-s0<=len(emitwire(e))*8*L2:e=e0;s=s0
            v=(e,s)
            if rowcache is not None and len(rowcache)<65536:rowcache[key]=v
        E.append(v[0]);ll+=v[1]
    E=np.array(E);blob=pack(F,E)
    return ll-len(blob)*8*L2,ll,blob,S,E
def seed(raw,width):
    ds=[raw[t:t+width] for t in range(0,len(raw),width)];a,nodes,merges=byte_classes(ds)
    nxt=np.zeros((256,256),np.int64);X=np.frombuffer(raw,np.uint8)
    keep=np.arange(1,len(X))%width!=0;np.add.at(nxt,(X[:-1][keep],X[1:][keep]),1)
    e0=fitrow(np.bincount(X,minlength=256));base=logrow(e0);best={}
    def leaf(node):
        c=nxt[list(node)].sum(0);w=fitrow(c);g=c@(logrow(w)-base)
        return max(0.,g-len(emitwire(w))*8*L2)-8*L2,(node,)
    for x in a:best[(x,)]=leaf((x,))
    for _,l,r,_ in merges:
        node=l+r;q=leaf(node);v=best[l][0]+best[r][0]
        best[node]=q if q[0]>=v else (v,best[l][1]+best[r][1])
    parts=best[nodes[-1]][1];m=len(parts)+1
    cat=np.zeros(256,dtype=np.int64)
    for k,part in enumerate(parts,1):cat[list(part)]=k
    return np.tile(cat[:,None],(1,m)),e0
def candidates(raw,F,E,S,width):
    """A whole input action selects a next predictive state for each reached predecessor; no future observation used at runtime."""
    x=np.frombuffer(raw,np.uint8).astype(np.int64);m=len(E);ok=np.arange(1,len(x))%width!=0
    y=x[1:][ok];a=x[:-1][ok];s=S[:-1][ok]
    R=np.bincount((a*m+s)*256+y,minlength=256*m*256).reshape(256,m,256)
    L=np.stack([logrow(e) for e in E]);U=R@L.T;cls=defaultdict(list)
    for i,z in enumerate(F):cls[tuple(z)].append(i)
    proposals={}
    for groups in ([([x]) for x in np.unique(a)],list(cls.values())):
        hed=[]
        for B in groups:
            U0=U[B].sum(0);old=F[B[0]].copy();new=U0.argmax(1);gap=U0[np.arange(m),new]-U0[np.arange(m),old]
            new[gap<=1e-9]=old[gap<=1e-9];gross=float(gap.sum())
            if gross>1e-8:
                # price used only to PROPOSE order. Each retained full program is rescored on actual trajectories and actual wire.
                price=len(opwire(new))+len(B);hed.append((gross/(1+price),tuple(B),new))
        prog=F.copy()
        for _,B,new in sorted(hed,key=lambda x:(-x[0],x[1])):
            prog[list(B)]=new
            key=prog.tobytes()
            if key not in proposals:proposals[key]=prog.copy()
    return list(proposals.values())
def fit(raw,width=4096,seconds=90):
    assert len(raw)%width==0
    t=time.perf_counter();F,e0=seed(raw,width);seedF=F.copy();rowcache={}
    best=fit_eval(raw,F,width,e0,rowcache);seedE=best[-1];seed_stats=(best[0],best[1],len(best[2]))
    x=np.frombuffer(raw,np.uint8);history=[];tested=0;reason='no_profitable_proposal'
    while time.perf_counter()-t<seconds:
        pool=candidates(raw,F,best[-1],best[-2],width);incumbent=best;fb=F
        for g in pool:
            if time.perf_counter()-t>=seconds:reason='time_cap';break
            z=fit_eval(raw,g,width,e0,rowcache);tested+=1
            if z[0]>incumbent[0]+1e-8:incumbent=z;fb=g
        if incumbent is best:break
        best=incumbent;F=fb;history.append(dict(train_ll=best[1],wire=len(best[2]),priced=best[0]))
    if time.perf_counter()-t>=seconds:reason='time_cap'
    # Explicit no-automaton fallback: one global emission row.
    offF=np.zeros((256,1),int);offE=e0[None,:];offLL=float(np.bincount(x,minlength=256)@logrow(e0));offW=pack(offF,offE)
    if offLL-len(offW)*8*L2>=best[0]:F=offF;best=(offLL-len(offW)*8*L2,offLL,offW,None,offE)
    return F,best[-1],seedF,seedE,dict(states=len(best[-1]),seed_states=len(seedE),seed_train_priced=seed_stats[0],seed_train_ll=seed_stats[1],seed_wire=seed_stats[2],final_priced=best[0],final_train_ll=best[1],wire=len(best[2]),off_ll=offLL,off_wire=len(offW),history=history,tested=tested,reason=reason,seconds=time.perf_counter()-t)
def evaluate(raw,F,E,width):
    x=np.frombuffer(raw,np.uint8);S=trace(raw,F,width);L=np.stack([logrow(e) for e in E]);z=L[S,x]
    # Evaluate original learned emissions/transitions, forgetting previous history but keeping identical parameters.
    prev=np.empty(len(x),int);prev[0]=0;prev[1:]=x[:-1];u=F[prev,0].copy();u[::width]=0
    v=np.zeros_like(u);v[1:]=F[x[:-1],u[:-1]];v[::width]=0
    return dict(ll=float(z.sum()),one_byte_reset_ll=float(L[u,x].sum()),two_byte_reset_ll=float(L[v,x].sum()),row_ll=z.reshape(-1,width).sum(1).tolist())
