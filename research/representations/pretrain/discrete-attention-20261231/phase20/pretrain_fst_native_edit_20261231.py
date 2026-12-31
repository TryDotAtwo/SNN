"""Exact native FST program edits and latent state birth.
No known arithmetic; whole raw causal mixture + actual wire objective.
"""
import time,math,hashlib,json,heapq
from collections import Counter,defaultdict
from fractions import Fraction as F
import pretrain_native_fst_20261231 as T
import pretrain_native_fst_constraints_20261231 as C
import pretrain_native_fst_diagnostic_20261231 as D
import pretrain_tied_categorical_subset_20261231 as X

def fit3(e):
    return C.inner_fit(e) and int.from_bytes(hashlib.sha256(b'NFT3\0'+T.field(e.a)+T.field(e.b)).digest(),'big')%5!=0
def val3(e):return C.inner_fit(e) and not fit3(e)

class RawSet:
    def __init__(self,Docs,E,marker,B,order,cache):
        self.Docs=Docs;self.E=E;self.marker=marker;self.obs=[];self.prefix=[];self.complete=[];self.counts=Counter()
        by=defaultdict(list)
        for z in E:
            d=Docs[z.doc];p=z.pos
            if p==len(d):self.counts['at_horizon']+=1;continue
            i=p
            while i<len(d) and d[i] in T.AI:i+=1
            r=d[p:i]
            if i==len(d):kind='prefix';e=i
            elif d[i]==marker:kind='whole';e=i+1
            else:kind='miss';e=p+1
            q=F(1)
            if kind!='miss':
                for j in range(p,e):q*=D.base_prob(B,order,d,j,cache)
            k=len(self.obs);self.obs.append((z.doc,p,e,z.a,z.b,r,kind,q));self.counts[kind]+=1;by[z.doc].append(k)
            if kind=='whole':self.complete.append(k)
            elif kind=='prefix':self.prefix.append(k)
        overlap=0
        for rr in by.values():
            rr.sort(key=lambda i:self.obs[i][1]);assert len(rr)==len({self.obs[i][1] for i in rr})
            for k,j in zip(rr,rr[1:]):
                a=self.obs[k];b=self.obs[j]
                if a[6]!='miss' and b[1]<a[2]:overlap+=1
        self.by=by;self.overlap=overlap
    def examples(self):
        return [T.Event(self.obs[i][0],self.obs[i][1],self.obs[i][3],self.obs[i][4],self.obs[i][5],self.marker) for i in self.complete]
    def native(self,M,i):
        di,p,e,a,b,r,k,q=self.obs[i]
        if k=='miss':return F(0)
        return (M.likelihood(a,b,r) if k=='whole' else M.prefix(a,b,r))/q
    def all_ratios(self,M):
        return [self.native(M,i) for i in range(len(self.obs))]
    def grouped(self,R):
        return {di:[(self.obs[i][1],self.obs[i][2],R[i]) for i in rr] for di,rr in self.by.items()}
    def raw(self,R,j):
        return D.raw_ledger(self.grouped(R),j,self.overlap)
    def gate(self,R):
        return D.gate(self.grouped(R),self.overlap)

class Index:
    def __init__(self,raw,o):
        self.raw=raw;self.o=o;self.S=T.trie(raw.examples(),o);n=len(self.S)
        self.parent=[None]*n;self.path=[None]*n;self.anc=[None]*n;self.path[0]=();self.anc[0]=(0,)
        self.children=[[] for _ in range(n)]
        for p,R in enumerate(self.S):
            assert self.path[p] is not None
            for u,(v,d) in R.items():
                if d is not None:
                    assert p<d and self.parent[d] is None
                    self.parent[d]=(p,u);self.path[d]=self.path[p]+(u,);self.anc[d]=self.anc[p]+(d,);self.children[p].append(d)
        self.node_events=[set() for _ in range(n)];self.paths={}
        for i in raw.complete:
            di,p,e,a,b,r,k,q=raw.obs[i];s=0;P=[]
            for u,y in T.pairs(a,b,r,o):
                self.node_events[s].add(i);P.append((s,u,y))
                if y!=T.AI[T.EOS]:
                    d=self.S[s][u][1];assert d is not None;s=d
            self.paths[i]=tuple(P)
        # DFS subtree intervals for autodetect exact propagation scope bound.
        self.pre=[0]*n;self.post=[0]*n;tick=0;stack=[(0,False)]
        while stack:
            p,end=stack.pop()
            if end:self.post[p]=tick;continue
            self.pre[p]=tick;tick+=1;stack.append((p,True))
            for d in reversed(self.children[p]):stack.append((d,False))
        assert tick==n
    def replay(self,delta):
        c=[0]*len(self.S)
        for i in range(1,len(c)):
            p,u=self.parent[i];c[i]=delta.get((c[p],u),0)
        return c
    def aggregate(self,color):
        C0=defaultdict(Counter)
        for p,R in enumerate(self.S):
            s=color[p]
            for u,(C,d) in R.items():C0[s,u].update(C)
        return dict(C0)
    def observed_delta(self,color):
        d={}
        for q in range(1,len(self.S)):
            p,u=self.parent[q];k=color[p],u;v=color[q]
            assert k not in d or d[k]==v;d[k]=v
        return d
    def subtree_bound(self,seeds):
        R=sorted((self.pre[p],self.post[p]) for p in seeds);n=0;a=b=-1
        for x,y in R:
            if x>=b:n+=max(0,b-a);a,b=x,y
            else:b=max(b,y)
        n+=max(0,b-a);return n

class Current:
    def __init__(self,I,M,j,key,marker):
        self.I=I;self.M=M;self.j=j;self.K=len(M.rows);self.key=key;self.marker=marker
        assert isinstance(M,C.SharedMode) and M.kind in ('U','M')
        self.delta={(s,u):M.next(s,u) for s in range(self.K) for u in range(T.N*T.N) if M.next(s,u)!=0}
        self.color=I.replay(self.delta);self.C=I.aggregate(self.color);self.modes={}
        for k in self.C:
            s,u=k;a=M.rows[s].get(u)
            self.modes[k]=T.N if a is None or a[1].p==M.q else a[1].payload[1]
        self.edge_occ=defaultdict(list);self.row_events=defaultdict(set);self.edge_support=Counter()
        for i in range(1,len(I.S)):
            p,u=I.parent[i];self.edge_occ[self.color[p],u].append(i);self.edge_support[self.color[p],u,self.color[i]]+=1
        for i,path in I.paths.items():
            for p,u,y in path:self.row_events[self.color[p],u].add(i)
        self.R=I.raw.all_ratios(M);self.ll,self.L=I.raw.raw(self.R,j);self.wire=D.outer(M,key,marker,j)
        g=F(j,256);self.factors=[1-g+g*v for v in self.R]
        self.max_gain_ratio=[(1-g+g/obs[7])/f if obs[6]!='miss' else F(1) for obs,f in zip(I.raw.obs,self.factors)]

class Overlay:
    def __init__(self,old,over):self.old=old;self.over=over
    def __getitem__(self,i):return self.over.get(i,self.old[i])
    def __len__(self):return len(self.old)
    def __iter__(self):return (self[i] for i in range(len(self)))

def propagate(cur,delta,mods):
    I=cur.I;seeds=set(q for k in mods for q in cur.edge_occ.get(k,()))
    bound=I.subtree_bound(seeds)
    if bound==len(I.S)-1:
        c=I.replay(delta);changed=[i for i,(a,b) in enumerate(zip(cur.color,c)) if a!=b]
        return c,changed,len(I.S)-1,bound,'direct'
    q=list(seeds);heapq.heapify(q);queued=set(seeds);seen=set();over={}
    while q:
        i=heapq.heappop(q);assert i not in seen;seen.add(i);p,u=I.parent[i]
        s=over.get(p,cur.color[p]);z=delta.get((s,u),0)
        if z!=cur.color[i]:
            over[i]=z
            for d in I.children[i]:
                if d not in queued:queued.add(d);heapq.heappush(q,d)
    return Overlay(cur.color,over),list(over),len(seen),bound,'sparse'

def change_counts(cur,color,changed):
    I=cur.I;dd=defaultdict(Counter)
    for p in changed:
        a,b=cur.color[p],color[p];assert a!=b
        for u,(h,d) in I.S[p].items():dd[a,u].subtract(h);dd[b,u].update(h)
    C0=dict(cur.C);mode=dict(cur.modes);changed_modes=set();touched=set()
    for k,z in dd.items():
        if not any(z.values()):continue
        old=C0.get(k,Counter());h=Counter(old);h.update(z);assert all(v>=0 for v in h.values())
        h=+h;touched.add(k)
        prior=mode.get(k,T.N)
        if h:
            C0[k]=h;y,_=C.local_mode(h,cur.M.q,cur.M.g);mode[k]=y
        else:
            C0.pop(k,None);mode.pop(k,None);y=T.N
        if y!=prior:changed_modes.add(k)
    return C0,mode,changed_modes,touched

def build_model(cur,color,C0,mode,delta,changed):
    I=cur.I;ids=sorted({s for s,u in C0});assert ids[0]==0;remap={a:i for i,a in enumerate(ids)}
    # Only transitions traversed by observed nonEOS edges retained. Removing
    # others preserves these training paths; unforeseen inputs explicit fallback.
    # Update observed transition support only edges whose parent or child
    # color changed; no full trajectory scan for sparse candidates.
    E=set(changed)
    for p in changed:E.update(I.children[p])
    H=Counter(cur.edge_support)
    for q0 in E:
        p,u=I.parent[q0];a=(cur.color[p],u,cur.color[q0]);b=(color[p],u,color[q0])
        H[a]-=1;H[b]+=1
    assert all(v>=0 for v in H.values());used={}
    for (s,u,d),n in H.items():
        if n:
            assert (s,u) not in used or used[s,u]==d
            used[s,u]=d
    rows=[{} for _ in ids];g=cur.M.g;q=cur.M.q
    for (s,u),h in C0.items():
        d=used.get((s,u),0);assert (s,u) not in used or delta.get((s,u),0)==d
        y=mode.get((s,u),T.N)
        a=T.Choice(b'\0',q) if y==T.N or g==0 else T.Choice(bytes([1,y,g]),tuple((256-g)*v/256+(F(g,256) if i==y else 0) for i,v in enumerate(q)))
        if d==0 and a.p==q:continue
        rows[remap[s]][u]=(remap[d],a)
    M=C.SharedMode(cur.M.o,'U' if len(ids)==1 else 'M',cur.M.Q,rows,g)
    return M,remap

def edit_model(cur,mods,dist=None,redirect=None):
    # dist=None single/multi same-K edit; otherwise new state is a clone
    # of destination dist, selected incoming observed edges redirected.
    delta=dict(cur.delta)
    if dist is not None:
        k=cur.K
        for u in range(T.N*T.N):
            v=cur.delta.get((dist,u),0)
            if v:delta[k,u]=v
        for key in redirect:
            assert cur.delta.get(key,0)==dist
            delta[key]=k
        changes=set(redirect)
    else:
        changes=set(mods)
        for k,v in mods.items():
            if v:delta[k]=v
            else:delta.pop(k,None)
    color,changed,vis,bound,backend=propagate(cur,delta,changes)
    if dist is not None and not any(color[i]==cur.K for i in changed):
        return None,dict(visited=vis,bound=bound,backend=backend,reason='unused birth')
    C0,mode,cm,ct=change_counts(cur,color,changed)
    M,remap=build_model(cur,color,C0,mode,delta,changed);W=D.outer(M,cur.key,cur.marker,cur.j)
    price=8*(len(W)-len(cur.wire));aff=set(cur.I.raw.prefix)
    for p in changed:aff.update(cur.I.node_events[p])
    for k in cm:aff.update(cur.row_events.get(k,()))
    g=F(cur.j,256);diag=dict(visited=vis,bound=bound,backend=backend,changed_nodes=len(changed),
        touched_count_rows=len(ct),changed_modes=len(cm),affected_events=len(aff),price_bits=price)
    if not cur.I.raw.overlap:
        # Full raw factor likelihood upper P_native<=1 for exact changed set.
        if price>0:
            U=C.ratio_ledger(Counter(cur.max_gain_ratio[i] for i in aff))
            if X.certificate(U,price,T.PREC)['sign']<=0:
                diag['reason']='exact raw upper prune';return None,diag
        R={i:cur.I.raw.native(M,i) for i in aff};L=C.ratio_ledger(Counter((1-g+g*v)/cur.factors[i] for i,v in R.items()))
    else:
        # Overlapping atoms: general exact doc DAG replay; local product invalid.
        R=cur.I.raw.all_ratios(M);ll,A=cur.I.raw.raw(R,cur.j);L=T.sumledger([(A,1),(cur.L,-1)])
        diag['affected_events']=len(R);diag['overlap_fallback']=True
    z=X.certificate(L,price,T.PREC)['sign'];diag['sign']=z
    if z<=0:return None,diag
    return dict(M=M,W=W,L=L,price=price,color=color,remap=remap,C={(remap[s],u):h for (s,u),h in C0.items()},
                spec=('birth',dist,tuple(redirect)) if dist is not None else ('edit',tuple(sorted(mods.items()))),diag=diag),diag

def proposals(cur):
    I=cur.I;groups=defaultdict(dict)
    # All observed single edits of existing states.
    for key,occ in cur.edge_occ.items():
        old=cur.delta.get(key,0)
        for d in range(cur.K):
            if d!=old:yield ('edit',{key:d},None,None),len(occ)
    # Raw future-label conflict groups of incoming transition keys to one
    # destination. Generate from ALL observed suffix lengths, then dedup.
    H=defaultdict(lambda:defaultdict(Counter));incoming=defaultdict(set)
    for k,occ in cur.edge_occ.items():incoming[cur.delta.get(k,0)].add(k)
    for p,R in enumerate(I.S):
        path=I.path[p];anc=I.anc[p]
        for u,(h,z) in R.items():
            for j in range(1,len(anc)):
                child=anc[j];a,v=I.parent[child];k=cur.color[a],v;d=cur.color[child];suf=path[j:]+(u,)
                H[d,suf][k].update(h)
    cand={}
    for d,K in incoming.items():
        for k in K:cand[d,(k,)]=0
    for (d,t),R in H.items():
        A=Counter();G=defaultdict(set)
        for k,h in R.items():
            A.update(h);y=max(h,key=lambda z:(h[z],-z));m=h[y]
            if sum(v==m for v in h.values())==1:G[y].add(k)
        for K in G.values():
            a=Counter()
            for k in K:a.update(R[k])
            b=A-a;gain=max(a.values(),default=0)+max(b.values(),default=0)-max(A.values(),default=0)
            key=(d,tuple(sorted(K)));cand[key]=max(cand.get(key,0),gain)
    for (d,K),score in sorted(cand.items(),key=lambda x:(-x[1],-len(x[0][1]),x[0])):
        yield ('birth',None,d,K),score

def verify_candidate(cur,p):
    # Independent full replay of selected candidate. exact whole score ratio,
    # actual state/count equality and actual wire. No selected edit applied
    # until verified.
    M=p['M'];v=Current(cur.I,M,cur.j,cur.key,cur.marker)
    assert v.color==[p['remap'][x] for x in p['color']] and v.C==p['C'] and v.wire==p['W']
    A=T.sumledger([(v.L,1),(cur.L,-1)])
    assert X.compare_ledgers(A,0,p['L'],0,T.PREC)['sign']==0
    assert X.certificate(A,p['price'],T.PREC)['sign']>0
    return v

def reopt(cur):
    # Full conditional shared mode/noise proposal then exact raw price
    # acceptance. Outer gate exact optimum for currently selected law.
    I=cur.I;d=I.observed_delta(cur.color);M,_=C.shared_from_counts(cur.C,d,cur.M.Q,cur.M.o,cur.M.kind,cur.K)
    R=I.raw.all_ratios(M);j,(ll,L),checks=I.raw.gate(R);W=D.outer(M,cur.key,cur.marker,j)
    if X.compare_ledgers(L,8*len(W),cur.L,8*len(cur.wire),T.PREC)['sign']>0:return Current(I,M,j,cur.key,cur.marker),True
    j,(ll,L),checks=I.raw.gate(cur.R);W=D.outer(cur.M,cur.key,cur.marker,j)
    if X.compare_ledgers(L,8*len(W),cur.L,8*len(cur.wire),T.PREC)['sign']>0:return Current(I,cur.M,j,cur.key,cur.marker),True
    return cur,False

def train(cur,seconds):
    t=time.perf_counter();deadline=t+seconds;history=[];diag=Counter();complete=True
    while time.perf_counter()<deadline:
        Q=list(proposals(cur));diag['generated']+=len(Q);best=None;complete_round=True
        # Actual structural signal/occurrence evidence priority; exact score
        # selection among evaluated candidates, no prior or global claim.
        Q.sort(key=lambda x:(-x[1],str(x[0])))
        for spec,signal in Q:
            if time.perf_counter()>=deadline:complete_round=False;break
            typ,mods,d,G=spec
            p,z=edit_model(cur,mods,dist=d,redirect=G);diag['evaluated']+=1;diag[z['backend']]+=1
            for k in ('visited','bound','changed_nodes','touched_count_rows','affected_events'):
                diag[k]+=z.get(k,0)
            if p is None:
                diag[z.get('reason','no strict raw gain')]+=1;continue
            diag['positive']+=1
            if best is None or X.compare_ledgers(p['L'],p['price'],best['L'],best['price'],T.PREC)['sign']>0:best=p
        if best is None:
            complete=complete_round;break
        old=cur;cur=verify_candidate(cur,best);cur,changed=reopt(cur)
        history.append(dict(spec=best['spec'],K=cur.K,wire=len(cur.wire),raw_gain=cur.ll,
                            raw_net=cur.ll-8*len(cur.wire)*math.log(2),verified=True,reopt=changed,
                            round_complete=complete_round,proposal_diag=best['diag']))
        print(json.dumps({'accepted_native_edit':history[-1]}),flush=True)
        if not complete_round:complete=False;break
    else:complete=False
    return cur,dict(history=history,ledger=dict(diag),complete=complete,wall_s=time.perf_counter()-t)
