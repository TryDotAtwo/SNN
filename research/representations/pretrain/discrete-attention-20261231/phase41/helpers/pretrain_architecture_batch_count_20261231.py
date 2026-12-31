"""Exact grouped multi-candidate count-credit with sparse shared frontier.
Candidate masks are local to one batch. No source data. All actual reads
partition representative execution, actual writes and additive deltas shared.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter
from collections.abc import Mapping
from heapq import heappush,heappop
from time import perf_counter
import pretrain_architecture_address_frontier_20261231 as A
import pretrain_architecture_count_frontier_20261231 as C
ABSENT=A.ABSENT

def bits(M):
    while M:
        b=M&-M;M^=b;yield b
def rawbytes(M):return (M.bit_length()+7)//8
def addgroup(G,v,M):
    if M:G[v]=G.get(v,0)|M

class Part:
    """Disjoint actual exceptional value masks; baseline implicit."""
    def __init__(self,G):
        self.G={v:M for v,M in G.items()if M};self.dirty=0;self.payload=0
        for M in self.G.values():
            assert not (self.dirty&M);self.dirty|=M;self.payload+=rawbytes(M)
        self.payload+=rawbytes(self.dirty)
    def rep(self,b,default,stats=None):
        if not self.dirty&b:return default
        for v,M in self.G.items():
            if stats is not None:stats['value_group_tests']+=1
            if M&b:return v
        raise AssertionError('dirty without class')
    def returned(self,b,base,default,ALL,stats):
        v=self.rep(b,base,stats);w=default if v is ABSENT else v
        # ABSENT and an explicit equal-to-default value can produce same
        # semantic read. Compare returned values, not mere stored identity.
        M=self.G.get(w,0)
        if default==w and w is not ABSENT:M|=self.G.get(ABSENT,0)
        if (default if base is ABSENT else base)==w:M|=ALL^self.dirty
        assert M&b
        return w,M
    def additive(self,b,base,ALL,stats):
        v=self.rep(b,0,stats);M=self.G.get(v,0)if v else ALL^self.dirty
        return base+v,M

EMPTY=Part({})
def assign(G,M,v,default,stats):
    if not M:return
    for w,Z in list(G.items()):
        stats['partition_group_steps']+=1
        hit=Z&M
        if hit:
            if Z^hit:G[w]=Z^hit
            else:del G[w]
    if v!=default:addgroup(G,v,M)
def rebase(old,pre,post,assignments,ALL,stats):
    G=dict(old.G)
    if pre!=post:addgroup(G,pre,ALL^old.dirty)
    for M,v in assignments:assign(G,M,v,post,stats)
    G.pop(post,None)
    return Part(G)
def shift(old,M,d,stats):
    G={};left=M
    for v,Z in old.G.items():
        stats['partition_group_steps']+=1
        hit=Z&M;left^=hit;addgroup(G,v,Z^hit)
        if v+d:addgroup(G,v+d,hit)
    if d:addgroup(G,d,left)
    return Part(G)

class GroupEnv:
    """One actual representative event, refine membership at every
    semantic returned read. Event-local writes are common to group and not
    globally committed until all groups processed."""
    def __init__(self,B,t,mask,MP,CP,PP,ALL,pre,npre,stats):
        self.B=B;self.t=t;self.mask=mask;self.b=mask&-mask;self.M=MP;self.C=CP;self.P=PP;self.ALL=ALL
        self.pre=pre;self.npre=npre;self.local={};self.stats=stats
    def parameter(self,k,default=ABSENT):
        self.stats['param_reads']+=1
        v,M=self.P.get(k,EMPTY).returned(self.b,self.B.params.get(k,ABSENT),default,self.ALL,self.stats)
        self.mask&=M;return v
    def _base(self,k):
        if k not in self.pre:self.pre[k]=self.B.before(k,self.t);self.stats['version_queries']+=1
        return self.pre[k]
    def read(self,k,default=ABSENT):
        self.stats['reads']+=1
        if k in self.local:
            v=self.local[k];return default if v is ABSENT else v
        v,M=self.M.get(k,EMPTY).returned(self.b,self._base(k),default,self.ALL,self.stats)
        self.mask&=M;return v
    def write(self,k,v):self.stats['writes']+=1;self.local[k]=v
    def delete(self,k):self.write(k,ABSENT)
    def _count(self,k):
        self.stats['count_reads']+=1
        if k not in self.npre:self.npre[k]=self.B.count_before(k,self.t);self.stats['count_version_queries']+=1
        v,M=self.C.get(k,EMPTY).additive(self.b,self.npre[k],self.ALL,self.stats)
        assert v>=0;self.mask&=M;return v
    def count(self,q,y):return self._count(C.cell(q,y))
    def total(self,q):return self._count(C.row(q))

class Batch:
    """Shared sparse event scheduler. Physical mask cap measures actual
    mask payload bytes, NOT Python metadata/RAM/rational scratch."""
    def __init__(self,B,edits):
        self.B=B;self.edits=tuple(B.normalized_edit(e)for e in edits);self.K=len(edits);assert self.K>0
        self.ALL=(1<<self.K)-1;P=defaultdict(dict)
        for j,e in enumerate(self.edits):
            for k,v in e.items():addgroup(P[k],v,1<<j)
        self.P={k:Part(G)for k,G in P.items()};self.M={};self.C={}
        self.ps=sum(p.payload for p in self.P.values())+rawbytes(self.ALL)
        self.stats=dict(candidates=self.K,param_groups=sum(len(p.G)for p in self.P.values()),param_mask_bytes=self.ps,
                        events_scheduled=0,expiry_events=0,active_candidate_events=0,group_executions=0,
                        changed_candidate_labels=0,changed_label_groups=0,reads=0,writes=0,param_reads=0,
                        count_reads=0,version_queries=0,count_version_queries=0,index_queries=0,heap_push=0,heap_pop=0,
                        value_group_tests=0,partition_group_steps=0,peak_overwrite_groups=0,peak_count_groups=0,
                        peak_mask_payload=self.ps,peak_scheduled=0,peak_pending_assignments=0)
        self.mgroups=0;self.cgroups=0;self.maskbytes=self.ps;self.status='new'
    def run(self,max_groups=None,max_mask_bytes=None):
        B=self.B;T=len(B.tape);Q=A.Indexed();P=[];serial=0;S=self.stats
        def cap():
            if max_mask_bytes is not None and self.maskbytes>max_mask_bytes:raise A.Limit()
        def put(kind,k,v):
            G=self.M if kind=='M'else self.C;old=G.get(k,EMPTY)
            d=len(v.G)-len(old.G);p=self.maskbytes+v.payload-old.payload
            # Do not commit over-cap persistent mask state. Newly computed
            # temporary Part is real scratch, reported separately.
            S['peak_temporary_part_payload']=max(S.get('peak_temporary_part_payload',0),v.payload)
            if max_mask_bytes is not None and p>max_mask_bytes:raise A.Limit()
            self.maskbytes=p
            if kind=='M':self.mgroups+=d
            else:self.cgroups+=d
            if v.G:G[k]=v
            else:G.pop(k,None)
            S['peak_overwrite_groups']=max(S['peak_overwrite_groups'],self.mgroups)
            S['peak_count_groups']=max(S['peak_count_groups'],self.cgroups)
            S['peak_mask_payload']=max(S['peak_mask_payload'],self.maskbytes);cap()
        def ppush(t,k,i):
            nonlocal serial
            serial+=1;heappush(P,(t,serial,k,i));S['heap_push']+=1
        def schedule(kind,k,t):
            key=kind,k
            if Q.discard(key):S['heap_pop']+=1
            G=self.M if kind=='M'else self.C
            if k not in G:return
            S['index_queries']+=1
            if kind=='M':q=B.next_access(k,t)
            else:
                v=B.next_count(k,t);q=None if v is None else (v,'R')
            if q is not None:Q.insert(q[0],key,q[1]);S['heap_push']+=1
            S['peak_scheduled']=max(S['peak_scheduled'],len(Q))
        try:
            cap()
            for k in self.P:
                z=B.uses.get(k,())
                if z:ppush(z[0],k,0)
            while True:
                t=min(P[0][0]if P else T,Q.first()[0]if Q else T)
                if t==T:break
                S['events_scheduled']+=1;active=0;MK=set();CK=set()
                while P and P[0][0]==t:
                    _,_,k,i=heappop(P);S['heap_pop']+=1
                    active|=self.P[k].dirty;z=B.uses[k];i+=1
                    if i<len(z):ppush(z[i],k,i)
                while Q and Q.first()[0]==t:
                    _,_,(kind,k),z=Q.pop();S['heap_pop']+=1
                    if kind=='M':
                        MK.add(k)
                        if z=='R':active|=self.M[k].dirty
                    else:CK.add(k);active|=self.C[k].dirty
                if not active:
                    S['expiry_events']+=1
                    for k in MK:put('M',k,EMPTY)
                    assert not CK
                    continue
                S['active_candidate_events']+=active.bit_count();remaining=active
                ctx,x=B.tape[t];old=B.events[t];W=defaultdict(list);D=defaultdict(list);pre={};npre={}
                while remaining:
                    if max_groups is not None and S['group_executions']>=max_groups:raise A.Limit()
                    E=GroupEnv(B,t,remaining,self.M,self.C,self.P,self.ALL,pre,npre,S)
                    q=C.execute(B.P,E,ctx,x);M=E.mask
                    assert M and M&E.b and M&remaining==M
                    remaining^=M;S['group_executions']+=1
                    for k,v in E.local.items():W[k].append((M,v))
                    if q!=old.bucket:
                        S['changed_candidate_labels']+=M.bit_count();S['changed_label_groups']+=1
                        for k,d in ((C.cell(old.bucket,x),-1),(C.row(old.bucket),-1),(C.cell(q,x),1),(C.row(q),1)):
                            D[k].append((M,d))
                S['peak_pending_assignments']=max(S['peak_pending_assignments'],sum(map(len,W.values()))+sum(map(len,D.values())))
                S['peak_pending_mask_payload']=max(S.get('peak_pending_mask_payload',0),sum(rawbytes(M)for A0 in (*W.values(),*D.values())for M,v in A0))
                inactive=self.ALL^active
                keys=set(old.writes)|set(W)
                for k in keys:
                    if k not in pre:pre[k]=B.before(k,t);S['version_queries']+=1
                    a=pre[k];b=old.writes.get(k,a);Z=W.get(k,[])
                    if k in old.writes and inactive:Z=Z+[(inactive,b)]
                    put('M',k,rebase(self.M.get(k,EMPTY),a,b,Z,self.ALL,S))
                # Common additive increment is algebraic; only labels
                # differing from baseline add these exact candidate masks.
                for k,Z in D.items():
                    G=self.C.get(k,EMPTY)
                    for M,d in Z:G=shift(G,M,d,S)
                    if G.G:
                        n=B.count_before(k,t+1);assert all(n+d>=0 for d in G.G)
                    put('C',k,G)
                for k in keys|MK:schedule('M',k,t+1)
                for k in set(D)|CK:schedule('C',k,t+1)
            S['heap_swaps']=Q.swaps;S['final_overwrite_groups']=self.mgroups;S['final_count_groups']=self.cgroups
            self.status='exact'
        except A.Limit:self.status='unresolved'
        return self
    def delta(self,j):
        assert self.status=='exact'and 0<=j<self.K;b=1<<j
        return {k:p.rep(b,0)for k,p in self.C.items()if p.dirty&b}
    def final_store(self,j):
        assert self.status=='exact'and 0<=j<self.K;b=1<<j;D=dict(self.B.final)
        for k,p in self.M.items():
            if p.dirty&b:
                v=p.rep(b,ABSENT)
                if v is ABSENT:D.pop(k,None)
                else:D[k]=v
        return D

class ParamView(Mapping):
    def __init__(self,D,e):self.D=D;self.e=e
    def __getitem__(self,k):
        v=self.e.get(k,self.D.get(k,ABSENT))
        if v is ABSENT:raise KeyError(k)
        return v
    def __iter__(self):
        for k in self.D:
            if self.e.get(k,self.D[k])is not ABSENT:yield k
        for k,v in self.e.items():
            if k not in self.D and v is not ABSENT:yield k
    def __len__(self):return sum(1 for _ in self)

class BitCounts:
    """Packed positive exponent count per exact rational factor class."""
    def __init__(self):self.p=[];self.union=0;self.add_ops=0
    def add(self,M):
        self.union|=M;i=0
        while M:
            self.add_ops+=1
            if i==len(self.p):self.p.append(M);break
            a=self.p[i];self.p[i]=a^M;M&=a;i+=1
    def payload(self):return rawbytes(self.union)+sum(rawbytes(M)for M in self.p)
    def apply(self,v,out):
        n=0
        for b in bits(self.union):
            k=sum((1<<i)for i,M in enumerate(self.p)if b&M)
            assert k>0;out[b.bit_length()-1]*=v**k;n+=1
        return n

def score_batch(R,head,cache=None,max_factor_mask_bytes=None):
    """Exact grouped prior/count intersections; bounded factor-mask
    payload via flush. Actual rational result array separately charged."""
    assert R.status=='exact';B=R.B;K=R.K;ALL=R.ALL;cache=cache or C.RiseCache();f0=cache.factors
    P=defaultdict(lambda:[0,None]);fixed_all=True
    for j,e in enumerate(R.edits):
        sig=j if head.deps is None else frozenset((k,v)for k,v in e.items()if k in head.deps)
        z=P[sig];z[0]|=1<<j;z[1]=j
        fixed_all &= head.fixed(e)
    out=[F(1)]*K;Fbag={};payload=0;peak=0;adds=0;flushed=0;applied=0;bpops=0;factor_contributions=0;prior_rows=0
    def flush():
        nonlocal payload,flushed,applied,bpops
        for v,Z in Fbag.items():applied+=Z.apply(v,out);bpops+=Z.add_ops
        Fbag.clear();payload=0;flushed+=1
    def add(v,M):
        nonlocal payload,peak,adds,applied,factor_contributions
        if v==1 or not M:return
        factor_contributions+=M.bit_count();adds+=1
        # If one mask alone cannot fit, directly apply to its members; no
        # hidden over-cap factor-state retention.
        if max_factor_mask_bytes is not None and 2*rawbytes(M)>max_factor_mask_bytes:
            for b in bits(M):out[b.bit_length()-1]*=v;applied+=1
            return
        z=Fbag.get(v);old=z.payload()if z else 0
        # Safe payload upper: addition affects <= existing planes+one, at
        # most max existing/mask length each. Flush before over-cap commit.
        u=2*rawbytes(M)if z is None else (len(z.p)+2)*max([rawbytes(M),rawbytes(z.union)]+[rawbytes(p)for p in z.p])
        if max_factor_mask_bytes is not None and payload-old+u>max_factor_mask_bytes:
            flush();z=None;old=0
        if z is None:z=BitCounts();Fbag[v]=z
        z.add(M);p=z.payload();payload+=p-old;peak=max(peak,payload)
        assert max_factor_mask_bytes is None or payload<=max_factor_mask_bytes
    keys=set(R.C)if fixed_all else set(B.final_counts)|set(R.C);rows={}
    for k in keys:rows.setdefault(k[1],[]).append(k)
    for q,keys in rows.items():
        a0,n0=head.values(q,B.params);prior_rows+=1;U={}
        for sig,(M,j)in P.items():
            if head.fixed(R.edits[j]):a,n=a0,n0
            else:
                a,n=head.values(q,ParamView(B.params,R.edits[j]));prior_rows+=1
            U[a,n]=U.get((a,n),0)|M
        for k in keys:
            p=R.C.get(k,EMPTY);Z=list(p.G.items())
            if not fixed_all and ALL^p.dirty:Z.append((0,ALL^p.dirty))
            n=B.final_counts[k];a=(a0[k[2]]if k[0]=='count-cell'else n0)+B.initial_counts[k]
            for d,M in Z:
                for (v,w),N in U.items():
                    G=M&N
                    if not G:continue
                    b=(v[k[2]]if k[0]=='count-cell'else w)+B.initial_counts[k]
                    if a==b:
                        if not d:continue
                        z=cache.delta(a,n,d)
                    else:z=cache.rise(b,n+d)/cache.rise(a,n)
                    add(z if k[0]=='count-cell'else 1/z,G)
    if Fbag:flush()
    return out,dict(rising_factors=cache.factors-f0,prior_config_groups=len(P),actual_prior_evaluations=prior_rows,
                    factor_mask_additions=adds,candidate_factor_incidence=factor_contributions,
                    applied_factor_powers=applied,bitplane_ops=bpops,peak_factor_mask_payload=peak,flushes=flushed)

class Plain:
    """Full count-only baseline prep (no dependency indices), strong
    direct comparator for integrated likelihood, not ordered factors."""
    def __init__(self,P,tape,params,initial=(),counts=()):
        self.P=P;self.tape=tuple(tape);self.params=dict(params);self.initial=dict(initial);self.initial_counts=C.init_counts(counts)
        E=C.Env(self.params,self.initial,self.initial_counts,False)
        for ctx,x in self.tape:q=C.execute(P,E,ctx,x);E._increment(q,x)
        self.final=dict(E.store);self.final_counts=E.C-self.initial_counts
    normalized_edit=A.Trace.normalized_edit;candidate_params=A.Trace.candidate_params

def parameter_payload(edits):
    """Exact raw bitmask byte count WITHOUT constructing high-bit masks."""
    P={};Q={}
    for j,e in enumerate(edits):
        for k,v in e.items():P[k,v]=j;Q[k]=j
    return (len(edits)+7)//8+sum(j//8+1 for j in P.values())+sum(j//8+1 for j in Q.values())

def iter_batches(B,head,edits,mask_cap=None,factor_cap=None,max_groups=None,fallback=True):
    """Streaming exact scores with actual mask-resource-driven grouping.
    If full batch cannot fit, group by edited parameter support (shared
    actual direct-use sets), then split remaining over-cap groups. Abandoned
    replay charged; individual fallback not subject to mask-only cap.
    Does not claim universal physical optimum or strict total-RAM bound."""
    E=tuple(B.normalized_edit(e)for e in edits);cache=C.RiseCache()
    def split(J):
        G=defaultdict(list)
        for j in J:G[frozenset(E[j])].append(j)
        if len(G)>1:return list(G.values())
        k=len(J)//2;return [J[:k],J[k:]]
    def go(J):
        V=[E[j]for j in J];p=parameter_payload(V);abandoned=None
        if mask_cap is None or p<=mask_cap:
            R=Batch(B,V).run(max_groups,mask_cap)
            if R.status=='exact':
                z,s=score_batch(R,head,cache,factor_cap)
                yield dict(status='exact',indices=tuple(J),ratios=z,walk=R.stats,score=s,mode='batch')
                return
            abandoned=R.stats;del R
        if len(J)>1:
            yield dict(status='split',indices=tuple(J),param_payload=p,abandoned=abandoned)
            for G in split(J):yield from go(G)
        elif fallback:
            r=C.score(B,head,V[0],cache)
            yield dict(status='exact',indices=tuple(J),ratios=[r['ratio']],mode='single',walk=r['stats'],
                       score=r['score_cost'],abandoned=abandoned,param_payload=p)
        else:yield dict(status='unresolved',indices=tuple(J),param_payload=p,abandoned=abandoned)
    if E:yield from go(list(range(len(E))))
