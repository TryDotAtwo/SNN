"""Exact paid context gate learning with FP proposal only.
Fixed K and frozen QCC/QCT incumbent. Shared dictionary/tree mapping
births/merges. Actual source/query bytes, no answer labels.
"""
from collections import defaultdict,Counter
from fractions import Fraction as F
from math import log,log1p,ceil,isfinite
from time import perf_counter
from pathlib import Path
from hashlib import sha256
import base64,json,resource,sys
import numpy as np
import raw_query_gate as G
from raw_query_copy import gain,score
from big_factor_log_intervals import bounded

LN2=log(2)
class Budget:
    def __init__(self,seconds,memory_KiB=None,started=None):
        self.started=perf_counter() if started is None else started
        if seconds<0:raise ValueError('nonnegative explicit elapsed budget')
        self.end=self.started+seconds;self.mem=memory_KiB
    def live(self):return perf_counter()<self.end and (self.mem is None or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=self.mem)
    def check(self):
        if not self.live():raise TimeoutError('elapsed/observed RSS budget')
    def secs(self):return perf_counter()-self.started

class Plan:
    """Frozen frame incidence. Exact change replay is restricted to
    every affected frame, never only sampled or FP-favored paths."""
    def __init__(self,I,D,M,budget):
        t=perf_counter();self.I=I;self.D=tuple(D);self.M=M;self.uses=[[]for _ in range(I.n)];self.P=[]
        self.initial=M;self.wire=M.pack();self.initial_wire=self.wire;self.trials=0;self.replayed=0;self.changed_positions=0;self.ambiguous=0;self.screen_pruned=0;self.unscreened=0;self.screen_records=0
        for i,f in enumerate(D):
            budget.check()
            if f.f.N:
                for u in sorted(set(f.ids[:-1])):self.uses[u].append(i)
            self.P.append(f.exact(M))
        self.initial_P=tuple(self.P);self.initial_NLL=bounded(score(self.P).items(),F(1,4))[:2];self.total_gain=(F(0),F(0));budget.check();self.seconds=perf_counter()-t
    def affected(self,M):
        A=tuple(i for i,(a,b) in enumerate(zip(self.M.rows,M.rows)) if a!=b)
        if M.K!=self.M.K:
            D=tuple(i for i,f in enumerate(self.D) if f.f.N and any(M.rows[u][1] or self.M.rows[u][1] for u in f.ids[:-1]))
        else:D=tuple(sorted({i for u in A for i in self.uses[u]}))
        return A,D
    def screen_group(self,A,D,min_fee,budget):
        # Optional exact position-relaxation screen. Caller admission
        # must charge this replay as a probe, not claim free pruning.
        U=[]
        for i in D:
            budget.check();U.append(self.D[i].upper(self.M,A));self.screen_records+=1
        lo,hi=gain([self.P[i] for i in D],U,min_fee)
        if hi<=0:self.screen_pruned+=1;return True
        return False
    def trial(self,M,budget):
        budget.check();w=M.pack()
        if w==self.wire:return None
        A,D=self.affected(M);N=[]
        for i in D:
            budget.check();N.append(self.D[i].exact(M));self.replayed+=1
        budget.check()
        fee=len(w)-len(self.wire);g=gain([self.P[i] for i in D],N,fee);self.trials+=1
        if g[0]<=0<g[1]:self.ambiguous+=1
        if g[0]<=0:return None
        budget.check()
        old=self.M
        for i,v in zip(D,N):self.P[i]=v
        self.M=M;self.wire=w;self.total_gain=(self.total_gain[0]+g[0],self.total_gain[1]+g[1]);self.changed_positions+=sum(sum(self.D[i].ids[j] in A for j in range(self.D[i].L)) for i in D)
        return dict(gain_bits=tuple(map(str,g)),old_bytes=len(old.pack()),new_bytes=len(w),changed_rows=len(A),affected_frames=len(D),
            gate_pool=tuple(sorted(set(M.rows))),seconds=budget.secs())

def subtree(I,x):
    v=np.array(x,dtype=np.float64,copy=True)
    for i in range(I.n-1,0,-1):v[I.parents[i]]+=v[i]
    return v

class Profiles:
    """One raw posterior pass. Floating arrays used ONLY for ordering
    legal gate proposals. No floating result accepts a model."""
    def __init__(self,P,budget):
        t=perf_counter();I=P.I;ids=[];a=[];c=[];skip=[];C=np.zeros((I.n,2));rel=0.;self.P=P
        for f in P.D:
            budget.check();s,S,R=f.profile(P.M);rel+=s
            for u,x,y,z in S:ids.append(u);a.append(x);c.append(y);skip.append(z)
            for u,(x,y) in R.items():C[u,0]+=x;C[u,1]+=y
        self.ids=np.asarray(ids,dtype=np.int64);self.a=np.asarray(a);self.c=np.asarray(c);self.skip=np.asarray(skip);self.counts=C;self.sub=subtree(I,C);self.cache={};self.rel=rel;self.seconds=perf_counter()-t
    def unary(self,row,budget):
        if row in self.cache:return self.cache[row]
        budget.check();r=G.rate(row)
        # Exact formula for changing ONE observed prefix gate:
        # skip + (1-r) A + r C. Log-sum in FP to avoid underflow.
        v=np.logaddexp(self.skip,np.logaddexp(log1p(-r)+self.a,(log(r)+self.c) if r else float('-inf')))/LN2
        if not np.all(np.isfinite(v)):raise ArithmeticError('defer unreliable FP unary proposal')
        x=np.bincount(self.ids,weights=v,minlength=self.P.I.n);self.cache[row]=x;return x
    def menu(self,budget):
        P=self.P;I=P.I;R=set(P.M.rows);R.add(G.OFF)
        offered=set(R)
        # Actual per-row and pooled suffix-subtree posterior exposure.
        # Dyadic row proposals through observed exposure resolution;
        # each local estimate proposes nearest dyadic lattice point.
        for C in (self.counts,self.sub):
            for a,b in C:
                budget.check();n=a+b
                if n<=0 or b<=0:continue
                r=b/n;d=2;limit=max(2,2*ceil(n))
                while d<=limit:
                    k=max(1,min(d-1,round(r*d)));offered.add(G.tickets((d-k,k)));d*=2
        return tuple(sorted(offered,key=lambda r:(G.gatewire(r),r)))

def tree_label(I,R,U):
    """O(nodes * pool) max-sum proposal for fixed dictionary IDs.
    Parent inheritance exception charge is its exact mapping payload.
    Global header/count/dictionary occupancy and actual raw law are
    DIFFERENT; final full model price and likelihood decide."""
    n,k=U.shape
    F0=np.zeros((n,k));back=np.zeros((n,k),dtype=np.int64);S=np.array(U,dtype=np.float64,copy=True)
    indices=np.arange(k);idcost=np.array([8*len(G.put(j)) for j in range(k)],dtype=float)
    for u in range(n-1,-1,-1):
        v=S[u];q=v-(8*len(G.put(u))+idcost)
        # Inherit p (no payload), or choose best distinct q; including
        # p among q cannot beat inherit because override cost positive.
        r=int(np.argmax(q));best=q[r]
        choose=best>v;F0[u]=np.where(choose,best,v);back[u]=np.where(choose,r,indices)
        if u:S[I.parents[u]]+=F0[u]
    out=[int(np.argmax(S[0]-idcost))]
    for i in range(1,n):out.append(int(back[i,out[I.parents[i]]]))
    return tuple(R[r] for r in out),float(sum(U[i,r] for i,r in enumerate(out)))

def global_label(I,R,U):
    """Strong global-default exception proposal under same fixed row
    menu/additive physical absolute-ID payload, O(nodes * pool)."""
    n,k=U.shape;idx=np.arange(k);idcost=np.array([8*len(G.put(j)) for j in range(k)],dtype=float)
    C=np.array([8*len(G.put(i)) for i in range(n)])[:,None]+idcost[None,:]
    q=U-C;best=np.argmax(q,axis=1);v=q[np.arange(n),best]
    F0=np.maximum(U,v[:,None]);d=int(np.argmax(F0.sum(axis=0)-idcost))
    out=np.where(v>U[:,d],best,d)
    return tuple(R[int(r)] for r in out),float(U[np.arange(n),out].sum())

def proposals(P,profiles,budget,stats):
    """Stream one shared new gate row at a time. Cheap posterior
    complete-data score ranks all offered rates before allocating
    their per-position leaves. The exact candidate immediately
    follows proposal (no expensive full generation before trials)."""
    t=perf_counter();I=P.I;old=set(P.M.rows);old.add(G.OFF);menu=profiles.menu(budget);R0=tuple(sorted(old,key=lambda r:(G.gatewire(r),r)))
    stats.update(menu_rows=len(menu),role_pool=len(R0),labelings_built=0,distinct_wires=0,incomplete_generation=True)
    C=profiles.counts
    def expected(r):
        a,b=r;u=G.rate(r);A=C[:,0]*log1p(-u)
        if b:return A+C[:,1]*log(u)
        return np.where(C[:,1]>0,float('-inf'),A)
    # For the general OFF seed branch, use actual positive offered
    # row as finite reference for ranking only. Actual positive
    # incumbent already gives all rows a finite alternative.
    ref=R0 if any(b for a,b in R0) else R0+tuple(r for r in menu if r[1])[:1]
    best0=np.max(np.stack([expected(r) for r in ref],axis=1),axis=1)
    rank=[]
    for r in menu:
        budget.check()
        if r in old:continue
        u=expected(r);v=float(np.maximum(0,u-best0).sum())/LN2-8*len(G.gatewire(r))
        rank.append((v,r))
    rank.sort(key=lambda z:(-z[0],G.gatewire(z[1])));Q=set()
    for r in (None,*(r for s,r in rank)):
        budget.check()
        R=R0 if r is None else tuple(sorted((*R0,r),key=lambda a:(G.gatewire(a),a)));U=np.stack([profiles.unary(a,budget) for a in R],axis=1)
        built={}
        for method in (tree_label,global_label):
            rows,z=method(I,R,U);M=P.M.change(rows=rows);w=M.pack();stats['labelings_built']+=1
            if w==P.wire or w in Q:continue
            v=z-8*(len(w)-len(P.wire))
            old0=built.get(w)
            if old0 is None or v>old0[0]:built[w]=(v,M,method.__name__)
        for w,q in sorted(built.items(),key=lambda kv:(-kv[1][0],kv[0])):
            Q.add(w);stats['distinct_wires']+=1;stats['proposal_seconds_so_far']=perf_counter()-t
            yield q
        if r is not None:profiles.cache.pop(r,None)
    stats['incomplete_generation']=False;stats['proposal_seconds_so_far']=perf_counter()-t

def initial_proposals_off(P,budget):
    # If incumbent has no COPY, ordinary posterior counts cannot
    # birth one. Our approved actual experiment has positive QCC.
    # General fallback retains OFF and tries a principled one-copy
    # opportunity seed as FP-only reference, no unsupported claim.
    N=sum(f.L for f in P.D if f.f.N)
    if not N:return ()
    # A seed of one copy ticket relative to observed starts.
    return (G.Model.global_model(P.I,P.M.K,(max(1,N),1)),)

def fit(I,D,initial,budget):
    if not budget.live():raise TimeoutError('budget before exact incumbent')
    P=Plan(I,D,initial,budget);hist=[];rounds=[];seen={P.wire};complete=False;status='stopped by explicit resource budget'
    try:
        while budget.live():
            t=perf_counter();profiles=Profiles(P,budget)
            if not any(b for a,b in P.M.rows):
                # OFF prior profile gives direct single-position
                # utility. Positive seed supplies candidate rate menu
                # only (no unpriced law update).
                seed=initial_proposals_off(P,budget)
                if not seed:status='no nonempty source opportunities';complete=True;break
                class Dummy:pass
                Q=Dummy();Q.I=I;Q.D=P.D;Q.M=seed[0];aux=Profiles(Q,budget);profiles.counts=aux.counts;profiles.sub=aux.sub
            stats=dict(profile_seconds=profiles.seconds,FP_base_ratio_bits=profiles.rel,exact_round_trials=0,positive=False)
            rounds.append(stats);accepted=False
            candidates=proposals(P,profiles,budget,stats)
            for v,M,kind in candidates:
                budget.check();w=M.pack()
                if w in seen:continue
                seen.add(w);stats['exact_round_trials']+=1
                z=P.trial(M,budget)
                if z is not None:
                    z.update(method=kind,FP_proxy=v);hist.append(z);stats['positive']=True;accepted=True;break
            stats['round_seconds']=perf_counter()-t
            if not accepted:
                complete=not stats['incomplete_generation'];status='finite FP-proposed neighborhood exhausted' if complete else status;break
    except TimeoutError:pass
    except ArithmeticError as e:status='FP proposal deferred: '+str(e)
    # Accepted directed all-use gain intervals telescope exactly;
    # no expensive unbudgeted second full report pass is necessary.
    old=P.initial_NLL;d=P.total_gain;fee=8*(len(P.wire)-len(P.initial_wire));new=(old[0]-d[1]-fee,old[1]-d[0]-fee)
    if G.Model.read(P.wire).pack()!=P.wire:raise ArithmeticError('checkpoint roundtrip')
    return P.M,dict(status=status,proposal_neighborhood_complete=complete,base_bytes=len(I.base),initial_bytes=len(P.initial_wire),final_bytes=len(P.wire),K=P.M.K,
        rows=I.n,observed_context_rows=sum(bool(z) for z in P.uses),queries=len(D),query_bytes=sum(f.L for f in D),gate_pool=tuple(sorted(set(P.M.rows))),
        initial_NLL_bits=tuple(map(str,old)),final_NLL_bits=tuple(map(str,new)),paid_gain_bits=tuple(map(str,d)),exact_trials=P.trials,
        changed_frame_replays=P.replayed,changed_positions_accepted=P.changed_positions,ambiguous_trials=P.ambiguous,distinct_proposal_wires=len(seen)-1,
        incumbent_replay_seconds=P.seconds,rounds=rounds,history=hist,total_seconds=budget.secs(),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        elapsed_cap_seconds=budget.end-budget.started,mem_admission_KiB=budget.mem,relaxation_screen_used=False)

def load_fit(path,expected_sha,I,budget):
    t=perf_counter();raw=Path(path).read_bytes()
    if sha256(raw).hexdigest()!=expected_sha:raise ValueError('frozen source-query FIT SHA mismatch')
    D=[];ids=set()
    for l in raw.splitlines():
        budget.check();r=json.loads(l)
        if set(r)!= {'id','source','query'} or r['id'] in ids:raise ValueError('exact unique source-query frame ABI')
        ids.add(r['id']);x=base64.b64decode(r['source'],validate=True);q=base64.b64decode(r['query'],validate=True)
        D.append(G.GateFrame(I,x,q))
    return tuple(D),dict(input_bytes=len(raw),input_SHA=expected_sha,prep_seconds=perf_counter()-t)

def read_bytes(path,expected):
    b=Path(path).read_bytes()
    if sha256(b).hexdigest()!=expected:raise ValueError('frozen checkpoint SHA mismatch')
    return b

def actual(path,expected,basepath,basehash,copy_path,copyhash,seconds,mem):
    t=perf_counter();budget=Budget(seconds,mem,t)
    base=read_bytes(basepath,basehash);w=read_bytes(copy_path,copyhash);I=G.Index(base);M0=G.Model.read(w)
    if I.base!=M0.base or M0.pack()[:4]!=b'QCC1':raise ValueError('frozen positive global incumbent')
    M0=G.Model(I,M0.K,M0.rows)
    D,P=load_fit(path,expected,I,budget)
    M,R=fit(I,D,M0,budget);w0=M.pack();R.update(P);R.update(initial_SHA=copyhash,base_SHA=basehash,checkpoint_SHA=sha256(w0).hexdigest(),checkpoint_base64=base64.b64encode(w0).decode())
    return R

if __name__=='__main__':
    path,dsha,bpath,bsha,cpath,csha,sec,mem=sys.argv[1:]
    print(json.dumps(actual(path,dsha,bpath,bsha,cpath,csha,float(sec),int(mem)),sort_keys=True))

