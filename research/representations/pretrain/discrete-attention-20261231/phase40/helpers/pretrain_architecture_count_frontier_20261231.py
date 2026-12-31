"""Exact all-use endogenous keyed-memory + count-integrated head.
Typed overwrite versus additive count state; count emission factors
telescope, genuine controller count reads still drive counterfactuals."""
from fractions import Fraction as F
from collections import defaultdict,Counter
from dataclasses import dataclass
from bisect import bisect_left
from heapq import heappush,heappop
from time import perf_counter
import pretrain_architecture_address_frontier_20261231 as A
ABSENT=A.ABSENT

def cell(q,y):return ('count-cell',q,y)
def row(q):return ('count-total',q)

class Head:
    """Fixed positive actual Dirichlet vector per bucket and candidate.
    prior(q,params) must be independent of visit/time within same bucket.
    Optional prior_parameters is a proved complete set of parameter cells
    on which any bucket's prior depends; None => compare actual priors."""
    def __init__(self,alphabet,prior,prior_parameters=None):
        assert isinstance(alphabet,int)and alphabet>=2
        self.alphabet=alphabet;self.prior=prior
        self.deps=None if prior_parameters is None else frozenset(prior_parameters)
    def values(self,q,D):
        a=tuple(F(x)for x in self.prior(q,D))
        assert len(a)==self.alphabet and all(x>0 for x in a)
        return a,sum(a,F(0))
    def fixed(self,edit):return self.deps is not None and not set(edit)&self.deps

def init_counts(D):
    C=Counter()
    for (q,y),n in dict(D).items():
        assert isinstance(n,int)and n>=0
        if n:C[cell(q,y)]+=n;C[row(q)]+=n
    return C

class Env(A.Env):
    def __init__(self,params,initial,counts,trace=False):
        super().__init__(params,initial,trace);self.C=Counter(counts);self.count_reads=set();self.ncount=0
    def reset_event(self):
        super().reset_event()
        if self.trace:self.count_reads=set()
    def _count(self,k):
        self.ncount+=1
        if self.trace:self.count_reads.add(k)
        return self.C[k]
    def count(self,q,y):return self._count(cell(q,y))
    def total(self,q):return self._count(row(q))
    def _increment(self,q,y):
        # Framework additive update, NOT a semantic controller read.
        self.C[cell(q,y)]+=1;self.C[row(q)]+=1

def execute(P,E,ctx,x):
    q,aux=P.query(E,ctx) # no target x here
    P.observe(E,ctx,x,q,aux) # actual controller reads PRE-increment counts
    return q

@dataclass
class Event:
    bucket:object
    writes:dict

class Trace:
    def __init__(self,P,tape,params,initial=(),counts=()):
        self.P=P;self.tape=tuple(tape);self.params={k:v for k,v in params.items()if v is not ABSENT}
        self.initial=dict(initial);self.initial_counts=init_counts(counts);self.events=[];self.uses=defaultdict(list)
        self.access=defaultdict(list);self.versions=defaultdict(list);self.count_access=defaultdict(list);self.increments=defaultdict(list)
        E=Env(self.params,self.initial,self.initial_counts,True)
        for t,(ctx,x)in enumerate(self.tape):
            E.reset_event();q=execute(P,E,ctx,x);self.events.append(Event(q,dict(E.writes)))
            for k,v in E.first.items():self.access[k].append((t,v))
            for k,v in E.writes.items():self.versions[k].append((t,v))
            for k in E.uses:self.uses[k].append(t)
            for k in E.count_reads:self.count_access[k].append(t)
            for k in (cell(q,x),row(q)):self.increments[k].append(t)
            E._increment(q,x)
        self.final=dict(E.store);self.final_counts=Counter({k:len(v)for k,v in self.increments.items()})
        self.stats=dict(events=len(self.tape),reads=E.nread,writes=E.nwrite,param_reads=E.nparam,semantic_count_reads=E.ncount,
              overwrite_access_records=sum(map(len,self.access.values())),version_records=sum(map(len,self.versions.values())),
              count_read_records=sum(map(len,self.count_access.values())),count_increment_records=sum(map(len,self.increments.values())),
              positive_count_cells=len(self.final_counts))
    before=A.Trace.before;next_access=A.Trace.next_access;normalized_edit=A.Trace.normalized_edit;candidate_params=A.Trace.candidate_params
    def count_before(self,k,t):return self.initial_counts[k]+bisect_left(self.increments.get(k,()),t)
    def next_count(self,k,t):
        a=self.count_access.get(k,());j=bisect_left(a,t);return a[j]if j<len(a)else None

class Overlay(A.Overlay):
    def __init__(self,B,t,D,DC,edit,stats):
        super().__init__(B,t,D,edit,stats);self.DC=DC
    def _count(self,k):
        self.stats['semantic_count_reads']+=1;self.stats['count_version_queries']+=1
        z=self.B.count_before(k,self.t)+self.DC.get(k,0);assert z>=0;return z
    def count(self,q,y):return self._count(cell(q,y))
    def total(self,q):return self._count(row(q))

def walk(B,edit,final=False,max_work=None,max_events=None):
    """Exact sparse state/query-label deltas. Count increments algebraically
    persist across common events; only semantic count reads may diverge.
    Caps mean unresolved, full replay fallback separate."""
    e=B.normalized_edit(edit);T=len(B.tape);D={};C={};Q=A.Indexed();P=[];serial=0
    stats=dict(recomputed=0,changed_labels=0,expiry_events=0,expired_keys=0,reads=0,writes=0,param_reads=0,
          version_queries=0,count_version_queries=0,semantic_count_reads=0,index_queries=0,heap_push=0,heap_pop=0,
          peak_overwrite_delta=0,peak_count_delta=0,peak_scheduled=0,work=0)
    def work():
        if max_work is not None and stats['work']>=max_work:raise A.Limit()
        stats['work']+=1
    def ppush(t,k,i):
        nonlocal serial
        serial+=1;heappush(P,(t,serial,k,i));stats['heap_push']+=1
    def schedule(kind,k,t):
        work();key=kind,k
        if Q.discard(key):stats['heap_pop']+=1
        if kind=='M':
            if k not in D:return
            z=B.next_access(k,t)
        else:
            if k not in C:return
            v=B.next_count(k,t);z=None if v is None else (v,'R')
        stats['index_queries']+=1
        if z is not None:Q.insert(z[0],key,z[1]);stats['heap_push']+=1
        stats['peak_scheduled']=max(stats['peak_scheduled'],len(Q))
    try:
        for k in e:
            work();a=B.uses.get(k,())
            if a:ppush(a[0],k,0)
        while True:
            work();t=min(P[0][0]if P else T,Q.first()[0]if Q else T)
            if t==T:break
            direct=False;R=False;MK={};CK=set()
            while P and P[0][0]==t:
                _,_,k,i=heappop(P);stats['heap_pop']+=1;work();direct=True;a=B.uses[k];i+=1
                if i<len(a):ppush(a[i],k,i)
            while Q and Q.first()[0]==t:
                _,_,(kind,k),z=Q.pop();stats['heap_pop']+=1;work()
                if kind=='M':assert k in D;MK[k]=z;R|=z=='R'
                else:assert k in C and z=='R';CK.add(k);R=True
            if not direct and not R:
                stats['expiry_events']+=1;assert not CK
                for k,z in MK.items():assert z=='W';D.pop(k);stats['expired_keys']+=1
                # Common label increments do not change additive Delta.
                continue
            if max_events is not None and stats['recomputed']>=max_events:raise A.Limit()
            stats['recomputed']+=1
            ctx,x=B.tape[t];E=Overlay(B,t,D,C,e,stats);q=execute(B.P,E,ctx,x);old=B.events[t]
            W=set(old.writes)|set(E.local)
            for k in W:
                work();v=B.before(k,t);stats['version_queries']+=1
                b=old.writes.get(k,v);a=E.local.get(k,D.get(k,v))
                if a==b:D.pop(k,None)
                else:D[k]=a
            if q!=old.bucket:
                stats['changed_labels']+=1
                for k,v in ((cell(old.bucket,x),-1),(row(old.bucket),-1),(cell(q,x),1),(row(q),1)):
                    work();z=C.get(k,0)+v
                    if z:C[k]=z
                    else:C.pop(k,None)
                    assert B.count_before(k,t+1)+z>=0;CK.add(k)
            for k in W|set(MK):schedule('M',k,t+1)
            for k in CK:schedule('C',k,t+1)
            stats['peak_overwrite_delta']=max(stats['peak_overwrite_delta'],len(D))
            stats['peak_count_delta']=max(stats['peak_count_delta'],len(C))
        stats['heap_swaps']=Q.swaps;stats['final_overwrite_delta']=len(D);stats['final_count_delta']=len(C)
        r=dict(status='exact',mode='frontier',count_delta=C,stats=stats)
        if final:r['final_store']=A.materialize(B,D)
        return r
    except A.Limit:return dict(status='unresolved',mode='frontier',stats=stats)

def full(B,edit,head=None,final=False):
    """Strong chronological full replay; optionally exact raw likelihood
    factor product independent of count-evidence proof."""
    e=B.normalized_edit(edit);D=B.candidate_params(e);E=Env(D,B.initial,B.initial_counts,False);z=F(1);P={}
    for ctx,x in B.tape:
        q,aux=B.P.query(E,ctx)
        if head is not None:
            if q not in P:P[q]=head.values(q,D)
            a,A0=P[q];assert 0<=x<head.alphabet
            z*=(a[x]+E.C[cell(q,x)])/(A0+E.C[row(q)])
        B.P.observe(E,ctx,x,q,aux);E._increment(q,x)
    C={k:E.C[k]-B.initial_counts[k]-B.final_counts[k]for k in set(E.C)|set(B.final_counts)}
    C={k:v for k,v in C.items()if v}
    r=dict(status='exact',mode='direct',count_delta=C,stats=dict(recomputed=len(B.tape),reads=E.nread,writes=E.nwrite,
         param_reads=E.nparam,semantic_count_reads=E.ncount))
    if head is not None:r['likelihood']=z
    if final:r['final_store']=E.store
    return r

class RiseCache:
    """Actual requested exact rising products. Reuse nearest known count
    of the SAME scalar prior, not a floating log-gamma approximation."""
    def __init__(self):self.rows={};self.factors=0;self.hits=0
    def delta(self,a,n,d):
        assert a>0 and n>=0 and n+d>=0
        z=F(1)
        for i in range(min(n,n+d),max(n,n+d)):
            z*=a+i;self.factors+=1
        return z if d>=0 else 1/z
    def rise(self,a,n):
        D=self.rows.setdefault(a,([0],{0:F(1)}));V,H=D
        if n in H:self.hits+=1;return H[n]
        j=bisect_left(V,n);k=min(V[max(0,j-1):min(len(V),j+1)],key=lambda t:abs(t-n))
        z=H[k]*self.delta(a,k,n-k);H[n]=z;V.insert(j,n);return z

def evidence(B,head,params=None,counts=None,cache=None):
    """Absolute exact integrated likelihood of this observed increment table."""
    P=B.params if params is None else params;D=B.final_counts if counts is None else counts;R=cache or RiseCache()
    K={};z=F(1)
    for k,n in D.items():
        if not n:continue
        q=k[1]
        if q not in K:K[q]=head.values(q,P)
        a,b=K[q];v=(a[k[2]]if k[0]=='count-cell'else b)+B.initial_counts[k]
        w=R.rise(v,n);z*=w if k[0]=='count-cell'else 1/w
    return z


def evidence_ratio(B,r,head,edit,cache=None):
    """Final observed bucket/symbol counts imply the exact full integrated
    likelihood ratio. Do not revisit later predictive factors of same row."""
    assert r['status']=='exact';D=r['count_delta'];e=B.normalized_edit(edit);P=B.candidate_params(e);C=cache or RiseCache()
    z=F(1);old={};new={};f0=C.factors
    def prior(q,candidate):
        M=new if candidate else old
        if q not in M:M[q]=head.values(q,P if candidate else B.params)
        return M[q]
    def base(k,candidate=False):
        a,n=prior(k[1],candidate)
        return (a[k[2]]if k[0]=='count-cell'else n)+B.initial_counts[k]
    def delta(k,d):
        v=C.delta(base(k),B.final_counts[k],d)
        return v if k[0]=='count-cell'else 1/v
    if head.fixed(e):
        for k,d in D.items():z*=delta(k,d)
        route='fixed-prior-sparse'
    else:
        # Conservative actual changed prior check, including untouched
        # buckets: prior edits may change their full evidence.
        keys=set(B.final_counts)|set(D);changed={k[1]for k in keys if prior(k[1],False)!=prior(k[1],True)}
        for k,d in D.items():
            if k[1]not in changed:z*=delta(k,d)
        for k in keys:
            if k[1]not in changed:continue
            n=B.final_counts[k];p=n+D.get(k,0);assert p>=0
            v=C.rise(base(k,True),p)/C.rise(base(k,False),n)
            z*=v if k[0]=='count-cell'else 1/v
        route='actual-prior-compare'
    return z,dict(route=route,rising_factors=C.factors-f0,prior_rows=len(old)+len(new),cached_products=sum(len(v[0])for v in C.rows.values()))

def score(B,head,edit,cache=None,max_work=None,max_events=None,fallback=True,final=False):
    r=walk(B,edit,final,max_work,max_events)
    if r['status']!='exact' and fallback:
        z=full(B,edit,final=final);z['mode']='fallback-direct';z['abandoned']=r['stats'];r=z
    if r['status']=='exact':
        q,s=evidence_ratio(B,r,head,edit,cache);r['ratio']=q;r['score_cost']=s
    return r

if __name__=='__main__':
    import random,json,math,hashlib,resource,os
    from pathlib import Path
    # Generic endogenous count feedback using actual learned-address parameters.
    class Native:
        def __init__(self,A0,S,K):self.A=A0;self.S=S;self.K=K
        def init(self,r):
            D={('address',x):r.randrange(self.K)for x in range(self.A+1)}
            for s in range(self.S):
                D['feedback',s]=r.randrange(2);D['write',s]=r.randrange(3);D['e',s]=r.randrange(5)-2
                D['cut',s]=r.randrange(3)
                for i in (0,1):D['state',s,i]=r.randrange(self.S)
            return D
        def query(self,E,ctx):
            prev=E.read(('r',0),self.A);s=E.read(('r',1),0);a=E.parameter(('address',prev))
            v=E.read(('mem',s,a),None);b=E.parameter(('address',v))if v is not None else a
            q=s,b,0
            if E.parameter(('feedback',s)):
                if E.total(q)>F(2)**E.parameter(('e',s)):q=s,a,1
            return q,(s,a,v)
        def observe(self,E,ctx,x,q,aux):
            s,a,v=aux;op=E.parameter(('write',s))
            if op==1:E.write(('mem',s,a),x)
            elif op==2:E.delete(('mem',s,a))
            hit=E.count(q,x)>E.parameter(('cut',s))if E.parameter(('feedback',s))else v==x
            E.write(('r',0),x);E.write(('r',1),E.parameter(('state',s,int(hit))))
        def head(self):
            return Head(self.A,lambda q,D:tuple(F(2)**D['e',q[0]]*F(i+1,self.A*(self.A+1)//2)for i in range(self.A)),
                {('e',s)for s in range(self.S)})
        def alternatives(self,k):
            return range(self.K)if k[0]=='address'else range(self.S)if k[0]=='state'else range(-2,3)if k[0]=='e'else range(2)if k[0]=='feedback'else range(3)
    rng=random.Random(311226);checks=0;changed=0;feedback=0;factors=0;recomputed=0
    for it in range(16):
        P=Native(4+rng.randrange(3),2+rng.randrange(2),3+rng.randrange(3));D=P.init(rng);H=P.head()
        tape=[(None,rng.randrange(P.A))for i in range(40+rng.randrange(21))]
        # Nonzero fixed incoming count pseudo-history, actual initial counts.
        init={((0,0,0),0):2,((0,1,1),1):1}
        B=Trace(P,tape,D,counts=init);z=full(B,{},H)['likelihood'];assert evidence(B,H)==z;checks+=1
        C=RiseCache()
        for i in range(8):
            e={k:rng.choice(list(P.alternatives(k)))for k in rng.sample(list(D),1+rng.randrange(3))}
            u=score(B,H,e,C,final=True);v=full(B,e,H,True)
            assert u['count_delta']==v['count_delta']and u['final_store']==v['final_store']and u['ratio']==v['likelihood']/z
            changed+=u['stats']['changed_labels'];feedback+=u['stats']['semantic_count_reads'];factors+=u['score_cost']['rising_factors']
            recomputed+=u['stats']['recomputed'];checks+=1
    # Count-only additive feedback, no overwrite difference: a changed first
    # bucket assignment must trigger future semantic count reads, but common
    # internal increments alone never do.
    class CountOnly:
        def query(self,E,ctx):
            if ctx==0:q=E.parameter('first')
            else:q=0 if E.total(0)>E.total(1)else 1
            return q,None
        def observe(self,E,ctx,x,q,a):pass
    P=CountOnly();D={'first':0};B=Trace(P,[(0,0)]+[(i,i%2)for i in range(1,12)],D)
    H=Head(2,lambda q,D:(F(1,3),F(2,3)),prior_parameters=())
    u=score(B,H,{'first':1},final=True);v=full(B,{'first':1},H,True)
    assert u['ratio']==v['likelihood']/evidence(B,H) and u['stats']['semantic_count_reads']>0
    assert u['stats']['peak_overwrite_delta']==0
    checks+=1
    class Isolated:
        def query(self,E,ctx):return E.parameter('first')if ctx==0 else 0,None
        def observe(self,E,ctx,x,q,a):pass
    B=Trace(Isolated(),[(0,0)]+[(i,i%2)for i in range(1,100)],D)
    u=score(B,H,{'first':1});v=full(B,{'first':1},H)
    assert u['stats']['recomputed']==1 and u['ratio']==v['likelihood']/evidence(B,H)
    assert u['score_cost']['rising_factors']==4;checks+=1
    # Prior-only edit, no controller use, no causal replay; whole evidence.
    H2=Head(2,lambda q,D:(F(D.get('e',1)),F(2)),prior_parameters={'e'})
    u=score(B,H2,{'e':3});v=full(B,{'e':3},H2)
    assert u['stats']['recomputed']==0 and u['count_delta']=={} and u['ratio']==v['likelihood']/evidence(B,H2);checks+=1
    # Actual ordered prior counterexample: same final counts, changing base.
    assert F(2,3)*F(2,4)==F(1,3) and F(1,3)*F(1,4)==F(1,12);checks+=1
    # Actual weights-only integration: root frozen PDA1 full CP, constructed
    # raw bytes ONLY, no source corpus access. Optional actual path.
    actual=None
    if os.environ.get('PDA_CHECKPOINT'):
        from predictive_dfa_deploy import Decoder
        cp=Path(os.environ['PDA_CHECKPOINT']).read_bytes();assert len(cp)==7608
        rng=random.Random(321226);raw=bytes(rng.randrange(256)for i in range(128))
        d=Decoder(cp);origf=[list(a)for a in d.f];orige=list(d.e);p0=F(1);contexts=[];base={}
        for y in raw:
            q=d.key();b=tuple(F(v,1<<64)for v in d.base())
            if q in base:assert base[q]==b
            else:base[q]=b
            contexts.append(q);m,n=d.exact();p0*=F(m[y],n);d.observe(y)
        class PDA:
            def query(self,E,ctx):s=E.read('s',0);return (ctx,s),s
            def observe(self,E,ctx,x,q,s):E.write('s',E.parameter(('f',s,x)))
        D={('f',s,y):v for s,a in enumerate(origf)for y,v in enumerate(a)}
        D.update({('e',q):e for q,e in enumerate(orige)})
        head=Head(256,lambda b,D:tuple(F(2)**D['e',b[0]]*p for p in base[b[0]]),{('e',q)for q in range(len(orige))})
        B=Trace(PDA(),list(zip(contexts,raw)),D);assert evidence(B,head)==p0 and full(B,{},head)['likelihood']==p0;checks+=1
        first=next(k for k in sorted(B.uses)if k[0]=='f');e={first:(D[first]+1)%len(origf)}
        u=score(B,head,e,final=True);v=full(B,e,head,True)
        assert u['count_delta']==v['count_delta']and u['final_store']==v['final_store']and u['ratio']==v['likelihood']/p0
        dd=Decoder(cp);dd.f[first[1]][first[2]]=e[first];p1=F(1)
        for q,y in zip(contexts,raw):
            assert dd.key()==q
            m,n=dd.exact();p1*=F(m[y],n);dd.observe(y)
        assert p1/p0==u['ratio'];checks+=1
        # Actual concentration-only edit, no state replay; separate full root law.
        q=contexts[0];a=orige[q];e0={('e',q):a+1 if a<62 else a-1}
        u0=score(B,head,e0);assert u0['stats']['recomputed']==0 and not u0['count_delta']
        dd=Decoder(cp);dd.e[q]=e0['e',q];p2=F(1)
        for y in raw:
            m,n=dd.exact();p2*=F(m[y],n);dd.observe(y)
        assert p2/p0==u0['ratio'];checks+=1
        actual=dict(checkpoint_bytes=len(cp),checkpoint_sha=hashlib.sha256(cp).hexdigest(),events=len(raw),states=len(origf),
           actual_context_keys=len(base),actual_count_records=len(B.final_counts),graph_recomputed=u['stats']['recomputed'],
           graph_changed_labels=u['stats']['changed_labels'],graph_count_delta_cells=len(u['count_delta']),
           graph_rising_factors=u['score_cost']['rising_factors'],concentration_recomputed=u0['stats']['recomputed'],
           concentration_rising_factors=u0['score_cost']['rising_factors'],no_corpus=True)
    print(json.dumps(dict(checks=checks,random_cases=128,synthetic_changed_labels=changed,semantic_count_reads=feedback,
     rising_factors=factors,recomputed=recomputed,actual_PDA1=actual,maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
