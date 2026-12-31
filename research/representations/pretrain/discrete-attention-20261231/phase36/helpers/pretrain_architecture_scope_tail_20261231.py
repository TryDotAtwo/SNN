"""Certified dynamic-scope compilation for possibly infinite lexical name laws.
Finite exact head identities, anonymous tail colored by declared observations
and birth source. Exact mixed lexical moments give a collision error bound.
"""
from fractions import Fraction as F
from collections import defaultdict
from heapq import heappush,heappop
import pretrain_native_fresh_lexical_20261231 as L
from pretrain_architecture_scope_orbit_20261231 import Program

def degree(n,*v):
    a=[0]*n
    for i in v:a[i]+=1
    return tuple(a)

class MomentBank:
    """Source-only exact color moments of orders 1 and 2; reusable across
    any head set, controller, and active-scope state."""
    def __init__(self,sources,signature,limits=None):
        self.sources=tuple(sources);self.sig=signature;self.first={};self.second={};self.stats={};self.limits=limits or {}
        sources=self.sources;n=len(sources);assert n>0
        for i in range(n):
            a=degree(n,i);self.first[i],self.stats[a]=L.moment(sources,a,signature,**self.limits)
            assert sum(self.first[i].values(),F(0))==1
    def pair(self,i,j):
        """Acquire second moments only for actually requested co-live type
        pairs; an unresolved pair does not invalidate first moments."""
        k=(min(i,j),max(i,j))
        if k not in self.second:
            a=degree(len(self.sources),*k)
            try:self.second[k],self.stats[a]=L.moment(self.sources,a,self.sig,**self.limits)
            except L.Limit as e:self.second[k]=None;self.stats[a]={'unresolved':str(e)}
        return self.second[k]
    def exclude(self,head):
        a={i:dict(M)for i,M in self.first.items()}
        for w,(z,c) in head.items():
            for i,p in enumerate(z):
                if p:a[i][c]-=p
        assert all(v>=0 for D in a.values()for v in D.values())
        return a
    def pair_exclude(self,i,j,head):
        M=self.pair(i,j)
        if M is None:return None
        b=dict(M)
        for w,(z,c) in head.items():
            p=z[i]*z[j]
            if p:b[c]-=p
        assert all(v>=0 for v in b.values())
        return b

class HeadEnumerator:
    """Exact best-first name priority max_i q_i(w); prefix mass bounds
    every contained complete word. No length cutoff or raw answer input."""
    def __init__(self,sources):
        self.src=tuple(sources);assert self.src;self.heap=[];self.expanded=0;self.returned=0
        self._push(b'',tuple(S.initial()for S in self.src))
    def _push(self,w,v):
        p=max((sum(u.values(),F(0))for u in v),default=F(0))
        if p:heappush(self.heap,(-p,0,w,v))
    def upper(self):
        return -self.heap[0][0]if self.heap else F(0)
    def take(self,max_expanded=None):
        while self.heap:
            s,k,w,v=self.heap[0]
            if not k and max_expanded is not None and self.expanded>=max_expanded:return None
            heappop(self.heap)
            if k:
                self.returned+=1;return w,v
            self.expanded+=1
            z=tuple(sum((p*S.stop[j]for j,p in a.items()),F(0))for S,a in zip(self.src,v))
            if max(z):heappush(self.heap,(-max(z),1,w,z))
            B=set(x for S,a in zip(self.src,v)for j in a for x in S.table[j])
            for x in sorted(B):
                self._push(w+bytes([x]),tuple(S.step(a,x)for S,a in zip(self.src,v)))
        return None

def canonical(S):
    R=[];d={}
    for j,g,a in sorted(S,key=lambda u:u[0]):
        if a[0]:
            if a not in d:d[a]=len(d)
            a=(*a[:-1],d[a])
        R.append((j,g,a))
    return tuple(R)

class Scope:
    def __init__(self,sources,signature,head,bank=None,anonymous=False):
        self.src=tuple(sources);self.sig=signature;self.A=signature.A;self.head=tuple(sorted(set(map(bytes,head))))
        self.H={w:(tuple(S.word(w)for S in self.src),self.sig.effect(w))for w in self.head}
        self.W=tuple(self.H[w][0]for w in self.head);self.C=tuple(self.H[w][1]for w in self.head)
        self.anonymous=anonymous
        if anonymous:
            assert bank is not None and bank.sources==self.src and bank.sig.same(signature)
            self.bank=bank;self.first=bank.exclude(self.H)
            self.colors=tuple(sorted({c for M in self.first.values()for c,p in M.items()if p}))
            self.F=tuple(tuple(self.first[i].get(c,F(0))for c in self.colors)for i in range(len(self.src)))
            self.G={}
            assert all(sum(z,F(0))+sum(self.W[h][i]for h in range(len(self.head)))==1 for i,z in enumerate(self.F))
    def initial(self,S):
        assert len({j for j,g,w in S})==len(S)
        return tuple(sorted((j,g,(0,self.head.index(bytes(w))))for j,g,w in S))
    def masks(self,S,group,i):
        T={a[1]for j,g,a in S if g==group and not a[0]}
        d=1-sum((self.W[h][i]for h in T),F(0));assert d>=0
        return T,d
    def concrete_alloc(self,S,label,group,i):
        assert 0<=i<len(self.src) and label not in {j for j,g,a in S}
        T,d=self.masks(S,group,i)
        if not d:return None
        Z={}
        for h,z in enumerate(self.W):
            p=z[i]
            if p and h not in T:Z[canonical(S+((label,group,(0,h)),))]=p/d
        if self.anonymous:
            fresh=max((a[-1]for j,g,a in S if a[0]),default=-1)+1
            for c,p in enumerate(self.F[i]):
                if p:Z[canonical(S+((label,group,(1,c,i,fresh)),))]=p/d
            assert sum(Z.values(),F(0))==1
        return Z
    def collision(self,S,group,i):
        """Conditional on the approximate abstract history: latent spelling
        of each distinct tail birth is a separate source/color sample, even
        across releases and control loops. Bound probability of ANY live
        tail collision for this fresh sample, before testing good history."""
        T,d=self.masks(S,group,i)
        if not d:return F(0)
        u=defaultdict(F)
        for a in {v[2] for v in S if v[2][0]}:
            _,c,j,h=a;p=self.F[j][c];assert p
            if not self.F[i][c]:continue
            k=(min(i,j),max(i,j))
            if k not in self.G:self.G[k]=self.bank.pair_exclude(i,j,self.H)
            D=self.G[k]
            # Unknown pair moment: conditional collision against one live
            # lexical word is at most the entire new color probability.
            u[c]+=self.F[i][c]if D is None else D.get(self.colors[c],F(0))/p
        return sum((min(self.F[i][c],v)for c,v in u.items()),F(0))/d
    def atom(self,S,label):
        v=[a for j,g,a in S if j==label];assert len(v)==1;return v[0]
    def color(self,a):
        return self.colors[a[1]] if a[0] else self.C[a[1]]
    def alias(self,S,label,group,old,orbit):
        assert label not in {j for j,g,a in S};return canonical(S+((label,group,self.atom(S,old)),))
    def release(self,S,label,orbit):
        self.atom(S,label);return canonical(tuple(v for v in S if v[0]!=label))
    def equal(self,S,a,b,orbit):
        return self.atom(S,a)==self.atom(S,b)
    def emit(self,S,label,op,q,orbit):
        return self.sig.transformed(self.color(self.atom(S,label)),op,q)
    def predicate(self,S,label,p,orbit):
        return self.sig.test(self.color(self.atom(S,label)),p)

def _graph(M,P,initial,max_states=None,max_scc=None):
    assert max_states is None or max_states>=1
    Q=[(P.start,M.initial(initial),M.A.start)];ix={Q[0]:0};R=[];stop=[];risk=[];arcs=0
    try:
        for U in Q:
            pc,S,q=U;D=P.step(M,U,False)
            if D is None:return dict(status='unavailable',states=len(Q))
            u=P.code[pc];f=F(u[0]=='stop');r=M.collision(S,u[2],u[3])if M.anonymous and u[0]=='alloc' else F(0)
            Z=defaultdict(F)
            for v,w in D.items():
                if not w:continue
                if v not in ix:
                    if max_states is not None and len(Q)>=max_states:raise L.Limit('program state cap')
                    ix[v]=len(Q);Q.append(v)
                Z[ix[v]]+=w
            R.append(dict(Z));arcs+=len(Z);s=sum(Z.values(),F(0))+f
            assert s<=1
            if M.anonymous:assert s==1
            stop.append(f);risk.append(r)
        # Find states that can reach STOP or leak. Other states have zero
        # terminal mass, become explicit nontermination residual.
        rev=[[]for _ in Q]
        for i,D in enumerate(R):
            for j,w in D.items():rev[j].append(i)
        good={i for i,s in enumerate(stop)if s or sum(R[i].values(),F(0))<1};todo=list(good)
        while todo:
            for j in rev[todo.pop()]:
                if j not in good:good.add(j);todo.append(j)
        if M.anonymous and len(good)!=len(Q):
            return dict(status='nonproper',states=len(Q),arcs=arcs,nonproductive=len(Q)-len(good))
        if 0 not in good:return dict(status='exact-submeasure',O={},mass=F(0),risk=F(0),states=len(Q),arcs=arcs,max_scc=0)
        V=sorted(good);j={v:h for h,v in enumerate(V)}
        Z=[{j[u]:w for u,w in R[v].items()if u in j}for v in V];S=[stop[v]for v in V]
        occ,k=L.visits([F(v==0)for v in V],Z,S,max_scc);O=defaultdict(F)
        for v,p in zip(V,occ):
            if stop[v]:O[Q[v][2]]+=p*stop[v]
        z=sum(O.values(),F(0));r=sum((p*risk[v]for v,p in zip(V,occ)),F(0))
        assert 0<=z<=1 and r>=0
        if M.anonymous:assert z==1
        return dict(status='exact'if z==1 else 'exact-submeasure',O=dict(O),mass=z,risk=min(F(1),r),uncapped_risk=r,states=len(Q),arcs=arcs,max_scc=k,
                    max_visit_bits=max((max(p.denominator.bit_length(),p.numerator.bit_length())for p in occ),default=0))
    except L.Limit as e:return dict(status='unresolved',reason=str(e),states=len(Q),arcs=arcs)

def evaluate(sources,P,signature,head=(),bank=None,initial=(),max_states=None,max_scc=None):
    """True model must explicitly specify unavailable route on every
    reachable zero-normalizer allocation; arbitrary residual mass includes
    possible nontermination unless properness independently established."""
    sources=tuple(sources);initial=tuple(initial)
    H=set(map(bytes,head))|{bytes(w)for j,g,w in initial}
    head_result=_graph(Scope(sources,signature,H),P,initial,max_states,max_scc)
    if head_result['status']=='unavailable':return dict(status='unavailable',head_result=head_result)
    A=signature.A;l,h=A.range();l,h=min(l,F(0)),max(h,F(0));low,high=l,h;bounds={};one=F(1)
    # Augment stopped observer with nontermination residual of reward zero.
    # Proper raw completion law additionally needs a.s. STOP.
    for q in range(A.n):bounds[q]=(F(0),one)
    if 'O'in head_result:
        r=one-head_result['mass'];v=A.score(head_result['O'])
        low,high=v+r*l,v+r*h
        for q in bounds:
            z=head_result['O'].get(q,F(0));bounds[q]=(z,z+r)
    else:r=one
    stop_lower=head_result.get('mass',F(0));anon=None
    if bank is not None:
        anon=_graph(Scope(sources,signature,H,bank,True),P,initial,max_states,max_scc)
        if anon['status']=='exact':
            e=anon['risk'];v=A.score(anon['O']);stop_lower=max(stop_lower,1-e)
            low=max(low,v-e*(h-l));high=min(high,v+e*(h-l))
            for q,(a,b) in tuple(bounds.items()):
                z=anon['O'].get(q,F(0));bounds[q]=(max(a,z-e),min(b,z+e))
            assert low<=high and all(a<=b for a,b in bounds.values())
            r=min(r,e)
    return dict(status='exact'if r==0 else 'bounded',head_result=head_result,anonymous=anon,
                reward=(low,high),observer_intervals=bounds,error_bound=r,stop_mass_lower=stop_lower,head_words=len(H),head_bytes=sum(map(len,H)))

def adaptive(sources,P,signature,head=(),initial=(),max_head=0,target_width=F(0),max_expanded=None,
             moment_limits=None,max_states=None,max_scc=None):
    """Anytime exact interval. Caller declares resource caps and requested
    signed-reward width. Prefix best-first is a proved heavy-name order,
    not a claimed globally optimal head for this controller."""
    sources=tuple(sources);initial=tuple(initial)
    assert isinstance(max_head,int)and max_head>=0 and target_width>=0
    H=set(map(bytes,head))|{bytes(w)for j,g,w in initial}
    try:B=MomentBank(sources,signature,moment_limits);ms=B.stats
    except L.Limit as e:B=None;ms={'unresolved':str(e)}
    E=HeadEnumerator(sources);hist=[];I=None;J=None;best=None
    for i in range(max_head+1):
        U=evaluate(sources,P,signature,H,B,initial,max_states,max_scc)
        if U['status']=='unavailable':return U
        a,b=U['reward']
        I=(a,b)if I is None else (max(a,I[0]),min(b,I[1]));assert I[0]<=I[1]
        J=U['observer_intervals']if J is None else {q:(max(v[0],J[q][0]),min(v[1],J[q][1]))for q,v in U['observer_intervals'].items()}
        if best is None or U['error_bound']<best['error_bound']:best=U
        hist.append(dict(head_words=U['head_words'],head_bytes=U['head_bytes'],error=U['error_bound'],reward=I,
                         head_states=U['head_result'].get('states'),anonymous_states=(U['anonymous']or {}).get('states')))
        if I[1]-I[0]<=target_width or i==max_head:break
        while True:
            x=E.take(max_expanded)
            if x is None:break
            if x[0]not in H:H.add(x[0]);break
        if x is None:break
    return dict(status='target'if I[1]-I[0]<=target_width else 'bounded',reward=I,observer_intervals=J,
                route=best,history=hist,moment_stats=ms,prefix_expansions=E.expanded,unseen_upper=E.upper(),
                last_head=tuple(sorted(H)))

if __name__=='__main__':
    from pretrain_architecture_common_column_20261231 import RewardObserver,Signature,identity,finite_source
    from pretrain_architecture_scope_orbit_20261231 import Names,compile_program
    from time import perf_counter
    import random,json
    A=RewardObserver({('stop',b'1'):F(1)})
    S=Signature(A,(identity(),))
    def geom(a,r,nonempty=False):
        if nonempty:return L.Source((F(1),F(0)),(F(0),1-r),(((a,1,F(1)),),((a,1,r),)))
        return L.Source((F(1),),(1-r,),(((a,0,r),),))
    g0=geom(97,F(1,2));g1=geom(97,F(1,4));src=(g0,g1)
    P=Program((('alloc',0,0,0,1,None),('alloc',1,1,1,2,None),('eq',0,1,3,4),('literal',b'1',5),('literal',b'0',5),('stop',)))
    t=perf_counter();B=MomentBank(src,S);moment_time=perf_counter()-t
    assert sum(B.pair(0,1).values())==F(3,7)
    E=HeadEnumerator(src);H=[];J=[];checks=1
    for k in range(7):
        t=perf_counter();z=evaluate(src,P,S,H,B);dt=perf_counter()-t
        a,b=z['reward'];assert a<=F(3,7)<=b
        hit=sum((g0.word(w)*g1.word(w)for w in H),F(0))
        v=A.score(z['anonymous']['O']);assert v==hit and z['anonymous']['risk']==F(3,7)-hit
        J.append(dict(head=k,head_bytes=z['head_bytes'],approx=str(v),error=str(z['error_bound']),interval=[str(a),str(b)],
                      states=z['anonymous']['states'],seconds=dt))
        w,p=E.take();assert w==b'a'*k and p==(g0.word(w),g1.word(w))
        H.append(w);checks+=4
    # Adaptive search goal exact signed-reward width fixed externally.
    t=perf_counter();ad=adaptive(src,P,S,max_head=8,target_width=F(1,4096));adaptive_time=perf_counter()-t
    assert ad['status']=='target' and ad['reward'][0]<=F(3,7)<=ad['reward'][1]
    checks+=1
    # Repeating until equality: true is a.s. stopping, anonymous can be
    # nonproper with infinite residual tail. Head-only submeasure exact.
    Q=Program((('alloc',0,0,0,1,None),('alloc',1,1,1,2,None),('eq',0,1,3,4),('literal',b'1',6),
               ('release',1,5),('choice',((F(1),1),)),('stop',)))
    R=[]
    for k in range(6):
        h=H[:k];z=evaluate(src,Q,S,h,B);tail=1-sum(g1.word(w)for w in h)
        p=sum((g0.word(w)*g1.word(w)/(g1.word(w)+tail)for w in h),F(0))
        assert z['anonymous']['status']=='nonproper' and z['head_result']['mass']==p
        assert z['reward']==(p,F(1));checks+=3
        R.append(dict(head=k,stopped_lower=str(p),states=z['head_result']['states'],error=str(z['error_bound'])))
    # Infinite but disjoint type supports; arbitrary scopes and loops,
    # exact observer law even with empty head and no finite profile count.
    ss=(geom(97,F(1,2),True),geom(98,F(1,2),True));b=MomentBank(ss,S)
    Q=Program((('alloc',0,0,0,1,None),('alloc',1,0,1,2,None),('eq',0,1,3,4),
               ('literal',b'1',5),('literal',b'0',5),('release',0,6),('release',1,7),
               ('choice',((F(1,3),0),(F(2,3),8))),('stop',)))
    z=evaluate(ss,Q,S,(),b)
    assert z['status']=='exact' and z['error_bound']==0 and z['reward']==(F(0),F(0))and z['stop_mass_lower']==1
    checks+=1
    # Explicit unavailable branch in finite exact model.
    m,_=finite_source({b'a':F(1)})
    Q=Program((('alloc',0,0,0,1,None),('alloc',1,0,0,2,3),('literal',b'1',4),('literal',b'0',4),('stop',)))
    z=evaluate((m,),Q,S,(b'a',),MomentBank((m,),S));assert z['status']=='exact' and z['reward']==(F(0),F(0));checks+=1
    # Finite heterogeneous exact concrete controls including cross-scope
    # references, release, exclusion, and effect-dependent output.
    A1=RewardObserver({('prefix',b'1'):F(1),('stop',b'10'):F(2),('prefix',b'0'):F(-1)})
    S1=Signature(A1,(identity(),))
    Q=Program((('alloc',0,0,0,1,None),('alloc',1,1,1,2,None),('eq',0,1,3,4),('literal',b'1',5),('literal',b'0',5),
     ('alias',2,0,1,6),('alloc',3,0,0,7,None),('emit',3,0,8),('release',0,9),('release',1,10),('release',2,11),
     ('release',3,12),('stop',)))
    rnd=random.Random(3112)
    for it in range(12):
        n=3+rnd.randrange(4);W=[bytes([48+i])for i in range(n)]
        d=[]
        for i in range(2):
            p=[1+rnd.randrange(7)for w in W];d.append(dict(zip(W,[F(x,sum(p))for x in p])))
        G=tuple(finite_source(w)[0]for w in d);b=MomentBank(G,S1)
        ex=compile_program(Names.partition(d,S1),Q,'concrete');assert ex['status']=='exact'
        p=ex['output'];v=ex['reward'];order=list(W);rnd.shuffle(order)
        for k in range(n+1):
            u=evaluate(G,Q,S1,order[:k],b)
            assert u['reward'][0]<=v<=u['reward'][1]
            assert all(a<=p.get(q,F(0))<=z for q,(a,z)in u['observer_intervals'].items())
            Z=u['anonymous'];assert Z['status']=='exact'
            tv=sum((abs(Z['O'].get(q,F(0))-p.get(q,F(0)))for q in range(A1.n)),F(0))/2
            assert tv<=Z['risk']
            assert all(w<=p.get(q,F(0))for q,w in u['head_result']['O'].items());checks+=4
        assert u['error_bound']==0 and u['anonymous']['O']==p;checks+=1
    # Exact priority and upper for arbitrary two finite dictionary sources.
    E=HeadEnumerator(G);prev=F(1);got=set()
    while True:
        x=E.take()
        if x is None:break
        w,z=x;assert w not in got and max(z)<=prev and z==tuple(g.word(w)for g in G)
        got.add(w);prev=max(z)
        assert E.upper()>=max((max(d0.get(v,F(0))for d0 in d)for v in W if v not in got),default=F(0))
        checks+=1
    assert set(W)==got
    # Explicit cap fallback (both moment and program caps fail).
    z=adaptive(src,P,S,max_head=3,target_width=0,max_expanded=0,moment_limits={'max_states':1},max_states=1)
    assert z['status']=='bounded' and z['reward'][0]<=F(3,7)<=z['reward'][1];checks+=1
    # Source-only pair moment cap fallback retains correct color law.
    actual_stats=dict(B.stats);B=MomentBank(src,S);B.limits={'max_states':1}
    z=evaluate(src,P,S,(),B)
    assert z['anonymous']['status']=='exact' and z['error_bound']>=F(3,7);checks+=1
    print(json.dumps(dict(checks=checks,exact_match_probability='3/7',infinite_moment_time=moment_time,
     moment_stats={str(k):v for k,v in actual_stats.items()},adaptive_seconds=adaptive_time,history=J,loop=R,adaptive_head=len(ad['last_head']),adaptive_interval=list(map(str,ad['reward'])),adaptive_prefix_expansions=ad['prefix_expansions'])))
