"""Proper dynamic scope fresh-name allocation and exact lifetime range edits.
No predetermined future binder count; sequential causal law intentionally
distinct from fixed-total exchangeable all-different prior.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter
from bisect import bisect_left
from math import prod,lcm
from dataclasses import dataclass

class Unavailable(ValueError):pass

class Node:
    __slots__=('child','count','mass','terminal')
    def __init__(self):
        self.child={};self.count=0;self.mass={};self.terminal={}

class ExclusionTrie:
    """Refcounted active finite set, source types materialized only if used."""
    def __init__(self,sources):
        self.sources=tuple(sources);self.root=Node();self.active={};self.materialized=set();self.version=0
        self.stats={'distinct_insert':0,'distinct_release':0,'word_probs':0,'prefix_updates':0,'type_builds':0}
    def path(self,w,create=False):
        q=self.root;P=[q]
        for x in w:
            if x not in q.child:
                if not create:return None
                q.child[x]=Node()
            q=q.child[x];P.append(q)
        return P
    def ensure(self,i):
        assert 0<=i<len(self.sources)
        if i in self.materialized:return
        self.stats['type_builds']+=1
        for w in self.active:
            p=self.sources[i].word(w);self.stats['word_probs']+=1
            P=self.path(w);P[-1].terminal[i]=p
            for q in P:q.mass[i]=q.mass.get(i,F(0))+p;self.stats['prefix_updates']+=1
        self.materialized.add(i)
    def bind(self,w):
        w=bytes(w);P=self.path(w,True);q=P[-1];q.count+=1
        self.active[w]=q.count
        if q.count>1:return
        self.version+=1;self.stats['distinct_insert']+=1
        for i in self.materialized:
            p=self.sources[i].word(w);self.stats['word_probs']+=1;q.terminal[i]=p
            for u in P:u.mass[i]=u.mass.get(i,F(0))+p;self.stats['prefix_updates']+=1
    def release(self,w):
        w=bytes(w);P=self.path(w);assert P and P[-1].count>0;q=P[-1];q.count-=1
        if q.count:self.active[w]=q.count;return
        self.version+=1;self.stats['distinct_release']+=1;del self.active[w]
        for i in self.materialized:
            p=q.terminal.pop(i,F(0))
            for u in P:
                z=u.mass.get(i,F(0))-p;assert z>=0
                if z:u.mass[i]=z
                else:u.mass.pop(i,None)
                self.stats['prefix_updates']+=1
        for k in range(len(w)-1,-1,-1):
            u=P[k+1]
            if u.count or u.child:break
            del P[k].child[w[k]]
    def replace_sources(self,sources):
        S=tuple(sources);assert len(S)==len(self.sources)
        changed={i for i,(a,b)in enumerate(zip(self.sources,S))if a is not b and a!=b}
        if not changed:return ()
        self.version+=1
        for i in changed&self.materialized:
            for w in self.active:
                P=self.path(w);q=P[-1];old=q.terminal.get(i,F(0));new=S[i].word(w);self.stats['word_probs']+=1;q.terminal[i]=new
                d=new-old
                if d:
                    for u in P:
                        z=u.mass.get(i,F(0))+d;assert z>=0
                        if z:u.mass[i]=z
                        else:u.mass.pop(i,None)
                        self.stats['prefix_updates']+=1
        self.sources=S
        return tuple(sorted(changed))
    def begin(self,i):
        self.ensure(i);D=1-self.root.mass.get(i,F(0))
        if D<=0:raise Unavailable('zero available fresh-name source')
        return Cursor(self,i,D)
    def law(self,i,prefix=b''):
        C=self.begin(i)
        for x in prefix:
            if not C.feed(x):return {'prefix_probability':F(0),'conditional':None}
        return C.law()

class Cursor:
    """Allocate under exclusion snapshot at onset; active-set changes
    mid-name require persistent snapshot/restart, never silently renorm."""
    def __init__(self,B,i,D):
        self.B=B;self.i=i;self.S=B.sources[i];self.D=D;self.epoch=B.version
        self.row=self.S.initial();self.node=B.root;self.word=bytearray()
    def check(self):
        if self.B.version!=self.epoch:raise ValueError('fresh allocation snapshot changed')
    def prefix_mass(self):
        return sum(self.row.values(),F(0))-(self.node.mass.get(self.i,F(0))if self.node else 0)
    def law(self):
        self.check();z=self.prefix_mass();assert z>=0
        if not z:return dict(prefix_probability=F(0),conditional=None)
        s=sum((p*self.S.stop[q]for q,p in self.row.items()),F(0))-(self.node.terminal.get(self.i,F(0))if self.node else 0)
        H=[F(0)]*256
        for q,p in self.row.items():
            for x,R in self.S.table[q].items():H[x]+=p*sum(R.values(),F(0))
        if self.node:
            for x,v in self.node.child.items():H[x]-=v.mass.get(self.i,F(0))
        assert s>=0 and min(H)>=0 and s+sum(H,F(0))==z
        return dict(prefix_probability=z/self.D,conditional=(s/z,tuple(v/z for v in H)))
    def feed(self,x):
        self.check();assert isinstance(x,int)and 0<=x<256
        old=self.prefix_mass();self.row=self.S.step(self.row,x)
        self.node=self.node.child.get(x)if self.node else None;self.word.append(x)
        z=self.prefix_mass();assert z>=0
        return z/old if old else F(0)
    def finish(self,bind=True):
        self.check();s=sum((p*self.S.stop[q]for q,p in self.row.items()),F(0))-(self.node.terminal.get(self.i,F(0))if self.node else 0)
        if s<=0:raise Unavailable('zero complete fresh name')
        w=bytes(self.word);p=s/self.D
        if bind:
            assert w not in self.B.active;self.B.bind(w)
        return w,p
    def draw(self,randbelow,steps=None):
        n=0
        while steps is None or n<steps:
            r=self.law()
            if r['conditional'] is None:raise Unavailable('zero prefix')
            s,v=r['conditional'];P=(s,)+v;d=lcm(*(x.denominator for x in P));k=randbelow(d)
            assert isinstance(k,int)and 0<=k<d
            z=0;choice=None
            for j,x in enumerate(P):
                z+=x.numerator*(d//x.denominator)
                if k<z:choice=j;break
            assert choice is not None;n+=1
            if choice==0:
                w,p=self.finish();return dict(complete=True,word=w,probability=p,steps=n)
            assert self.feed(choice-1)>0
        return dict(complete=False,prefix=bytes(self.word),steps=n)

class ScopeBank:
    def __init__(self,sources):self.sources=tuple(sources);self.scopes={}
    def group(self,g):
        if g not in self.scopes:self.scopes[g]=ExclusionTrie(self.sources)
        return self.scopes[g]
    def bind(self,g,w):self.group(g).bind(w)
    def release(self,g,w):self.group(g).release(w)
    def begin(self,g,i):return self.group(g).begin(i)
    def replace_sources(self,sources):
        S=tuple(sources);assert len(S)==len(self.sources)
        for B in self.scopes.values():B.replace_sources(S)
        self.sources=S

def retention(source,A,B):
    A=set(A);B=set(B);assert B<=A
    a=sum((source.word(w)for w in A),F(0));b=sum((source.word(w)for w in B),F(0))
    if a==1:raise Unavailable('zero available source')
    d=1-a;e=1-b
    return dict(tv=(a-b)/e,accept=d/e,expected_attempts=e/d)

class WordPlan:
    # Share actual raw prefix paths of needed complete word probabilities.
    def __init__(self,words):
        self.T=[{}];self.end={}
        for w in sorted(set(words)):
            q=0
            for x in w:
                if x not in self.T[q]:self.T[q][x]=len(self.T);self.T.append({})
                q=self.T[q][x]
            self.end[q]=w
    def evaluate(self,S):
        R={0:S.initial()};P={}
        for q,d in enumerate(self.T):
            v=R.pop(q)
            if q in self.end:P[self.end[q]]=sum((x*S.stop[i]for i,x in v.items()),F(0))
            for x,j in d.items():R[j]=S.step(v,x)
        return P

@dataclass
class Score:
    probabilities:dict
    denominators:dict
    likelihood:object
    status:str
    sources:tuple

class LifetimePlan:
    """Observed proper dynamic scope path. Actual membership lifetimes
    compiled once, candidate discrete source edits update all denominators
    by typed event ranges, not every active word at every allocation.
    Events ('bind', group,word), ('release',group,word), ('fresh',group,type,word).
    """
    def __init__(self,events):
        self.events=[];A=defaultdict(Counter);start={};interval=[];counts=Counter()
        def bind(g,w,t):
            A[g][w]+=1
            if A[g][w]==1:start[g,w]=t
        def release(g,w,t):
            assert A[g][w]>0;A[g][w]-=1
            if not A[g][w]:
                l=start.pop((g,w));del A[g][w]
                if l<t:interval.append((g,w,l,t))
        for e in events:
            tag,g=e[:2];t=len(self.events)
            if tag=='bind':bind(g,bytes(e[2]),t)
            elif tag=='release':release(g,bytes(e[2]),t)
            else:
                assert tag=='fresh';i,w=e[2],bytes(e[3]);assert isinstance(i,int)and i>=0 and w not in A[g]
                self.events.append((g,i,w));counts[i,w]+=1;bind(g,w,t+1)
        T=len(self.events)
        for (g,w),l in start.items():
            if l<T:interval.append((g,w,l,T))
        self.intervals=tuple(interval);self.counts=counts
        self.times=defaultdict(list);scope=defaultdict(list);types=defaultdict(set)
        for t,(g,i,w)in enumerate(self.events):
            self.times[g,i].append(t);scope[g].append(t);types[g].add(i)
        R=defaultdict(list);self.stats={'allocations':T,'lifetime_intervals':len(interval),'type_checks':0,'interval_scanned_events':0}
        for g,w,l,r in interval:
            a=bisect_left(scope[g],l);b=bisect_left(scope[g],r)
            if len(types[g])<=b-a:C=types[g]
            else:
                C={self.events[t][1]for t in scope[g][a:b]};self.stats['interval_scanned_events']+=b-a
            for i in C:
                self.stats['type_checks']+=1
                X=self.times[g,i];a=bisect_left(X,l);b=bisect_left(X,r)
                if a<b:R[g,i,w].append((a,b))
        self.R={}
        for k,V in R.items():
            P=[]
            for a,b in sorted(V):
                if P and a<=P[-1][1]:P[-1]=(P[-1][0],max(P[-1][1],b))
                else:P.append((a,b))
            self.R[k]=tuple(P)
        W=defaultdict(set)
        for i,w in self.counts:W[i].add(w)
        for g,i,w in self.R:W[i].add(w)
        self.W={i:WordPlan(w)for i,w in W.items()}
        self.stats.update({'typed_word_pairs':sum(len(w)for w in W.values()),'typed_intervals':sum(map(len,self.R.values())),'word_prefix_edges':sum(len(p.T)-1 for p in self.W.values())})
    def probs(self,sources,which=None):
        return {(i,w):p for i,P in self.W.items()if which is None or i in which for w,p in P.evaluate(sources[i]).items()}
    def range_delta(self,p,which=None):
        D={k:[F(0)]*(len(t)+1)for k,t in self.times.items()if which is None or k[1] in which}
        for (g,i,w),R in self.R.items():
            if (g,i)not in D:continue
            z=p[i,w];v=D[g,i]
            if z:
                for a,b in R:v[a]+=z;v[b]-=z
        out={}
        for k,v in D.items():
            s=F(0);x=[]
            for d in v[:-1]:s+=d;x.append(s)
            out[k]=tuple(x)
        return out
    def score(self,sources):
        p=self.probs(sources);E=self.range_delta(p);D={k:tuple(1-z for z in v)for k,v in E.items()}
        assert all(z>=0 for v in D.values()for z in v)
        if any(not z for v in D.values()for z in v):return Score(p,D,None,'unavailable',tuple(sources))
        L=prod((p[i,w]**n for (i,w),n in self.counts.items()),start=F(1))/prod((z for v in D.values()for z in v),start=F(1))
        return Score(p,D,L,'positive'if L else 'zero',tuple(sources))
    def edit(self,old,sources):
        """Exact candidate ratio. Detect actual changed source descriptors;
        no caller-maintained changed-type mask that can leave stale state.
        Structural operation proxies choose delta vs new range and ratio
        vs full product, preserving full rational semantics.
        """
        S=tuple(sources);assert len(S)==len(old.sources)
        changed={i for i in self.W if S[i] is not old.sources[i]and S[i]!=old.sources[i]}
        if old.status!='positive':
            z=self.score(S);return z,None,dict(route='full_nonpositive')
        if not changed:return Score(old.probabilities,old.denominators,old.likelihood,old.status,S),F(1),dict(route='reuse')
        p=self.probs(S,changed);delta={k:v-old.probabilities[k]for k,v in p.items()}
        dn=Counter();fn=Counter()
        for (g,i,w),R in self.R.items():
            if i in changed:
                if delta[i,w]:dn[i]+=len(R)
                if p[i,w]:fn[i]+=len(R)
        delta_types={i for i in changed if dn[i]<fn[i]};new_types=changed-delta_types
        E=self.range_delta(delta,delta_types);N=self.range_delta(p,new_types);D=old.denominators.copy()
        for k,v in E.items():D[k]=tuple(a-b for a,b in zip(D[k],v))
        for k,v in N.items():D[k]=tuple(1-x for x in v)
        assert all(z>=0 for v in D.values()for z in v)
        prob=old.probabilities.copy();prob.update(p)
        keys=set(E)|set(N)
        info=dict(route='range',affected_types=len(changed),delta_types=len(delta_types),new_range_types=len(new_types),affected_word_pairs=len(p),
                  affected_allocations=sum(len(D[k])for k in keys),delta_interval_updates=sum(dn[i]for i in delta_types),new_interval_updates=sum(fn[i]for i in new_types))
        if any(not z for k in keys for z in D[k]):return Score(prob,D,None,'unavailable',S),None,info
        # Ratio uses one divide and multiply per affected term; full
        # product uses all terms + final divisions. Structural comparison
        # only, no claim physical BigInt runtime optimality.
        a=sum(i in changed for i,w in self.counts)+sum(len(D[k])for k in keys)
        b=len(self.counts)+sum(map(len,D.values()))
        if 2*a<=b+2:
            r=prod(((p[i,w]/old.probabilities[i,w])**n for (i,w),n in self.counts.items()if i in changed),start=F(1))
            r*=prod((a/b for k in keys for a,b in zip(old.denominators[k],D[k])),start=F(1))
            z=old.likelihood*r;info['product_route']='ratio'
        else:
            z=prod((prob[i,w]**n for (i,w),n in self.counts.items()),start=F(1))/prod((x for v in D.values()for x in v),start=F(1))
            r=z/old.likelihood;info['product_route']='full'
        return Score(prob,D,z,'positive'if z else 'zero',S),r,info

def finite_source(weights,stop=F(1,2)):
    import pretrain_native_fresh_lexical_20261231 as L
    A=tuple(range(len(weights)));z=sum(weights);p=tuple(F(w,z)for w in weights)
    return L.Source((F(1),F(0),F(0)),(F(0),stop,F(1)),
       (tuple((x,1,q)for x,q in zip(A,p)),tuple((x,2,(1-stop)*q)for x,q in zip(A,p)),()))
def direct_score(events,sources,cache=None):
    A=defaultdict(Counter);P=F(1);work=0;C={}if cache is None else dict(cache);status='positive'
    def prob(i,w):
        if (i,w)not in C:C[i,w]=sources[i].word(w)
        return C[i,w]
    for e in events:
        z,g=e[:2]
        if z=='bind':A[g][e[2]]+=1
        elif z=='release':
            A[g][e[2]]-=1
            if not A[g][e[2]]:del A[g][e[2]]
        else:
            i,w=e[2:];assert w not in A[g]
            d=1-sum((prob(i,v)for v in A[g]),F(0));work+=len(A[g])
            if not d:status='unavailable'
            elif status!='unavailable':P*=prob(i,w)/d
            A[g][w]+=1
    return ('unavailable',None,work)if status=='unavailable'else ('positive'if P else 'zero',P,work)
def test_scope():
    import random,itertools,json,time
    R=random.Random(20261231);S=[finite_source([1,2,3]),finite_source([3,1,2],F(1,3))]
    words=[bytes(x)for n in [1,2]for x in itertools.product(range(3),repeat=n)]
    T=ExclusionTrie(S);A=Counter();checks=0
    for j in range(80):
        x=R.choice(words)
        if A[x]and R.randrange(2):T.release(x);A[x]-=1
        else:T.bind(x);A[x]+=1
        if not A[x]:del A[x]
        assert T.active==dict(A)
        for i in range(2):
            d=1-sum((S[i].word(w)for w in A),F(0))
            if not d:
                try:T.begin(i);assert False
                except Unavailable:checks+=1
                continue
            for p in [b'',bytes([0]),bytes([1,2]),b'\xff']:
                Z={w:S[i].word(w)for w in words if w not in A and w.startswith(p)}
                z=sum(Z.values(),F(0));r=T.law(i,p)
                assert r['prefix_probability']==z/d
                if not z:assert r['conditional'] is None
                else:
                    stop,nxt=r['conditional'];assert stop==Z.get(p,F(0))/z
                    assert all(nxt[x]==sum((q for w,q in Z.items()if len(w)>len(p)and w[len(p)]==x),F(0))/z for x in range(256))
                checks+=1
    T=ExclusionTrie(S);T.bind(b'\0');C=T.begin(0);w=b'\1\2';p=S[0].word(w)/(1-S[0].word(b'\0'))
    for x in w:assert C.feed(x)>0
    assert C.finish()==(w,p);assert w in T.active;checks+=1
    C=T.begin(0);T.replace_sources([finite_source([3,2,1]),S[1]])
    try:C.law();assert False
    except ValueError:checks+=1
    # Source-type lazy aggregate exact after model edit.
    for i in range(2):
        d=1-sum((T.sources[i].word(w)for w in T.active),F(0))
        assert T.begin(i).D==d;checks+=1
    A={b'\0',b'\1',b'\2\0'};B={b'\1'};q=S[0];a=1-sum(q.word(w)for w in A);b=1-sum(q.word(w)for w in B)
    tv=sum((abs((q.word(w)/a if w not in A else 0)-(q.word(w)/b if w not in B else 0))for w in words),F(0))/2
    assert tv==retention(q,A,B)['tv'];checks+=1
    for trial in range(18):
        S=[finite_source([1,2,3]),finite_source([3,1,2],F(1,3))];A=defaultdict(Counter);events=[]
        for t in range(80):
            g=R.randrange(3)
            if A[g] and (R.randrange(3)==0 or len(A[g])>=len(words)-1):
                w=R.choice(list(A[g]));events.append(('release',g,w));A[g][w]-=1
                if not A[g][w]:del A[g][w]
            elif A[g]and R.randrange(4)==0:
                w=R.choice(list(A[g]));events.append(('bind',g,w));A[g][w]+=1
            else:
                w=R.choice([x for x in words if x not in A[g]]);i=R.randrange(2);events.append(('fresh',g,i,w));A[g][w]+=1
        P=LifetimePlan(events);o=P.score(S);v=direct_score(events,S);assert (o.status,o.likelihood)==v[:2];checks+=1
        for i in range(2):
            C=S.copy();C[i]=finite_source([R.randrange(1,6)for _ in range(3)])
            t,r,info=P.edit(o,C);x=direct_score(events,C);assert (t.status,t.likelihood)==x[:2]
            assert r==t.likelihood/o.likelihood;checks+=2
    # Zero complete support vs semantic unavailable distinct.
    import pretrain_native_fresh_lexical_20261231 as L
    esc=finite_source([1,1]);P=LifetimePlan([('bind',0,b'\0'),('fresh',0,0,b'\1')]);o=P.score((esc,))
    one=L.Source((F(1),F(0)),(F(0),F(1)),(((0,1,F(1)),),()))
    t,r,s=P.edit(o,(one,));assert t.status=='unavailable'and r is None;checks+=1
    # Strong direct cached probabilities + active-set sums vs range plan.
    n=2048;keep=512;S=[finite_source([1]*64,F(0)),finite_source([1]*64,F(0))];events=[];V=[bytes([i//64,i%64])for i in range(n)]
    for i,w in enumerate(V):
        if i>=keep:events.append(('release',0,V[i-keep]))
        events.append(('fresh',0,i%2,w))
    st=time.perf_counter();P=LifetimePlan(events);prep=time.perf_counter()-st
    st=time.perf_counter();o=P.score(S);old=time.perf_counter()-st
    C=S.copy();C[0]=finite_source([1+(x%3)for x in range(64)],F(0));st=time.perf_counter();t,r,info=P.edit(o,C);inc=time.perf_counter()-st
    st=time.perf_counter();u=direct_score(events,C,cache=t.probabilities);dt=time.perf_counter()-st
    assert u[1]==t.likelihood;checks+=1
    return {'checks':checks,'bench':{'allocations':n,'retained_window':keep,'prep_seconds':prep,'initial_score_seconds':old,'edit_seconds':inc,'strong_cached_direct_seconds':dt,'direct_active_probability_terms':u[2],'plan':P.stats,'edit':info,'ratio_bits':[r.numerator.bit_length(),r.denominator.bit_length()]}}
if __name__=='__main__':
 import json
 print(json.dumps(test_scope(),sort_keys=True))
