"""Observed raw stop/prefix event partition for globally conditioned
finite native programs. Exact product, factorized trie/epsilon closure
and continuation reward. No corpus or semantic target filtering.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,Counter
from time import perf_counter
import pretrain_native_regular_condition_20261231 as C
import pretrain_native_lexical_resolvent_20261231 as R
import pretrain_native_fresh_lexical_20261231 as L

def rowkey(rows):
    return tuple(tuple(sorted(r.items())) for r in rows)
def dot(a,b):return sum((x*y for x,y in zip(a,b)),F(0))
def add(D,k,v):
    if v:
        D[k]+=v
        if not D[k]:del D[k]

class Observations:
    """Fixed multiset of independent raw evidence episodes (stopped,
    prefix/censored). A prefix event may overlap another event. Internal
    *terminal* bucket is disjoint: one exact-stop event (or -1), and
    deepest observed prefix event (or -1). A divergence keeps the deepest
    prefix reached, never re-enters the trie.
    """
    def __init__(self,events,max_route_records=None):
        if max_route_records is not None and (type(max_route_records) is not int or max_route_records<0):raise ValueError('route cache record cap')
        self.max_routes=max_route_records;D=Counter()
        for w,closed,n in events:
            if not isinstance(w,bytes) or type(closed) is not bool or type(n) is not int or n<=0:raise ValueError('raw event')
            D[w,closed]+=n
        self.ev=tuple(sorted(D));self.count=tuple(D[k] for k in self.ev);self.total=sum(self.count)
        self.next=[{}];self.parent=[-1];self.inbyte=[None];self.depth=[0]
        self.exact=[-1];self.pref=[-1]
        for i,(w,closed) in enumerate(self.ev):
            s=0
            for b in w:
                if b not in self.next[s]:
                    t=len(self.next);self.next[s][b]=t;self.next.append({});self.parent.append(s);self.inbyte.append(b)
                    self.depth.append(self.depth[s]+1)
                    self.exact.append(-1);self.pref.append(-1)
                s=self.next[s][b]
            (self.exact if closed else self.pref)[s]=i
        self.deep=[];self.pref_parent={};self.routes={};self.route_misses=0
        for i in range(len(self.next)):
            prev=self.deep[self.parent[i]] if i else -1
            if self.pref[i]>=0:self.pref_parent[self.pref[i]]=prev;self.deep.append(self.pref[i])
            else:self.deep.append(prev)
        self.n=len(self.next)
    def step(self,t,w):
        """t >= 0 = still exact trie prefix; negative encodes permanent
        divergence with frozen deepest observed prefix."""
        if t<0:return t
        key=t,w
        if key in self.routes:return self.routes[key]
        self.route_misses+=1
        for b in w:
            z=self.next[t].get(b)
            if z is None:t=-(self.deep[t]+2);break
            t=z
        if self.max_routes is None or len(self.routes)<self.max_routes:self.routes[key]=t
        return t
    def color(self,t):
        return (-1,-t-2) if t<0 else (self.exact[t],self.deep[t])
    def masses(self,B):
        out=[F(0)]*len(self.ev);prefix=defaultdict(F);Z=sum(B.values(),F(0))
        for (e,p),v in B.items():
            if v<0:raise ValueError('negative bucket')
            if e>=0:out[e]+=v
            if p>=0:prefix[p]+=v
        # Parent prefix ID need not be adjacent in event order; process
        # deeper trie vertices first, to sum each overlapping prefix once.
        for t in range(self.n-1,-1,-1):
            p=self.pref[t]
            if p<0:continue
            out[p]=prefix[p];q=self.pref_parent[p]
            if q>=0:prefix[q]+=prefix[p]
        if any(not 0<=x<=Z for x in out):raise ArithmeticError('event mass')
        return dict(Z=Z,event=tuple(out),buckets=dict(B))
    def trie_states(self,D,min_bytes,max_bytes):
        q=[];l=[]
        for t in range(self.n):
            q.append(D.start if not t else D.table[q[self.parent[t]]][self.inbyte[t]])
            l.append(self.depth[t] if max_bytes is not None else min(self.depth[t],min_bytes))
        return tuple(q),tuple(l)

def align_sources(sources):
    """A common integer atlas is a computational embedding, not a
    semantic correspondence. Shorter sources get unreachable STOP1
    fillers; no probability or model wire changes. Handles state birth."""
    S=tuple(sources)
    if not S or any(not isinstance(s,C.Source) for s in S):raise ValueError('valid proper Sources')
    n=max(x.n for x in S);out=[]
    for x in S:
        p=n-x.n
        out.append(x if not p else C.Source(x.alpha+(F(0),)*p,x.stop+(F(1),)*p,x.rows+((),)*p,x.types+(None,)*p))
    return tuple(out)

class UnionProduct:
    """Stabilize union *structural* product coordinates across a finite
    set of valid source alternatives on the same declared state atlas.
    All support births represented before numeric pruning. Product of
    observation tracker optional; if live trie, q and length determined
    by raw prefix and hence no redundant independent DFA/trie factor.
    Rows compile sparse source edge keys and one destination coordinate.
    """
    def __init__(self,sources,dfa,obs=None,min_bytes=0,max_bytes=None,max_states=None,max_edges=None):
        t=perf_counter();self.sources=align_sources(sources);self.D=dfa;self.O=obs
        if not self.sources or any(not isinstance(s,C.Source) for s in self.sources):raise ValueError('valid proper Sources')
        n=self.sources[0].n
        if any(s.n!=n for s in self.sources):raise ValueError('shared source state atlas; direct rebuild for a new atlas')
        if type(min_bytes) is not int or min_bytes<0 or max_bytes is not None and (type(max_bytes) is not int or max_bytes<min_bytes):raise ValueError('length contract')
        self.min=min_bytes;self.max=max_bytes
        edges=[];initial=[]
        for i in range(n):
            edges.append(tuple(sorted({(w,j) for s in self.sources for w,j,p in s.rows[i] if p})))
            if any(s.alpha[i] for s in self.sources):initial.append(i)
        self.edge_keys=tuple(edges);self.n_source=n
        self.Q=[];self.index={};self.terms=[];self.valid_stop=[];self.colors=[];self.by_state=[[] for _ in range(n)];self.alpha_i={}
        def intern(k):
            if k not in self.index:
                if max_states is not None and len(self.Q)>=max_states:raise L.Limit('union product state cap')
                i=len(self.Q);self.index[k]=i;self.Q.append(k);self.by_state[k[0]].append(i)
            return self.index[k]
        if dfa.start in dfa.live:
            for i in initial:
                k=(i,dfa.start,0,0) if obs is not None else (i,dfa.start,0)
                self.alpha_i[i]=intern(k)
        E=0;i=0
        while i<len(self.Q):
            k=self.Q[i];s,q,l=k[:3];o=k[3] if obs is not None else None
            self.valid_stop.append(q in dfa.accept and l>=min_bytes)
            self.colors.append(obs.color(o) if obs is not None else 0);T=[]
            for w,d in self.edge_keys[s]:
                v=self.advance(q,l,w)
                if v is None:continue
                q1,l1=v;k1=(d,q1,l1,obs.step(o,w)) if obs is not None else (d,q1,l1)
                j=intern(k1)
                if max_edges is not None and E>=max_edges:raise L.Limit('union product edge cap')
                T.append(((w,d),j));E+=1
            self.terms.append(tuple(T));i+=1
        self.n=len(self.Q);self.edges=E
        # Exact source row dictionaries once, no candidate weight scan per
        # product state. All instantiated unchanged T rows can share
        # immutable-by-contract dicts from reference.
        self.srcw=tuple(tuple({(w,j):p for w,j,p in row} for row in s.rows) for s in self.sources)
        self.seconds=perf_counter()-t
    def advance(self,q,l,w):
        z=l+len(w)
        if self.max is not None and z>self.max:return None
        if self.max is None:z=min(z,self.min)
        r=self.D.advance(q,w)
        return (r,z) if r in self.D.live else None
    def instance(self,k,reference=None):
        src=self.sources[k];W=self.srcw[k];a=[F(0)]*self.n
        for i,j in self.alpha_i.items():a[j]=src.alpha[i]
        if reference is None:Q=[None]*self.n;f=[None]*self.n;which=range(self.n_source)
        else:
            Q=list(reference['rows']);f=list(reference['stop'])
            S0=self.sources[reference['candidate']]
            which=[i for i in range(self.n_source) if S0.rows[i]!=src.rows[i] or S0.stop[i]!=src.stop[i]]
        edits=[];t=perf_counter();ops=0
        for s in which:
            for i in self.by_state[s]:
                z=defaultdict(F)
                for key,j in self.terms[i]:
                    p=W[s].get(key,F(0))
                    if p:z[j]+=p;ops+=1
                T=dict(z);b=src.stop[s] if self.valid_stop[i] else F(0)
                if reference is None or Q[i]!=T or f[i]!=b:edits.append(i);Q[i]=T;f[i]=b
        return dict(rows=tuple(Q),stop=tuple(f),alpha=tuple(a),candidate=k,affected=tuple(edits),row_ops=ops,seconds=perf_counter()-t)
    def stats(self):
        return dict(states=self.n,union_terms=self.edges,source_rows=self.n_source,seconds=self.seconds,
                    route_cache=0 if self.O is None else len(self.O.routes))

def full_suffix(obj,max_scc=None,max_factor_records=None):
    rows,f=obj['rows'],obj['stop'];P=tuple(sorted(R.productive(rows,f)));D=R.inscope(rows,P);q=R.shape_cost(D)
    if max_factor_records is not None and q['records']>max_factor_records:raise L.Limit('suffix factor records')
    G=R.Factors(D,max_scc);z=G.suffix(tuple(f[i] for i in P));h=[F(0)]*len(f)
    for i,x in zip(P,z):h[i]=x
    return tuple(h),G.stats()

def color_direct(obj,colors,max_scc=None,max_factor_records=None):
    a,D=R.direct_structure(obj['rows'],obj['stop'],obj['alpha']);q=R.shape_cost(D)
    if max_factor_records is not None and q['records']>max_factor_records:raise L.Limit('color factor records')
    G=R.Factors(D,max_scc);v=G.visits(tuple(obj['alpha'][i] for i in a))
    return R.color_sum(v,tuple(obj['stop'][i] for i in a),tuple(colors[i] for i in a)),G.stats()

class EpsilonFactors:
    """Shared exact closure on source-positive reachable states. Factor once
    per distinct reachable epsilon transition matrix, all raw trie RHS.
    Unreachable nonproper SCC cannot contaminate a source-legal closure."""
    def __init__(self,src,max_scc=None,max_factor_records=None,cache=None):
        self.S=src;self.active=tuple(sorted(R.reachable(src.T,src.alpha)));self.local={i:j for j,i in enumerate(self.active)}
        rows=tuple({self.local[j]:p for j,p in D.items()} for D in C.aggregate(tuple(tuple((w,j,p) for w,j,p in src.rows[i] if not w) for i in self.active)))
        self.key=self.active,rowkey(rows);cache={} if cache is None else cache
        self.hit=self.key in cache
        if not self.hit:
            q=R.shape_cost(rows)
            if max_factor_records is not None and q['records']>max_factor_records:raise L.Limit('epsilon factor records')
            cache[self.key]=R.Factors(rows,max_scc)
        self.G=cache[self.key]
    def visits(self,A):
        if any(i not in self.local for i in A):raise ArithmeticError('unreachable incoming state')
        v=self.G.visits(tuple(A.get(i,F(0)) for i in self.active))
        return {i:z for i,z in zip(self.active,v) if z}

class TransferMemo:
    """Boundable exact memo of unconditioned prefix transfer. Keys use
    exact candidate-independent incoming law, epsilon matrix ID and
    all positive-visit source row IDs. Continuation h is intentionally
    *not* cached in the raw transfer. Record cap is logical, not RSS.
    """
    def __init__(self,sources,max_records=None):
        self.max=max_records;self.rows={};self.row_ids=[]
        for S in sources:
            a=[]
            for f,r in zip(S.stop,S.rows):
                k=f,r;self.rows.setdefault(k,len(self.rows));a.append(self.rows[k])
            self.row_ids.append(tuple(a))
        self.eps={};self.visit={};self.transfer={};self.records=0;self.vhit=self.thit=0;self.dropped=0
    def insert(self,D,k,v,cost):
        if self.max is not None and self.records+cost>self.max:self.dropped+=1;return
        D[k]=v;self.records+=cost
    def report(self):return dict(records=self.records,visit_keys=len(self.visit),transfer_keys=len(self.transfer),visit_hits=self.vhit,transfer_hits=self.thit,dropped=self.dropped,row_signature_classes=len(self.rows),epsilon_signature_classes=len(self.eps))

class TrieClosure:
    """Factorized exact denominator and observation partition.
    At still-matching raw prefix t, source states only: DFA+length fixed.
    Empty labels do not change t, so one source epsilon factor reused
    across every trie RHS. Nonempty label jumps to strict descendant or
    first diverges; the latter completes with base h. The *raw* prefix
    transfer is independent of h, enabling exact all-candidate reuse.
    """
    def __init__(self,base,obs):
        if base.O is not None:raise ValueError('base product only')
        self.P=base;self.O=obs;self.q,self.l=obs.trie_states(base.D,base.min,base.max)
    def score(self,k,obj,h,max_scc=None,max_factor_records=None,epsilon_cache=None,memo=None):
        t0=perf_counter();P=self.P;S=P.sources[k];O=self.O
        if len(h)!=P.n:raise ValueError('base potential')
        Z=dot(obj['alpha'],h);B=defaultdict(F)
        if not Z:return O.masses(B)|dict(stats=dict(zero_acceptance=True,seconds=perf_counter()-t0))
        E=EpsilonFactors(S,max_scc,max_factor_records,epsilon_cache)
        before=E.G.stats();A={0:defaultdict(F,{i:a for i,a in enumerate(S.alpha) if a})};live=0;peak=0;rhs=terms=ops=0;route0=O.route_misses
        if memo is not None:
            memo.eps.setdefault(E.key,len(memo.eps));ei=memo.eps[E.key];vhit=thit0=0
        for i in range(O.n):
            if i not in A:continue
            incoming=A.pop(i);live-=len(incoming) if i else 0;q=self.q[i];l=self.l[i]
            if memo is not None:
                key=ei,tuple(sorted(incoming.items()));v=memo.visit.get(key)
                if v is None:
                    v=E.visits(incoming);rhs+=1;memo.insert(memo.visit,key,v,len(key[1])+len(v)+1)
                else:memo.vhit+=1;vhit+=1
                # All row data that affect this local prefix transfer;
                # destination/label/STOP changes are included in IDs.
                trkey=i,key,tuple((s,memo.row_ids[k][s]) for s in sorted(v))
                raw=memo.transfer.get(trkey)
            else:
                v=E.visits(incoming);rhs+=1;raw=None
            if raw is None:
                valid_stop=q in P.D.accept and l>=P.min and (P.max is None or l<=P.max)
                F0=F(0);child=defaultdict(F);flux=defaultdict(F)
                for s,a in v.items():
                    if valid_stop and S.stop[s]:F0+=a*S.stop[s];ops+=2
                    for w,j,p in S.rows[s]:
                        if not w:continue
                        terms+=1;u=P.advance(q,l,w)
                        if u is None:continue
                        q1,l1=u;dest=P.index.get((j,q1,l1))
                        if dest is None:raise AssertionError('union base coordinate')
                        x=O.step(i,w);z=a*p;ops+=1
                        if x>=0:
                            if x<=i:raise AssertionError('strict descendant')
                            child[x,j]+=z;ops+=1
                        else:flux[O.color(x),dest]+=z;ops+=1
                raw=F0,dict(child),dict(flux)
                if memo is not None:memo.insert(memo.transfer,trkey,raw,len(trkey[2])+len(key[1])+len(child)+len(flux)+2)
            elif memo is not None:memo.thit+=1;thit0+=1
            f0,child,flux=raw
            if f0:B[O.color(i)]+=f0;ops+=1
            for (x,j),z in child.items():
                V=A.setdefault(x,defaultdict(F));live+=int(j not in V);V[j]+=z;ops+=1
            for (c,dest),z in flux.items():
                if h[dest]:B[c]+=z*h[dest];ops+=2
            peak=max(peak,live)
        M=O.masses(B)
        if M['Z']!=Z:raise ArithmeticError('partition mass != unconditional accepting normalizer')
        after=E.G.stats()
        return M|dict(stats=dict(visited_trie_RHS=rhs,nonempty_terms=terms,propagation_ops=ops,epsilon_cache_hit=E.hit,
                               epsilon_factor_ops=0 if E.hit else before['factor_ops'],epsilon_solve_ops=after['solve_ops']-before['solve_ops'],
                               epsilon_factor_records=after['factor_records'],epsilon_max_scc=after['max_scc'],peak_pending_records=peak,
                               route_misses=O.route_misses-route0,visit_cache_hits=vhit if memo is not None else 0,transfer_cache_hits=thit0 if memo is not None else 0,
                               seconds=perf_counter()-t0))
