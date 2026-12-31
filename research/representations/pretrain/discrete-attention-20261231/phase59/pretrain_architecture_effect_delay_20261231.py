"""Finite raw support transducer: exact observable-effect delay and
reachable unresolved overlay support. Twin-plant graph (known method),
effect-by-position rather than failure-only observation.
"""
from collections import defaultdict,deque

class Graph:
    """One observed byte per edge. Edge labels=(raw,effect); token is
    stable support-choice identity for no-good clauses. No epsilon cycles.
    For exact minimal-delay necessity, all abstract positive paths realizable.
    """
    def __init__(self,n,initial,edges,alphabet):
        self.n=int(n);self.initial=tuple(sorted(set(initial)));self.alphabet=tuple(alphabet)
        assert self.n>=1 and self.initial and all(0<=i<n for i in self.initial)
        assert len(set(self.alphabet))==len(self.alphabet) and all(isinstance(x,int) and 0<=x<256 for x in self.alphabet)
        self.rows=[defaultdict(list) for _ in range(n)]
        for s,x,e,t,tag in edges:
            assert 0<=s<n and 0<=t<n and x in self.alphabet
            self.rows[s][x].append((t,e,tag))
    def outgoing(self,p):
        a,b=p
        for x,A in self.rows[a].items():
            for u,e,i in A:
                for v,f,j in self.rows[b].get(x,()):
                    yield ((u,v),x,e,f,i,j)

def chain(pred,p):
    out=[]
    while pred[p] is not None:
        u,e=pred[p];out.append(e);p=u
    return list(reversed(out))
def edges_tags(P):return frozenset(z for e in P for z in e[-2:])

def delay(G,max_pairs=None,max_pair_edges=None):
    """Exact minimal additional observed-byte delay D. Effect at byte k
    identified at k+D. Any mismatched edge followed by arbitrary common
    suffix gives infinite delay. Named graph caps return unresolved."""
    start=[(a,b) for a in G.initial for b in G.initial]
    pred={p:None for p in start};Q=deque(start);A={};seeds={};m=0
    if max_pairs is not None and len(pred)>max_pairs:return dict(status='unresolved_cap',pairs=len(pred),edges=m)
    while Q:
        p=Q.popleft();out=[]
        for e in G.outgoing(p):
            q,x,f,h,_,_=e;m+=1
            if max_pair_edges is not None and m>max_pair_edges:return dict(status='unresolved_cap',pairs=len(pred),edges=m)
            out.append(e)
            if f!=h and q not in seeds:seeds[q]=p,e
            if q not in pred:
                pred[q]=p,e;Q.append(q)
                if max_pairs is not None and len(pred)>max_pairs:return dict(status='unresolved_cap',pairs=len(pred),edges=m)
        A[p]=out
    if not seeds:return dict(status='exact',delay=0,pairs=len(pred),edges=m,witness=None)
    # Common continuation paths after some already distinguished effect.
    after={p:None for p in seeds};Q=deque(seeds);in_deg={p:0 for p in seeds}
    while Q:
        p=Q.popleft()
        for e in A[p]:
            q=e[0]
            if q not in after:after[q]=(p,e);Q.append(q);in_deg[q]=0
            in_deg[q]+=1
    Q=deque(p for p,d in in_deg.items() if not d);order=[]
    while Q:
        p=Q.popleft();order.append(p)
        for e in A[p]:
            q=e[0];in_deg[q]-=1
            if not in_deg[q]:Q.append(q)
    def prefix(seed):
        p,e=seeds[seed];return chain(pred,p)+[e]
    if len(order)!=len(after):
        # Remaining vertices each have predecessor in remaining graph.
        # Follow predecessor edges backwards to an actual repeated cycle.
        rem={p for p,d in in_deg.items() if d};back={}
        for p in rem:
            for e in A[p]:
                if e[0] in rem:back[e[0]]=p,e
        q=next(iter(rem));seen={};B=[]
        while q not in seen:
            seen[q]=len(B);p,e=back[q];B.append((q,p,e));q=p
        cycle=[e for dest,src,e in reversed(B[seen[q]:])]
        # q is cycle start, last edge returns q.
        assert cycle[-1][0]==q
        post=chain(after,q);seed=q
        while after[seed] is not None:seed=after[seed][0]
        pre=prefix(seed)
        return dict(status='exact',delay=None,pairs=len(pred),edges=m,
          witness=dict(prefix=pre,after=post,cycle=cycle,tags=edges_tags(pre+post+cycle),mismatch_at=len(pre)-1))
    # Longest common continuation for all mismatch seeds.
    D={};choice={}
    for p in reversed(order):
        e=max(A[p],key=lambda e:1+D[e[0]],default=None)
        D[p]=0 if e is None else 1+D[e[0]]
        if e is not None:choice[p]=e
    seed=max(seeds,key=lambda p:D[p]);post=[];q=seed
    while q in choice:e=choice[q];post.append(e);q=e[0]
    pre=prefix(seed)
    return dict(status='exact',delay=len(post)+1,pairs=len(pred),edges=m,
      witness=dict(prefix=pre,after=post,cycle=[],tags=edges_tags(pre+post),mismatch_at=len(pre)-1))

def violation(G,D,**caps):
    """Returns exact no-good witness if required maximum delay violated."""
    assert D>=0;r=delay(G,**caps)
    if r['status']!='exact':return dict(status='unresolved_cap')
    if r['delay'] is not None and r['delay']<=D:return dict(status='pass',certificate=r)
    z=r['witness'];post=z['after'];cycle=z['cycle']
    # Full finite witness or lasso edge set suffices, even if requested
    # D smaller. Stored support identities are sufficient to realize witness.
    assert cycle or len(post)>=D
    return dict(status='fail',tags=z['tags'],certificate=r)

def observer(G,D,max_states=None,max_arcs=None):
    """Exact reachable controller/effect suffix-set states at declared D.
    Only run if delay certificate <=D; any inconsistency explicit.
    Full support of declared alphabet and maximum alternatives exact for
    realizable abstract graph. Exponential compile, named caps."""
    assert D>=0
    start=frozenset((q,()) for q in G.initial);ids={start:0};Q=deque([start]);pred={start:None}
    peak=len(start);overlay_peak=1;arcs=0;unsupported=None;witness_peak=b''
    def raw(s):
        out=[]
        while pred[s] is not None:
            s,x=pred[s];out.append(x)
        return bytes(reversed(out))
    if max_states is not None and max_states<1:return dict(status='unresolved_cap')
    while Q:
        s=Q.popleft()
        for x in G.alphabet:
            z=frozenset((p,u+(e,)) for q,u in s for p,e,_ in G.rows[q].get(x,()))
            arcs+=1
            if max_arcs is not None and arcs>max_arcs:return dict(status='unresolved_cap',states=len(ids),peak_seen=peak,arcs=arcs)
            if not z:
                if unsupported is None:unsupported=raw(s)+bytes([x])
                continue
            if len(next(iter(z))[1])>D:
                first={u[0] for p,u in z}
                if len(first)!=1:return dict(status='invalid_delay',word=raw(s)+bytes([x]))
                z=frozenset((p,u[1:]) for p,u in z)
            if len(z)>peak:peak=len(z);witness_peak=raw(s)+bytes([x])
            overlay_peak=max(overlay_peak,len({u for p,u in z}))
            if z not in ids:
                ids[z]=len(ids);pred[z]=(s,x);Q.append(z)
                if max_states is not None and len(ids)>max_states:return dict(status='unresolved_cap',states=len(ids),peak_seen=peak,arcs=arcs)
    return dict(status='exact',states=len(ids),arcs=arcs,max_pairs=peak,max_overlays=overlay_peak,
      peak_witness=witness_peak,full_support=unsupported is None,unsupported=unsupported)

def coverage(G,max_states=None,max_arcs=None):
    """Raw alphabet universality on support NFA, independent of effect delay.
    Exact if every abstract path realizable; shortest missing prefix."""
    s=frozenset(G.initial);pred={s:None};Q=deque([s]);arcs=0
    if max_states is not None and max_states<1:return dict(status='unresolved_cap')
    while Q:
        s=Q.popleft()
        for x in G.alphabet:
            arcs+=1
            if max_arcs is not None and arcs>max_arcs:return dict(status='unresolved_cap',states=len(pred),arcs=arcs)
            z=frozenset(p for q in s for p,_,_ in G.rows[q].get(x,()))
            if not z:
                out=[x]
                while pred[s] is not None:s,y=pred[s];out.append(y)
                return dict(status='exact',full_support=False,word=bytes(reversed(out)),states=len(pred),arcs=arcs)
            if z not in pred:
                pred[z]=(s,x);Q.append(z)
                if max_states is not None and len(pred)>max_states:return dict(status='unresolved_cap',states=len(pred),arcs=arcs)
    return dict(status='exact',full_support=True,states=len(pred),arcs=arcs)

