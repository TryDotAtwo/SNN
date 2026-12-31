"""Sparse physical integer/ticket forward consumer of direct_blocks.Typed.
Exact and rounded laws. State weights are only byte tickets or positive
projective integers; scalar source likelihood is independent provider state.
"""
from collections import Counter,defaultdict
from fractions import Fraction as F
from math import gcd
from renewal_lanes import add,merge,total,frac,Arithmetic,Unresolved
from direct_blocks import Cache,Typed
DEN=1<<64
B=('B',)

def live_memory(keys):
    return sum(t.bytes for t in {k[1] for k in keys if k[0]=='T'})
def graph_mass(g,i):
    if not g.reverse:return (int(i==0),1)
    return g.V[i]*g.e[i],g.Vden*g.D

def cells(b):
    # Unit coefficient launch ABI from existing Typed.build/Cache.start.
    k=b[0]
    if k=='G':
        g=b[1]
        for i in range(g.n):
            n,d=graph_mass(g,i)
            if n:yield ('G',g,i),n,d
    elif k=='T':
        _,t,u,c=b
        assert u==0 and t.live(u)==1
        yield ('T',t,u),1,1
    else:
        _,f,end,p,c,q=b
        assert p==b'' and q==1
        yield ('S',f,end,p,F(q)),1,1

def addf(target,src,f):
    f=F(f)
    if f:merge(target,src,f.numerator,f.denominator)

class Decoder:
    def __init__(self,base,typed,cache,tickets=256,width=128,arithmetic='auto',rule='maximin',score='exact',exact_bits_cap=None,on_unresolved_projection='refuse',detailed_ledger=False,verify_transition=False):
        assert tickets is None or isinstance(tickets,int) and tickets>0
        assert score in ('none','interval','exact') and rule in ('maximin','additive','upper')
        assert on_unresolved_projection in ('refuse','upper')
        self.base=base;self.typed=typed;self.cache=cache
        self.D=tickets;self.width=width;self.mode=arithmetic;self.rule=rule;self.score=score
        self.cap=exact_bits_cap;self.proj_fallback=on_unresolved_projection;self.detail=detailed_ledger;self.verify=verify_transition
        self.reset()
    def reset(self):
        self.base.reset()
        self.A=Arithmetic(self.width,self.mode,self.cap);self.stat=Counter();self.round_hist=Counter();self.robust_hist=Counter();self.robust_floor={};self.last_bound=(1,1)
        self.raw=bytearray();self.keys=(B,);self.weights=None;self.Z=self.D or 1
        # None stores the one implicit coordinate coefficient self.Z.
        self.plan_cache=None;self.score_cache={}
    def current(self):
        W=(self.Z,) if self.weights is None else self.weights
        return {k:{1:w} for k,w in zip(self.keys,W)}
    def start(self,plan,weight,unit):
        for k,n,d in cells(unit):merge(plan[k],weight,n,d)
    def work_ledger(self,tag,rows):
        if not self.detail:return
        R=tuple(rows)
        n=sum(len(z) for z in R);b=sum(d.bit_length()+abs(a).bit_length() for z in R for d,a in z.items());w=max((max(d.bit_length(),abs(a).bit_length())for z in R for d,a in z.items()),default=0)
        self.stat['max_'+tag+'_lanes']=max(self.stat['max_'+tag+'_lanes'],n)
        self.stat['max_'+tag+'_integer_payload_bits']=max(self.stat['max_'+tag+'_integer_payload_bits'],b)
        self.stat['max_'+tag+'_single_input_bits']=max(self.stat['max_'+tag+'_single_input_bits'],w)
    def split(self):
        if self.plan_cache is not None:return self.plan_cache
        S=self.current();w=S.pop(B,{})
        P=defaultdict(dict,S);base={}
        if w:
            r,O=self.typed.plan(bytes(self.raw));addf(base,w,r)
            for o in O:
                W={};addf(W,w,o[1])
                if not W:continue
                block=self.typed.build(o,F(1),live_memory(P))
                self.start(P,W,block);self.stat['start_'+block[0]]+=1
        self.stat['max_preemit_slots']=max(self.stat['max_preemit_slots'],len(P))
        self.stat['max_trie_bytes']=max(self.stat['max_trie_bytes'],live_memory(P))
        self.work_ledger('preemit',list(P.values())+[base]);self.plan_cache=(base,P);self.score_cache={}
        return self.plan_cache
    def native(self,P,y=None,destinations=False):
        # For all-symbol consumer accumulate byte masses only; actual
        # graph/continuation destinations materialized only on selected y.
        assert not destinations or y is not None
        out=defaultdict(dict);graphs=defaultdict(dict)
        def emit(letter,k,src,n=1,d=1):
            if n and (y is None or letter==y):
                merge(out[k if destinations else letter],src,n,d)
        def emitf(letter,k,src,v):
            v=F(v);emit(letter,k,src,v.numerator,v.denominator)
        for k,w in P.items():
            kind=k[0]
            if kind=='G':graphs[k[1]][k[2]]=w;continue
            if kind=='T':
                _,t,u=k;L=t.live(u);assert L>0
                if y is None:
                    for a,j in t.ch[u].items():emitf(a,None,w,t.total[j]/L)
                else:
                    j=t.ch[u].get(y)
                    if j is None:continue
                    if not destinations:emitf(y,None,w,t.total[j]/L);continue
                    emitf(y,B,w,t.term[j]/L)
                    for h,d in t.cont[j]:
                        emitf(y,('L',d),w,h/L)
                    v=t.live(j)
                    if v:emitf(y,('T',t,j),w,v/L)
                self.stat['trie_row_uses']+=1
                continue
            assert kind=='S';_,f,end,p,q=k;assert q>0
            support=self.typed.support
            letters=(range(256) if support is None else support) if y is None else (y,)
            for a in sorted(letters):
                if support is not None and a not in support:continue
                # Cache exact provider query from the all-byte consumer for
                # the selected-byte update. Lifetime at most this step.
                h=(k,a);z=self.score_cache.get(h)
                if z is None:
                    x=p+bytes([a]);z=F(f(x));self.score_cache[h]=z
                    self.stat['scalar_queries']+=1
                if not z:continue
                assert 0<z<=q
                x=p+bytes([a]);emitf(a,B if x.endswith(end) else ('S',f,end,x,z),w,z/q)
        for g,W in graphs.items():
            if not g.reverse:
                if y is None or y==g.marker:
                    for i,w in W.items():emit(g.marker,B,w,g.e[i],g.D)
            elif (y is None or y==g.marker) and 0 in W:
                emit(g.marker,B,W[0],g.Vden,g.V[0])
            letters=g.letters if y is None else ((y,) if y in g.letters else ())
            for a in sorted(letters):
                if g.functional:
                    # Edges from every phase to its unique next phase.
                    # Forward active rows only. Reverse scans possible
                    # predecessors (sparse optional incoming index extension).
                    t=g.tickets[a]
                    it=range(g.n) if g.reverse else W
                    E=((i,g.dest[i],t[i]) for i in it if t[i])
                else:E=g.by[a]
                for i,j,n in E:
                    self.stat['graph_edge_scans']+=1
                    if g.reverse:
                        w=W.get(j)
                        if w:emit(a,('G',g,i),w,n*g.V[i],g.D*g.V[j])
                    else:
                        w=W.get(i)
                        if w:emit(a,('G',g,j),w,n,g.D)
        return out
    def candidates(self):
        base,P=self.split()
        n=self.base.vector()
        N=self.native(P)
        # Non-native mass is proportional to one immutable base row.
        # Only best base byte and every positive native byte needed.
        j=max(range(256),key=lambda x:n[x]);C=set(N)|{j}
        out={}
        for y in sorted(C):
            z=dict(N.get(y,{}))
            merge(z,base,n[y],DEN)
            if z:out[y]=z
        self.stat['candidate_cells']+=len(out)
        self.work_ledger('greedy',list(P.values())+[base]+list(N.values())+list(out.values()))
        return out
    def exact_vector(self):
        # Explicit oracle/export; never part of normal greedy.
        base,P=self.split();N=self.native(P)
        n=self.base.vector();v=[]
        for y in range(256):
            z=dict(N.get(y,{}));merge(z,base,n[y],DEN)
            v.append(frac(z)/self.Z)
        assert sum(v)==1
        return tuple(v)
    def successor(self,y):
        base,P=self.split();out=self.native(P,y,True)
        merge(out[B],base,self.base.num(y),DEN)
        # Trie continuation consumes no further byte. Expand START state
        # now, before projection; marker mass previously ready is separate.
        launches=[(k,out.pop(k)) for k in tuple(out) if k[0]=='L']
        live=live_memory(P)
        for k,w in launches:
            if not w:continue
            d=k[1];unit=self.cache.start(d,F(1),live);self.start(out,w,unit)
            self.stat['continuation_'+unit[0]]+=1
        out={k:v for k,v in out.items() if v}
        assert out
        self.work_ledger('successor',list(P.values())+[base]+list(out.values())+[w for k,w in launches])
        return out
    def commit(self,y,out,expected=None):
        # Deterministic slot order by producer insertion, always use same
        # order for scalar reference projector. Order matters only exact
        # tie decisions; identical laws can still be split/coalesced.
        # Ready first when present; sorted support is not required.
        keys=tuple(([B] if B in out else [])+[k for k in out if k!=B])
        R=tuple(out[k] for k in keys);S=total(R)
        if expected is not None and self.verify:assert self.A.sign(S,expected)==0
        K=len(keys);limit=self.Z
        lam=F(1);robust=False
        if self.D is not None and K<=self.D:
            if self.rule=='upper':
                m,lam=self.A.robust_project(R,self.D);robust=True
            else:
                try:
                    m=self.A.project(R,self.D,limit,self.rule);lam=F(self.D-K+1,self.D)
                except Unresolved:
                    if self.proj_fallback!='upper':raise
                    # This is an explicitly authorized DIFFERENT projection.
                    # Exact ranking/score consumers still refuse if needed.
                    m,lam=self.A.robust_project(R,self.D);robust=True
            Z=self.D;assert len(m)==K and min(m)>0 and sum(m)==Z
            if K==1:W=None
            elif self.D<=256:W=bytearray(m)
            else:W=tuple(m)
            self.stat['rounded_steps']+=int(K>1)
            self.stat['max_ticket_payload_bytes']=max(self.stat['max_ticket_payload_bytes'],len(W) if isinstance(W,bytearray) else 0)
        else:
            # K>D: exact current-law fallback, not restoration of the
            # counterfactual unrounded original model.
            m=self.A.exact_state(R,limit);Z=sum(m)
            W=None if K==1 else m
            self.stat['exact_fallback_steps']+=int(self.D is not None)
        # Optional conditional score consumer; no persistent rational needed
        # for an integer-ticket greedy driver.
        prob=self.A.score(S,limit,self.score)
        if self.D is not None and K<=self.D:
            if robust:
                self.robust_hist[K]+=1
                self.robust_floor[K]=min(lam,self.robust_floor.get(K,F(1)))
            else:self.round_hist[K]+=1
        self.last_bound=(lam.numerator,lam.denominator)
        self.keys,self.weights,self.Z=keys,W,Z
        self.stat['max_support']=max(self.stat['max_support'],K)
        self.stat['max_dynamic_integer_bits']=max(self.stat['max_dynamic_integer_bits'],max(map(int.bit_length,m)))
        self.stat['max_selected_lanes']=max(self.stat['max_selected_lanes'],sum(map(len,R)))
        self.stat['max_scalar_prefix_bytes']=max(self.stat['max_scalar_prefix_bytes'],sum(len(k[3]) for k in keys if k[0]=='S'))
        self.stat['raw_tape_bytes']=len(self.raw)+1
        self.raw.append(y);self.base.observe(y);self.plan_cache=None;self.score_cache={}
        return prob
    def base_only(self):
        a,P=self.split()
        return not P and a=={1:self.Z}
    def ready_commit(self,y,n):
        assert self.keys==(B,) and 0<n<=DEN
        # No pending/native launch: conditional is exactly immutable base,
        # normalization returns same implicit ready state independent of y.
        # A pure-ready state is provably unaffected by any ticket projection.
        if self.score=='none':q=None
        elif self.score=='interval':q=self.A.score({DEN:n},1,'interval')
        else:q=self.A.score({DEN:n},1,'exact')
        self.last_bound=(1,1);self.stat['base_only_steps']+=1
        if self.D is not None:self.round_hist[1]+=1
        self.stat['max_support']=max(self.stat['max_support'],1)
        self.stat['max_dynamic_integer_bits']=max(self.stat['max_dynamic_integer_bits'],self.Z.bit_length())
        self.stat['raw_tape_bytes']=len(self.raw)+1
        self.raw.append(y);self.base.observe(y);self.plan_cache=None;self.score_cache={}
        return q
    def observe(self,y):
        if self.base_only():return self.ready_commit(y,self.base.num(y))
        return self.commit(y,self.successor(y))
    def greedy(self):
        if self.base_only():
            n=self.base.vector();y=max(range(256),key=lambda i:n[i]);self.stat['candidate_cells']+=1
            return y,self.ready_commit(y,n[y])
        C=self.candidates();y=self.A.winner(C,self.Z)
        return y,self.commit(y,self.successor(y),C[y])
    def physical(self):
        # Verification only; weights remain integer internally.
        w=(self.Z,) if self.weights is None else self.weights
        return {k:F(m,self.Z) for k,m in zip(self.keys,w)}
    def ledger(self):
        from reverse_provider import objsize
        # Provider objects separately owned by existing Cache/Typed. These
        # are visible Python logical storage, not a total RSS upper.
        pfx=sum(objsize((k[3],k[4])) for k in self.keys if k[0]=='S')
        return dict(core=dict(self.stat),arithmetic=dict(self.A.stat),
            typed=dict(self.typed.stat),cache=dict(self.cache.stat),
            static_graph_bytes=self.cache.used,live_trie_bytes=live_memory(self.keys),
            raw_tape_bytes=len(self.raw),state_slots=len(self.keys),
            slot_key_container_bytes=objsize(self.keys),
            physical_integer_container_bytes=objsize(self.weights)+objsize(self.Z),
            scalar_prefix_sources_payload_bytes=pfx,round_hist=dict(self.round_hist),
            robust_hist=dict(self.robust_hist),robust_floor={k:(v.numerator,v.denominator) for k,v in self.robust_floor.items()},
            last_step_bound=self.last_bound)
