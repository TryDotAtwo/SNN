"""Exact common-denominator count-mixture readout with sparse native ranking.
Actual frozen TRAIN diagnostic, no refit. Uses previous source/interval ABI.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,Counter
from math import lcm
import time,json
import gsm_compose as Root
import pretrain_shared_operator_chart_20261231 as C
import pretrain_gsm_deferred_native_20261231 as Defer

@dataclass
class NativeBase:
    A:int
    D:int
    common:int
    delta:dict
    order:tuple

    def N(self,y):
        assert 0<=y<self.A
        return self.common+self.delta.get(y,0)

    def q(self,y):return F(self.N(y),self.D)

    def best_excluding(self,S):
        # Positive count deltas precede all implicit equal base symbols.
        for y in self.order:
            if y not in S:return y
        # At most len(S)+len(delta)+1 candidates until first omitted.
        for y in range(self.A):
            if y not in S:return y
        return None

    def greedy(self,atoms,g):
        # atoms: normalized semantic first-symbol mass before external gate,
        # with failure excluded but NOT success renormalized.
        g=F(g);assert 0<=g<1
        p={y:F(w)*g for y,w in atoms.items() if w}
        assert all(0<=y<self.A and x>=0 for y,x in p.items())
        assert sum(p.values())<=g
        L=lcm(*(x.denominator for x in p.values()))
        M={y:x.numerator*(L//x.denominator) for y,x in p.items()}
        B=L-sum(M.values());assert B>0
        a=self.best_excluding(M)
        cand=set(M)
        if a is not None:cand.add(a)
        return max(cand,key=lambda y:(B*self.N(y)+self.D*M.get(y,0),-y))

    def certify(self,S,allvalid,g):
        g=F(g);assert 0<=g<1
        assert all(0<=y<self.A for y in S)
        a=self.best_excluding(())
        if not S:return a,'no-atom'
        if S=={a}:return a,'base-agrees'
        W,G=g.numerator,g.denominator;D=self.D
        if allvalid and len(S)==1:
            b=next(iter(S));z=self.best_excluding(S)
            cand={b} if z is None else {b,z}
            return max(cand,key=lambda y:((G-W)*self.N(y)+D*(W if y==b else 0),-y)),'singleton-valid'
        lo=W if allvalid else 0;hi=W;single=len(S)==1
        cand=set(S);z=self.best_excluding(S)
        if z is not None:cand.add(z)
        # Same common positive denominator GD for all interval comparisons.
        L={};U={}
        for y in cand:
            N=self.N(y)
            if y in S:
                L[y]=G*N+(D-N)*lo if single else (G-hi)*N
                U[y]=G*N+(D-N)*hi
            else:L[y]=(G-hi)*N;U[y]=(G-lo)*N
        w=max(cand,key=lambda y:(L[y],-y))
        if all(y==w or L[w]>U[y] or (L[w]==U[y] and w<y) for y in cand):return w,'interval-rank'
        return None,'fallback'

def compile_rows(A,root,contexts):
    # Semantics q0=(2c0+1)/(2n0+A), qi=(ci+zi*qprev)/(ni+zi).
    n0,_,c0=root;assert n0>=0 and sum(c0.values())==n0
    assert all(0<=y<A and c>=0 for y,c in c0.items())
    D=2*n0+A;terms=[]
    for n,z,c in contexts:
        assert n>=0 and z>=1 and sum(c.values())==n
        assert all(0<=y<A and k>=0 for y,k in c.items())
        terms.append((D,z,c));D*=n+z
    suffix=1;delta=defaultdict(int)
    for prev,z,c in reversed(terms):
        coeff=prev*suffix
        for y,k in c.items():
            if k:delta[y]+=coeff*k
        suffix*=z
    for y,k in c0.items():
        if k:delta[y]+=2*suffix*k
    assert suffix*A+sum(delta.values())==D
    order=tuple(sorted(delta,key=lambda y:(-delta[y],y)))
    return NativeBase(A,D,suffix,dict(delta),order)

def compileroot(B,order,d,p):
    rows=[]
    for m in range(1,min(order,p)+1):
        x=B.get((m,int.from_bytes(d[p-m:p],'big')))
        if x:rows.append(x)
    return compile_rows(256,B[0,0],rows)

def run(D,changed):
    B,order=Root.unpackbase(open('gsm_base.bin','rb').read());ops={i:C.Operator(lambda xs,i=i:Root.apply(Root.OPS[i],*xs)) for i in range(len(Root.OPS))}
    raw=[];pos={}
    for _,rec in changed.items():
        for di,p,rank,g,old,x,ids in rec:
            k=(min(order,p),D[di][max(0,p-order):p]);pos.setdefault(k,(di,p));raw.append(((x,ids),k,F(g)))
    t=time.perf_counter();qs={k:compileroot(B,order,D[di],p) for k,(di,p) in pos.items()};native_base=time.perf_counter()-t
    t=time.perf_counter();vs={k:Defer.base_vector(B,order,D[di],p) for k,(di,p) in pos.items()};frac_base=time.perf_counter()-t
    # Full vector equality once per causal context; excluded from both timings.
    t=time.perf_counter();assert all(all(q.q(y)==v[y] for y in range(256)) for k,q in qs.items() for v in [vs[k]])
    base_check=time.perf_counter()-t
    # Strong full semantic comparator also shared between readout variants.
    arena=C.SemanticArena(ops);full={}
    t=time.perf_counter()
    for key,k,g in raw:
        if key not in full:full[key]=Defer.full_first(arena,ops,key)[0]
    sem=time.perf_counter()-t
    t=time.perf_counter();truth=[Defer.first_exact(vs[k],full[e],g) for e,k,g in raw];frac_greedy=time.perf_counter()-t
    t=time.perf_counter();got=[qs[k].greedy(full[e],g) for e,k,g in raw];native_greedy=time.perf_counter()-t
    assert got==truth
    # Separate deferred semantic arena; only consumer-specific rank code changes.
    b=C.SemanticArena(ops);ab={};exact={};n=Counter();it=ct=ft=fg=0.;work=0
    for (e,k,g),y in zip(raw,truth):
        if e not in ab:
            t=time.perf_counter();v,w=Defer.interval_chart(*e);ab[e]=Defer.first_support(v);it+=time.perf_counter()-t;work+=w
        t=time.perf_counter();z,why=qs[k].certify(*ab[e],g);ct+=time.perf_counter()-t;n[why]+=1
        if z is None:
            if e not in exact:
                t=time.perf_counter();exact[e]=Defer.full_first(b,ops,e)[0];ft+=time.perf_counter()-t
            t=time.perf_counter();z=qs[k].greedy(exact[e],g);fg+=time.perf_counter()-t
        assert y==z
    return dict(events=len(raw),contexts=len(qs),max_base_den_bits=max(q.D.bit_length() for q in qs.values()),
                max_base_delta_records=max(len(q.delta) for q in qs.values()),
                total_base_delta_records=sum(len(q.delta) for q in qs.values()),
                native_base_s=native_base,fraction_base_s=frac_base,base_check_s=base_check,
                semantic_s=sem,full_tuple_products=arena.work,native_greedy_s=native_greedy,fraction_greedy_s=frac_greedy,
                native_full_total_s=native_base+sem+native_greedy,
                fraction_full_total_s=frac_base+sem+frac_greedy,
                native_interval_s=it,native_certificate_s=ct,fallback_semantic_s=ft,fallback_greedy_s=fg,
                native_deferred_total_s=native_base+it+ct+ft+fg,
                interval_split_ops=work,fallback_tuple_products=b.work,reasons=dict(n),fallback_exprs=len(exact),
                all_context_probabilities_exact_equal=True,all_greedy_exact_equal=True,
                scope='actual TRAIN potential fresh all-tree sites, readout comparison only, no persistent or GPU throughput')
