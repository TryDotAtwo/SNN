"""Exact all-use tied operator edits on observed prefix/STOP cylinders.
No positivity inferred from training scores; each candidate separately
certified. Projective scalar changes bypass state replay entirely."""
from dataclasses import dataclass
from collections import Counter,defaultdict
from heapq import heappush,heappop
from fractions import Fraction as F
from time import perf_counter
import pretrain_native_signed_cone_20261231 as C

@dataclass(frozen=True)
class Event:
    word:tuple
    complete:bool=True
    count:int=1
    gate:F=F(1)
    base:F=F(0)
    def __post_init__(self):
        object.__setattr__(self,'word',tuple(self.word));g=C.f(self.gate);b=C.f(self.base)
        if type(self.complete)is not bool or type(self.count)is not int or self.count<=0 or not 0<=g<=1 or not 0<=b<=1 or g<1 and b<=0:raise ValueError('observed cylinder')
        object.__setattr__(self,'gate',g);object.__setattr__(self,'base',b)
    def mix(self,p):return (1-self.gate)*self.base+self.gate*p

def proportional(A,B):
    # B=sA, s>=0; both zero uses scale1, support birth falls back.
    i=next(((i,j) for i,r in enumerate(A) for j,x in enumerate(r) if x),None)
    if i is None:return F(1) if A==B else None
    k,j=i;s=B[k][j]/A[k][j]
    return s if s>=0 and C.mscale(A,s)==B else None

class Bank:
    """One fixed bank of independent observed episodes/cylinders.
    Optional common B mixture (caller certifies same proper fixed base).
    Exact positive old factors required for finite likelihood ratios.
    """
    def __init__(self,M,cert,events,*,max_nodes=None):
        t=perf_counter()
        if cert.M is not M or not cert.ok:raise ValueError('certified incumbent')
        self.M=M;self.cert=cert;self.events=tuple(events);self.parent=[None];self.symbol=[None];self.children=[{}];self.X=[M.alpha];self.occ=defaultdict(list);self.ops=0;self.cyl=[];self.hist=[];self.old=[]
        for e in self.events:
            p=0
            for a in e.word:
                if a not in M.at:raise ValueError('declared symbol')
                if a not in self.children[p]:
                    if max_nodes is not None and len(self.X)>=max_nodes:raise C.Limit('trie node cap')
                    j=len(self.X);self.children[p][a]=j;self.parent.append(p);self.symbol.append(a);self.children.append({});self.occ[a].append(j)
                    self.X.append(C.rm(self.X[p],M.T[M.at[a]]));self.ops+=2*M.C.d*M.C.d
                p=self.children[p][a]
            self.cyl.append(p);self.hist.append(dict(Counter(e.word)))
            y=e.mix(C.dot(self.X[p],M.stop) if e.complete else self.X[p][0])
            if not y>0:raise ValueError('old cylinder mass must be positive or use declared base')
            self.old.append(y)
        self.seconds=perf_counter()-t
    def edit(self,M,cert,*,old_wire,new_wire,max_state_visits=None):
        t=perf_counter()
        if cert.M is not M or not cert.ok:raise ValueError('candidate not certified')
        if M.A!=self.M.A or M.alpha!=self.M.alpha or M.C.d!=self.M.C.d:raise ValueError('same alphabet/chart/initial for incremental scorer')
        if any(type(x)is not int or x<0 for x in (old_wire,new_wire)) or max_state_visits is not None and (type(max_state_visits)is not int or max_state_visits<0):raise ValueError('price/visit caps')
        changes=tuple(a for a,x,y in zip(M.A,self.M.T,M.T) if x!=y);s={a:proportional(self.M.T[M.at[a]],M.T[M.at[a]]) for a in changes};scalar=all(x is not None for x in s.values())
        changed={};ops=visits=seeds=0
        if not scalar:
            Q=[];pending=set()
            def push(i):
                if i not in pending:pending.add(i);heappush(Q,i)
            for a in changes:
                for i in self.occ[a]:push(i);seeds+=1
            while Q:
                if max_state_visits is not None and visits>=max_state_visits:return dict(complete=False,backend='sparse_prefix_cone',reason='state visit cap',visits=visits,seeds=seeds,seconds=perf_counter()-t)
                i=heappop(Q);pending.remove(i);p=self.parent[i];a=self.symbol[i];x=changed.get(p,self.X[p]);v=C.rm(x,M.T[M.at[a]]);visits+=1;ops+=2*M.C.d*M.C.d
                if v!=self.X[i]:
                    changed[i]=v
                    for j in self.children[i].values():push(j)
        vals=[];ratio=F(1);power_terms=0;event_reads=0
        for k,(e,p) in enumerate(zip(self.events,self.cyl)):
            x=self.X[p] if scalar else changed.get(p,self.X[p]);v=C.dot(x,M.stop) if e.complete else x[0]
            if e.complete:event_reads+=1
            if scalar:
                for a,q in s.items():
                    m=self.hist[k].get(a,0)
                    if m:v*=q**m;power_terms+=1
            v=e.mix(v)
            if not 0<=v<=1:raise ArithmeticError('certified cylinder mass')
            vals.append(v);ratio*= (v/self.old[k])**e.count
        bits=8*(new_wire-old_wire);tariff=F(2)**bits;net=ratio/tariff
        return dict(complete=True,backend='projective_scalars' if scalar else 'sparse_prefix_cone',changed_symbols=changes,
            direct_occurrence_seeds=seeds,visited_states=visits,changed_state_records=len(changed),named_matrix_scalar_ops=ops,
            scalar_power_terms=power_terms,complete_event_reads=event_reads,likelihood_ratio=ratio,delta_wire_bits=bits,priced_ratio=net,
            strict_gain=net>1,values=tuple(vals),seconds=perf_counter()-t)
    def report(self):
        return dict(trie_nodes=len(self.X),episodes=len(self.events),base_named_matrix_scalar_ops=self.ops,
            stored_state_numeric_bits=sum(v.numerator.bit_length()+v.denominator.bit_length()+int(v<0) for x in self.X for v in x),
            symbol_incidence_records=sum(map(len,self.occ.values())),event_histogram_records=sum(map(len,self.hist)),seconds=self.seconds)
