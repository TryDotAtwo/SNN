"""Exact all-use raw score of a learned signed class instrument over
one immutable causal base. Candidate grouping and operation/gate edits
are actual complete raw likelihood changes, not target-labelled states."""
from fractions import Fraction as F
from collections import Counter,defaultdict
from bisect import bisect_left
from time import perf_counter
import pretrain_native_signed_cone_20261231 as C
import pretrain_native_class_instrument_20261231 as H
import pretrain_native_class_wire_20261231 as W
import pretrain_native_class_integer_20261231 as I
import pretrain_native_record_key_exact_20261231 as A

class MassBank:
    """Generic exact base class mass ABI. mass(doc,t,mask) must be the
    sum of the immutable causal base at that pre-observation prefix.
    Base scores across all heads share same raw probabilities, cancel.
    No per-position native dependence or future target information."""
    def __init__(self,alphabet,docs,mass,*,cache_records=None):
        self.A=tuple(alphabet);self.at={b:i for i,b in enumerate(self.A)};self.docs=tuple(d if isinstance(d,(bytes,tuple)) or getattr(d,'raw',None) is not None and isinstance(d.raw,bytes) else tuple(d) for d in docs);self.massfn=mass;self.cap=cache_records
        if len(self.at)!=len(self.A) or any(b not in self.at for d in self.docs for b in d):raise ValueError('declared raw alphabet')
        if cache_records is not None and (type(cache_records)is not int or cache_records<0):raise ValueError('cache cap')
        self.cache={};self.requests=0;self.hits=0;self.calls=0;self.seconds=0
    def get(self,d,t,mask):
        self.requests+=1;k=d,t,mask
        if k in self.cache:self.hits+=1;return self.cache[k]
        s=perf_counter();v=C.f(self.massfn(*k));self.seconds+=perf_counter()-s;self.calls+=1
        if not 0<v<=1:raise ValueError('positive base observed-class mass required for relative likelihood')
        if self.cap is None or len(self.cache)<self.cap:self.cache[k]=v
        return v
    def describe(self,m):
        if m.A!=self.A:raise ValueError('common raw alphabet')
        out=[];bounds=tuple(m.mass_bounds(a) for a in range(m.nclass))
        for d,w in enumerate(self.docs):
            D=[]
            for t,b in enumerate(w):
                a=m.classof(b);mask=m.masks[a];g=m.gate.value(w[max(0,t-m.gate.maxlen):t]);q=self.get(d,t,mask) if g and m.K[a] else F(1)
                # Ignore inactive operator part for safe direct reuse.
                sig=(mask,q,g,m.k[a],m.r[a] if g<1 else None) if g and m.K[a] else ('base_scaled',g,m.r[a] if g<1 else None)
                D.append((a,q,g,sig,bounds[a][1]))
            out.append(tuple(D))
        return tuple(out)
    def report(self):
        return dict(raw_observations=sum(map(len,self.docs)),base_mass_requests=self.requests,cache_hits=self.hits,base_mass_calls=self.calls,
            cached_class_prefix_records=len(self.cache),base_mass_seconds=self.seconds)

def row_mass(rows):
    """Fallback for exact full categorical base tape. No hidden prefix
    assumption; rows supplied from causal scorer before actual byte."""
    def get(d,t,mask):
        q=rows[d][t];z=F(0)
        while mask:
            b=mask&-mask;z+=C.f(q[b.bit_length()-1]);mask-=b
        return z
    return get

def product_compare(factors,bits,*,max_precision=None,max_exact_bits=None):
    """Compare Π f^n against 2^bits using prior verified directed
    dyadic interval arithmetic, exact integer fallback if admitted.
    Positive ratio factors, nonnegative integer multiplicities."""
    t=perf_counter();R=Counter({C.f(v):n for v,n in factors.items() if n and v!=1})
    if any(n<0 or type(n)is not int or v<0 for v,n in R.items()) or type(bits)is not int:raise ValueError('positive product')
    if 0 in R:return dict(decision=-1,method='zero',seconds=perf_counter()-t)
    n=sum(R.values());bnum=sum(v.numerator.bit_length()*q for v,q in R.items())+max(0,-bits);bden=sum(v.denominator.bit_length()*q for v,q in R.items())+max(0,bits)
    # Conservative relative rounding start: O(n) positive operations,
    # represent in enough bits that factor-count-scale roundoff small.
    # Actual strict endpoint signs decide; start precision not proof.
    p=max(3,(8*(2*n+1)).bit_length());tries=[]
    if max_precision is not None:
        if type(max_precision)is not int or max_precision<3:raise ValueError('precision cap')
        p=min(p,max_precision)
    while True:
        B=A.Arithmetic(p);z=B.one
        for v,q in R.items():z=B.mul(z,B.power(B.point(v),q))
        z=B.shift(z,-bits);c=B.compare(z,B.one);tries.append(p)
        if c is not None:return dict(decision=c,method='directed',precisions=tries,integer_product_bit_upper=(bnum,bden),seconds=perf_counter()-t)
        # Exact fallback when bit budget admits actual full products.
        if max_exact_bits is None or bnum+bden<=max_exact_bits:
            u=[v.numerator**q for v,q in R.items()];v=[x.denominator**q for x,q in R.items()]
            def merge(a):
                while len(a)>1:a=[a[i]*a[i+1] if i+1<len(a) else a[i] for i in range(0,len(a),2)]
                return a[0] if a else 1
            a,b=merge(u),merge(v)
            if bits>=0:b<<=bits
            else:a<<=-bits
            return dict(decision=(a>b)-(a<b),method='exact',precisions=tries,integer_product_bit_upper=(bnum,bden),
                actual_product_bits=(a.bit_length(),b.bit_length()),seconds=perf_counter()-t)
        if max_precision is None or p==max_precision:return dict(decision=None,method='unresolved',precisions=tries,integer_product_bit_upper=(bnum,bden),seconds=perf_counter()-t)
        p=min(max_precision,2*p)

def wire(m):
    # True OFF arm: no native head code or inference state required.
    return b'' if not m.gate.default and not any(g for w,g in m.gate.rows) else W.pack(m)

class Replay:
    """Incumbent full observed causal replay, exact score factors
    and comparable native-state snapshots before each observed byte."""
    def __init__(self,bank,m,*,max_state_records=None,max_state_bits=None):
        t=perf_counter();self.bank=bank;self.M=m;self.desc=bank.describe(m);self.states=[];self.ratios=[];self.storage_bits=0;self.records=0;self.wire=wire(m);self.engine=I.Engine(m)
        for d,V in enumerate(self.desc):
            s=m.state0;S=[s];R=[]
            for a,q,g,_,ub in V:
                p,z=self.engine.step(s,a,q,g)
                if not p:raise ValueError('positive incumbent observed law required; base-off available')
                s=z;S.append(s);R.append(p/q)
            for z in S:
                self.records+=1;self.storage_bits+=8*len(z) if isinstance(z,bytes) else sum(abs(x).bit_length()+int(x<0) for x in z)
                if max_state_records is not None and self.records>max_state_records or max_state_bits is not None and self.storage_bits>max_state_bits:raise C.Limit('incumbent state tape cap')
            self.states.append(tuple(S));self.ratios.append(tuple(R))
        self.seconds=perf_counter()-t
    def upper(self,m,D=None,**kw):
        D=self.bank.describe(m) if D is None else D;F0=Counter()
        for d,V in enumerate(D):
            for t,(a,q,g,s,ub) in enumerate(V):
                mx=(g*ub+(1-g)*q)/q
                F0[mx/self.ratios[d][t]]+=1
        bits=8*(len(wire(m))-len(self.wire));z=product_compare(F0,bits,**kw)
        return z
    def edit(self,m,*,prune=True,max_visits=None,max_precision=None,max_exact_bits=None):
        t=perf_counter();D=self.bank.describe(m);w=wire(m);bits=8*(len(w)-len(self.wire));kw=dict(max_precision=max_precision,max_exact_bits=max_exact_bits)
        bound=self.upper(m,D,**kw) if prune else None
        if bound is not None and bound['decision'] is not None and bound['decision']<=0:
            return dict(complete=True,strict_gain=False,pruned=True,upper=bound,wire_bytes=len(w),delta_bits=bits,seconds=perf_counter()-t)
        same=m.signature()==self.M.signature();F0=Counter();visits=seeds=skipped=reconv=0;engine=I.Engine(m)
        for d,V in enumerate(D):
            O=self.desc[d];Q=self.states[d];R=self.ratios[d];n=len(V);i=0;s=m.state0
            J=tuple(j for j in range(n) if not same or V[j][3]!=O[j][3]);seeds+=len(J)
            while i<n:
                if same and s==Q[i]:
                    k=bisect_left(J,i);j=J[k] if k<len(J) else n
                    if j>i:skipped+=j-i;i=j;s=Q[i]
                    if i==n:break
                if max_visits is not None and visits>=max_visits:return dict(complete=False,pruned=False,reason='candidate replay cap',visited=visits,seeds=seeds,skipped=skipped,seconds=perf_counter()-t,upper=bound)
                a,q,g,_,ub=V[i];p,z=engine.step(s,a,q,g);visits+=1
                if not p:return dict(complete=True,strict_gain=False,zero=True,visited=visits,seeds=seeds,skipped=skipped,wire_bytes=len(w),delta_bits=bits,seconds=perf_counter()-t)
                v=p/q/R[i]
                if v!=1:F0[v]+=1
                s=z;i+=1
                if same and s==Q[i]:reconv+=1
        z=product_compare(F0,bits,**kw)
        return dict(complete=z['decision'] is not None,strict_gain=None if z['decision'] is None else z['decision']>0,
            pruned=False,upper=bound,comparison=z,ratio_factors=F0,visited=visits,seeds=seeds,skipped=skipped,reconvergence=reconv,
            wire_bytes=len(w),delta_bits=bits,engine=engine.report(),seconds=perf_counter()-t)
    def report(self):return dict(wire_bytes=len(self.wire),native_state_tape_records=self.records,native_state_payload_bits=self.storage_bits,engine=self.engine.report(),seconds=self.seconds)

def best_edit(replay,candidates,*,max_candidates=None,**kw):
    """Finite arbitrary certified joint model menu. Unknown candidates
    cannot be called rejected or global winner. Strict accepted edit
    against incumbent exact score; no proposal-family limitation."""
    t=perf_counter();best=None;run=[];unknown=0;count=0
    for m in candidates:
        if max_candidates is not None and count>=max_candidates:return dict(best=best,complete_menu=False,unknown=unknown,considered=count,results=run,seconds=perf_counter()-t)
        count+=1;z=replay.edit(m,**kw);run.append(z)
        if not z['complete']:unknown+=1;continue
        if not z.get('strict_gain'):continue
        if best is None:best=(m,z);continue
        _,p=best;F0=Counter(z['ratio_factors'])
        for v,n in p['ratio_factors'].items():F0[1/v]+=n
        q=product_compare(F0,z['delta_bits']-p['delta_bits'],max_precision=kw.get('max_precision'),max_exact_bits=kw.get('max_exact_bits'))
        if q['decision'] is None:unknown+=1
        elif q['decision']>0:best=(m,z)
    return dict(best=best,complete_menu=not unknown,unknown=unknown,considered=count,results=run,seconds=perf_counter()-t)
