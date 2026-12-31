"""Fresh structural operation acquisition under actual causal donor priors.

Uses the same complete finite CTR1 or conventional EDT1 candidate family
as MOR1, but a *different* proper contextual donor lane. No gold mapping.
Exact structural no-match screen, actual min fee all-rate raw upper on
matched rows, then nonarbitrary dyadic grouped Jensen lower. Native
normalizer is exact all-use and decoded candidate replay is required.
Finite scalar surrogate priorities, greedy strict source additions;
time/records/deferred alternatives explicitly unresolved.
"""
from pathlib import Path
from collections import defaultdict,Counter
from fractions import Fraction as F
from dataclasses import dataclass
from time import perf_counter
from bisect import bisect_left,bisect_right
import argparse,json,hashlib,resource
from anchored_lexical_operations import Model,Score,Trace
from morphology_raw_prequential import Model as Uniform,Ledger,operation_wire,log_ticks,ceil,root_neighbor,width_caps
from lemma_middle_join import JoinMiner
from reward_transducer_search import uv,Refuse

def geometric_bin(x):
    # Unique exact dyadic decade 2^k <= x < 2^(k+1).
    n,d=x.numerator,x.denominator;k=n.bit_length()-d.bit_length()
    if k>=0:
        if n<d<<k:k-=1
    elif n<<-k<d:k-=1
    U=F(1<<(k+1))if k+1>=0 else F(1,1<<(-k-1))
    return k,U

class SparseTrace(Trace):
    def matched(self,P):
        self.check();N=self.N;l=P.t0+1;r=min(N,P.t1+1)
        if l>=N:return ()
        M=defaultdict(int);K=set(self.by_donor.get(P.l0,()));y0=None
        for i,j in P.output_ids:
            if i==P.l0:y0=j
            for k in self.by_donor.get(i,()):
                if self.match.get((k,j)):M[k,j]+=1
        T=[]
        for(k,j),n in M.items():
            A=self.match[k,j];D=len(self.keys[k]);a=n-int(k in K and j==y0)
            for s,t,k0 in ((l,r,a),(r,N,n)):
                if k0 and s<t:
                    T.extend((i,F(k0,D))for i in A[bisect_left(A,s):bisect_left(A,t)])
        return tuple(sorted(T))
    def exposure(self,P):
        self.check();N=self.N;l=P.t0+1;r=min(N,P.t1+1);E=[]
        if l>=N:return ()
        d=defaultdict(int);K=set(self.by_donor.get(P.l0,()))
        for i in P.available:
            for k in self.by_donor.get(i,()):
                if k in self.reached:d[k]+=1
        for k,n in d.items():
            self.check();D=len(self.keys[k]);a=F(n-(k in K),D);b=F(n,D)
            for s,t in self.runs[k]:
                if a and max(s,l)<min(t,r):E.append((max(s,l),min(t,r),a))
                if b and max(s,r)<t:E.append((max(s,r),t,b))
        E.sort();R=[]
        for s,t,a in E:
            if R and s==R[-1][1]and a==R[-1][2]:R[-1]=(R[-1][0],t,a)
            else:
                if R and s<R[-1][1]:raise AssertionError('disjoint source context runs')
                R.append((s,t,a))
        return tuple(R)

@dataclass(frozen=True)
class Grouped:
    A:tuple # (actual matching event count, directed upper mean N/m)
    M:int
    b:F # M / upper exposure moment
    bits:int
    def H(self,x):
        b=self.b;c=self.M-sum(j for j,a in self.A)
        return sum((j*(b-a)+j*(b-a)**2/(x+a)for j,a in self.A),F(0))-c*(x+b)
    def bound(self,l,h):
        B=1<<self.bits
        return F(sum(j*log_ticks(1+h/a,self.bits)[1]for j,a in self.A)-self.M*log_ticks(1+l/self.b,self.bits)[0],B)
    def lower(self,x):
        B=1<<self.bits
        return F(sum(j*log_ticks(1+x/a,self.bits)[0]for j,a in self.A)-self.M*log_ticks(1+x/self.b,self.bits)[1],B)

class FreshScore(Score):
    def minimum(self,w):
        return 8*(len(Model(self.M.base,self.M.mode,self.M.anchor+((w,F(1)),)).wire())-len(self.M.wire()))
    def update(self,rows,r):
        super().update(rows,r);self._norms=None
    def norms(self):
        if getattr(self,'_norms',None)is not None:return self._norms
        D=sorted(self.events);Z=[];z=F(1)
        for t in D:z+=self.events[t];Z.append(z)
        self._norms=(D,Z);return self._norms
    def match_upper(self,T,w):
        D,Z=self.norms();B=1<<self.bits;u=0;fee=self.minimum(w)
        # Proper mixture ratio at match <= max(1, q_native/q_old)
        # <= max(1,Z/N) as q_native<=1. Nonmatches cannot help.
        for j,(t,m) in enumerate(T):
            if j%256==0:self.T.check()
            q=Z[bisect_right(D,t)-1]/self.num(t)
            if q>1:u+=log_ticks(q,self.bits)[1]
        return F(u,B)-fee
    def grouped(self,w,rows):
        E,T=rows;D=self.debit(E);J=len(T);M=sum(n for a,n in D);B=1<<self.bits
        if not J or J>M:return None
        V=sum(n*ceil(a.numerator*B,a.denominator)for a,n in D);C={}
        for t,m in T:
            x=self.num(t)/m;k,U=geometric_bin(x);j,v=C.get(k,(0,0));q=x/U;C[k]=(j+1,v+ceil(q.numerator*B,q.denominator))
        A=[]
        for k,(j,v)in sorted(C.items()):
            U=F(1<<(k+1))if k+1>=0 else F(1,1<<(-k-1));A.append((j,U*F(v,B*j)))
        G=Grouped(tuple(A),M,F(M*B,V),self.bits)
        if G.H(F(0))<=0:return None
        cap=(1<<64)-1;caps=width_caps();f0=self.minimum(w);l=F(0);h=F(1)
        # Continuous peak lies in bracket by exact monotone H.
        while h<cap and G.H(h)>0:self.T.check();l=h;h=min(F(cap),2*h)
        if G.H(h)>=0:l=h
        best=None;seen=set();B0=1<<self.bits
        for _,d,n in sorted((i+j,d,n)for i,d in enumerate(caps)for j,n in enumerate(caps)):
            self.T.check();nominal=f0+8*(len(uv(d))+len(uv(n))-2)
            if G.bound(l,h)<=nominal+max(F(0),best[0]if best else F(0)):continue
            sep=F(1,d*d+1)
            while h-l>=sep:
                self.T.check();x=(l+h)/2;s=G.H(x)
                if not s:l=h=x;break
                if s>0:l=x
                else:h=x
            if G.bound(l,h)<=nominal+max(F(0),best[0]if best else F(0)):continue
            Q={F(1,d),F(n)}
            for x in(l,h):
                if x>0:Q.update(root_neighbor(x,d,n))
            for q in Q:
                if q in seen or q<=0 or q.denominator>d or q.numerator>n:continue
                seen.add(q);fee=f0+8*(len(uv(q.denominator))+len(uv(q.numerator))-2);v=G.lower(q)-fee
                if v>0 and(best is None or v>best[0]):best=(v,q,fee,D)
            # A certified positive concrete paid offer already available.
            # Exact raw replay is the decision-changing next action, not
            # polishing finer denominator tiers. Remaining menu unresolved.
            if best:return best
        return best

def fit(a):
    t=perf_counter();end=t+a.seconds;rp=Path(a.tokens).read_bytes();source_sha=hashlib.sha256(rp).hexdigest();tokens=rp.splitlines();del rp;rp=Path(a.train_lemmas).read_bytes();lemma_sha=hashlib.sha256(rp).hexdigest();lemmas=rp.splitlines();del rp
    cp=Path(a.inc).read_bytes()if a.inc else b'';old=Uniform.read(cp);Path(a.out+'.bin').write_bytes(cp)
    B=Ledger(tokens,lemmas);del tokens,lemmas
    T=SparseTrace(B,old,a.prior,end);S=FreshScore(B,T,Model(old,a.prior));counts=Counter();accepted=[]
    mx=max(map(len,B.L));my=max(map(len,B.W))
    if a.family=='ctr':
        cap=a.template_cap if a.template_cap is not None else 10+mx+my+2*(len(uv(mx))-1)+2*(1+len(uv(my)))
        M=JoinMiner(B.L,B.W,B.counts,cap,a.work,a.records,max(0,end-perf_counter()));it=M.offer(a.index_route)
    else:
        from edit_tree_candidates import Miner
        k=min(mx,my);cap=a.template_cap if a.template_cap is not None else 4+mx+my+k*(1+2*len(uv(mx)))+(k+1)*(1+len(uv(mx))+len(uv(my)))
        M=Miner(B.L,B.W,B.counts,cap,a.work,a.records,max(0,end-perf_counter()));it=M.offer()
    gen=sel=replay=0.;state='running';next_report=1;used=set()
    def save(status):
        z=S.M.wire();Path(a.out+'.bin').write_bytes(z)
        R=dict(status=status,scope='fresh candidate roots under actual frozen causal prior; exact source whole normalized score, finite surrogate offers, no gold/heldout, no global optimum',prior=a.prior,family=a.family,source_sha=source_sha,lemma_sha=lemma_sha,source_tokens=B.N,lemmas=B.n,observed_keys=len(T.reached),base_bytes=len(cp),cp_bytes=len(z),cp_sha=hashlib.sha256(z).hexdigest(),raw_increment_lo=float(S.lo),raw_increment_hi=float(S.hi),paid_increment_lo=float(S.lo-8*(len(z)-len(cp))),new_roots=len(set(S.M.roots())-set(old.entries[i][0]for i in range(len(old.entries)))),accepted=accepted,counts=dict(counts),generation_seconds=gen,selection_seconds=sel,replay_seconds=replay,generator=getattr(M,'status',{}),generator_work=M.C.work,seconds=perf_counter()-t,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        Path(a.out+'.json').write_text(json.dumps(R,indent=2,default=str));return R
    save('running')
    try:
        while True:
            t0=perf_counter()
            try:C=next(it)
            except StopIteration:gen+=perf_counter()-t0;state='exhausted or generator resource partial';break
            gen+=perf_counter()-t0
            T.check();counts['candidates']+=1
            if counts['candidates']>=next_report:
                print(json.dumps(dict(candidates=counts['candidates'],generator_work=M.C.work,gen_s=gen,sel_s=sel,replay_s=replay,counts=dict(counts),elapsed=perf_counter()-t)),flush=True);next_report*=2
            t0=perf_counter();w=operation_wire(C.template)
            if w in used:continue
            P=T.profile(w,C);R=T.matched(P)
            if not R:counts['exact_no_match']+=1;sel+=perf_counter()-t0;continue
            if S.match_upper(R,w)<=0:counts['exact_raw_upper_no_paid']+=1;sel+=perf_counter()-t0;continue
            E=T.exposure(P);row=(E,R)
            if len(E)+len(R)>a.records:counts['profile_refused']+=1;sel+=perf_counter()-t0;continue
            A=S.grouped(w,row);sel+=perf_counter()-t0
            if A is None:counts['grouped_surrogate_deferred']+=1;continue
            counts['finite_offered']+=1;t0=perf_counter()
            # Recompile actual decoded pure op only for shortlisted rate;
            # no trusted source candidate profile substitution at acceptance.
            P2=T.profile(w);row2=(T.exposure(P2),T.matched(P2))
            if row2!=row:raise AssertionError('candidate vs decoded all-use profile')
            V=S.accept(w,row2,A);replay+=perf_counter()-t0
            if V is None:counts['exact_replay_nonpaid']+=1;continue
            used.add(w);accepted.append(V);save('strict actual source improvement; further menu unresolved');print(json.dumps(dict(accepted=len(accepted),paid=float(S.lo-8*(len(S.M.wire())-len(cp))))),flush=True)
    except Refuse as ex:state='resource partial: '+str(ex)
    return save(state)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tokens',required=True);p.add_argument('--train-lemmas',required=True);p.add_argument('--inc');p.add_argument('--out',required=True);p.add_argument('--seconds',type=float,required=True);p.add_argument('--work',type=int,required=True);p.add_argument('--records',type=int,required=True);p.add_argument('--prior',type=int,choices=(0,1,2),required=True);p.add_argument('--family',choices=('ctr','edit'),default='ctr');p.add_argument('--template-cap',type=int);p.add_argument('--index-route',choices=('auto','join','stream','store'),default='auto');a=p.parse_args();print(json.dumps(fit(a),default=str),flush=True)
