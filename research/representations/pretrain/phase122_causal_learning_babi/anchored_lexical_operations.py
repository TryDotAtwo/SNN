"""MOA1: pure learned operation library with causal donor-prior lanes.

Frozen MOR1 base roots define optional public inverse anchor map: for a raw
word, all supplied source values that equal it literally OR map to it under
a frozen base operation. No gold donor assignment inferred. Commit this
finite set only AFTER observing the word; current donor distribution is
uniform on last observed nonempty set. ID-only is separate actual mode. Mode2 preserves every literal identity
context, using inverse provider only on nonliteral words; mode1 unions
all compatible aliases including identity.
New operations/rates do NOT alter provider map. Shared proper normalized
uniform+anchored arms, distinct-input activation from strictly prior raw
compatibility. Positive lexical reserve, no latent frame assumption.

All-use exact directed sparse score, actual physical code, finite surrogate
rate offers. Scope: declared source inventory and frozen prior provider,
pure word functions, independent public raw update. Not arbitrary hidden
state or a proof of semantic transfer.
"""
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict,Counter
from bisect import bisect_left,bisect_right
from time import perf_counter
from dataclasses import dataclass
import argparse,json,hashlib,resource
from morphology_raw_prequential import (Model as Uniform,Ledger as Base,decode_operation,output,
    operation_wire,log_ticks,root_neighbor,width_caps,ceil)
from reward_transducer_search import uv,blob,Reader,Refuse

class Model:
    def __init__(self,base,mode=0,anchor=()):
        self.base=base;self.mode=int(mode);self.anchor=tuple(sorted((bytes(w),F(r))for w,r in anchor))
        if self.mode not in (0,1,2)or len({w for w,r in self.anchor})!=len(self.anchor)or any(r<=0 for w,r in self.anchor):raise ValueError('anchor model')
    def wire(self):
        old=self.base.wire()
        if not self.anchor:return old
        I={w:i+1 for i,(w,r)in enumerate(self.base.entries)}
        return b'MOA1'+blob(old)+uv(self.mode)+uv(len(self.anchor))+b''.join(uv(I.get(w,0))+(b''if w in I else blob(w))+uv(r.numerator)+uv(r.denominator)for w,r in self.anchor)
    @classmethod
    def read(cls,z):
        if not z.startswith(b'MOA1'):return cls(Uniform.read(z))
        R=Reader(z);R.raw(4);B=Uniform.read(R.word());m=R.uint();A=[]
        for _ in range(R.uint()):
            j=R.uint()
            if j>len(B.entries):raise ValueError('root ref')
            w=B.entries[j-1][0]if j else R.word();decode_operation(w);A.append((w,F(R.uint(),R.uint())))
        Q=cls(B,m,A)
        if R.i!=len(R.b)or Q.wire()!=z:raise ValueError('canonical MOA')
        return Q
    def roots(self):return tuple(sorted({w for w,r in self.base.entries+self.anchor}))
    def forms(self,x):
        return tuple(sorted({x}|{y for w in self.roots()if(y:=output(decode_operation(w),x))}))

def prior_map(base,lemmas,mode):
    D=defaultdict(set)
    for i,x in enumerate(lemmas):D[x].add(i)
    if mode in (1,2):
        L=set(lemmas)
        for w,r in base.entries:
            T=decode_operation(w)
            for i,x in enumerate(lemmas):
                if (y:=output(T,x)) and (mode!=2 or y not in L):D[y].add(i)
    return {y:tuple(sorted(S))for y,S in D.items()}

class Online:
    """Independent exact causal next-token replay. Called before observe."""
    def __init__(self,M,lemmas):
        self.M=M;self.L=tuple(lemmas);self.prior=prior_map(M.base,self.L,M.mode);self.c=();self.n=Counter();self.t=0
        self.out={w:tuple(output(T,x)for x in self.L)for w in M.roots()for T in(decode_operation(w),)};self.hit={w:set()for w in self.out}
    def row(self,w):
        s=self.hit[w];Y=self.out[w]
        return ()if not s else tuple(i for i,y in enumerate(Y)if y and(len(s)>=2 or i not in s))
    def mass(self,y):
        d=(1<<(8*len(y)+2*(len(y).bit_length()-1)+1));b=F(self.n[y]*d+1,(self.t+1)*d);z=F(1)
        for C,D in ((self.M.base.entries,tuple(range(len(self.L)))),(self.M.anchor,self.c)):
            if not D:continue
            for w,r in C:
                I=set(self.row(w));J=tuple(i for i in D if i in I)
                z+=r*F(len(J),len(D));b+=r*F(sum(self.out[w][i]==y for i in J),len(D))
        return b/z
    def observe(self,y):
        for w,A in self.out.items():
            if len(self.hit[w])<2:self.hit[w].update(i for i,a in enumerate(A)if a==y)
        self.c=self.prior.get(y,self.c);self.n[y]+=1;self.t+=1

@dataclass(frozen=True)
class Profile:
    wire:bytes
    available:tuple
    output_ids:tuple # (lemma, observed word type), not true morphology labels
    t0:int
    t1:int
    l0:int

class Trace:
    def __init__(self,B,base,mode,deadline=None):
        self.B=B;self.N=B.N;self.L=B.n;self.deadline=deadline;self.mode=mode;self.base=base;self.P=prior_map(base,B.L,mode)
        C=tuple(sorted(set(self.P.values())));J={s:i for i,s in enumerate(C)}
        self.keys=C;self.by_donor=defaultdict(list)
        for k,S in enumerate(C):
            for i in S:self.by_donor[i].append(k)
        self.runs=defaultdict(list);self.match=defaultdict(list);cur=-1;start=0
        for t,x in enumerate(B.tokens):
            if t%4096==0:self.check()
            if cur>=0:self.match[cur,int(B.words[t])].append(t)
            k=J.get(self.P.get(x,()),-1)
            if k>=0 and k!=cur:
                if cur>=0 and start<t+1:self.runs[cur].append((start,t+1))
                cur=k;start=t+1
        if cur>=0 and start<self.N:self.runs[cur].append((start,self.N))
        # Only reached keys participate in source execution.
        self.reached=frozenset(self.runs)
    def check(self):
        if self.deadline is not None and perf_counter()>=self.deadline:raise Refuse('anchor deadline')
    def profile(self,w,C=None):
        if C is None:
            T=decode_operation(w);A=[];O=[]
            for i,x in enumerate(self.B.L):
                if i%256==0:self.check()
                if y:=output(T,x):
                    A.append(i)
                    j=self.B.id.get(y)
                    if j is not None:O.append((i,j))
        else:A=tuple(C.available);O=tuple(C.support)
        F0=sorted((self.B.first[j],i)for i,j in O)
        t0,l0=F0[0]if F0 else(self.N,-1)
        t1=F0[1][0]if len(F0)>=2 else self.N
        return Profile(w,tuple(A),tuple(O),t0,t1,l0)
    def rows(self,P,anchor):
        """Exact exposures (disjoint [l,r), mass) and matching row mass."""
        self.check();N=self.N;l=P.t0+1;r=min(N,P.t1+1);E=[];T=[]
        if l>=N:return (),()
        if not anchor:
            if l<r and len(P.available)>1:E.append((l,r,F(len(P.available)-1,self.L)))
            if r<N:E.append((r,N,F(len(P.available),self.L)))
            M=Counter(j for i,j in P.output_ids);m0=Counter(j for i,j in P.output_ids if i!=P.l0)
            for w,n in M.items():
                A=self.B.pos[w]
                for a,b,k in ((l,r,m0[w]),(r,N,n)):
                    if k and a<b:
                        lo=int(A.searchsorted(a));hi=int(A.searchsorted(b))
                        T.extend((int(t),F(k,self.L))for t in A[lo:hi])
            return tuple(E),tuple(sorted(T))
        # Sparse incidence join, exact many-to-many alias support. Cost is
        # actual donor-key incidence, matching postings and eligible runs.
        d=defaultdict(int);m=defaultdict(int);changed=set(self.by_donor.get(P.l0,()))
        for i in P.available:
            for k in self.by_donor.get(i,()):
                if k in self.reached:d[k]+=1
        y0=None
        for i,j in P.output_ids:
            if i==P.l0:y0=j
            for k in self.by_donor.get(i,()):
                if k in self.reached:m[k,j]+=1
        for k,n in d.items():
            self.check();D=len(self.keys[k])
            a=F(n-(k in changed),D);b=F(n,D)
            for s,t in self.runs[k]:
                if a and max(s,l)<min(t,r):E.append((max(s,l),min(t,r),a))
                if b and max(s,r)<t:E.append((max(s,r),t,b))
        for(k,j),n in m.items():
            A=self.match.get((k,j),())
            if not A:continue
            D=len(self.keys[k]);a=n-int(k in changed and j==y0)
            for s,t,k0 in ((l,r,a),(r,N,n)):
                if k0 and s<t:T.extend((i,F(k0,D))for i in A[bisect_left(A,s):bisect_left(A,t)])
        E.sort();R=[]
        for s,t,a in E:
            if R and s==R[-1][1]and a==R[-1][2]:R[-1]=(R[-1][0],t,a)
            else:
                if R and s<R[-1][1]:raise AssertionError('disjoint actual key runs')
                R.append((s,t,a))
        return tuple(R),tuple(sorted(T))

class Score:
    def __init__(self,B,trace,M):
        self.B=B;self.T=trace;self.M=Model(M.base,M.mode);self.bonus={};self.events={0:F(0),B.N:F(0)};self.lo=F(0);self.hi=F(0);self.bits=B.p+8
        for w,r in M.base.entries:self.update(trace.rows(trace.profile(w),0),r)
        for w,r in M.anchor:self.update(trace.rows(trace.profile(w),1),r)
        self.M=M
    def update(self,rows,r):
        E,T=rows
        for l,h,a in E:
            self.events[l]=self.events.get(l,F(0))+r*a;self.events[h]=self.events.get(h,F(0))-r*a
        for t,m in T:self.bonus[t]=self.bonus.get(t,F(0))+r*m
    def num(self,t):return self.B.base(t)+self.bonus.get(t,F(0))
    def debit(self,E):
        # Aggregate equal actual a/Z over intersections of old and new
        # piecewise constant trajectories. No independence relaxation.
        D=sorted(self.events);R=defaultdict(int);j=0;z=F(1)
        for l,h,a in E:
            while j<len(D)and D[j]<=l:z+=self.events[D[j]];j+=1
            p=l
            while p<h:
                q=min(h,D[j]if j<len(D)else h);R[a/z]+=q-p;p=q
                if j<len(D)and p==D[j]:z+=self.events[D[j]];j+=1
        return tuple(R.items())
    def proposal(self,w,rows):
        E,T=rows;J=len(T);D=self.debit(E);M=sum(n for a,n in D)
        if not J or M<J:return None
        B=1<<self.bits
        # Positive directed fixed-point moments; no enormous LCM of corpus
        # token count denominators. Jensen all-use lower, not true raw upper.
        U=sum(ceil(x.numerator*B,x.denominator)for t,m in T for x in(self.num(t)/m,))
        V=sum(n*ceil(a.numerator*B,a.denominator)for a,n in D)
        a=F(U,B*J);b=F(M*B,V)
        if J*b<=M*a:return None
        cap=(1<<64)-1;x=min(F(cap),F(cap)if J==M else(J*b-M*a)/(M-J))
        hi=J*log_ticks(1+x/a,self.bits)[1]-M*log_ticks(1+x/b,self.bits)[0]
        fee=lambda q:8*(len(Model(self.M.base,self.M.mode,self.M.anchor+((w,q),)).wire())-len(self.M.wire()))
        f0=fee(F(1));best=None;seen=set();caps=width_caps()
        for _,d,n in sorted((i+j,d,n)for i,d in enumerate(caps)for j,n in enumerate(caps)):
            self.T.check();f=f0+8*(len(uv(d))+len(uv(n))-2)
            if hi-f*B<=max(0,best[0]if best else 0):continue
            for q in root_neighbor(x,d,n):
                if q in seen or q<=0:continue
                seen.add(q);F0=fee(q);lo=J*log_ticks(1+q/a,self.bits)[0]-M*log_ticks(1+q/b,self.bits)[1]-F0*B
                if lo>0 and(best is None or lo>best[0]):best=(lo,q,F0,D)
        return best
    def raw(self,rows,r,D=None):
        E,T=rows;D=self.debit(E)if D is None else D;B=1<<self.bits;lo=hi=0
        for i,(t,m)in enumerate(T):
            if i%256==0:self.T.check()
            a,b=log_ticks(1+r*m/self.num(t),self.bits);lo+=a;hi+=b
        for a,n in D:
            x,y=log_ticks(1+r*a,self.bits);lo-=n*y;hi-=n*x
        return F(lo,B),F(hi,B)
    def accept(self,w,rows,P):
        _,r,f,D=P;lo,hi=self.raw(rows,r,D)
        if lo<=f:return None
        A=Model(self.M.base,self.M.mode,self.M.anchor+((w,r),))
        if 8*(len(A.wire())-len(self.M.wire()))!=f:raise AssertionError('actual code fee')
        self.update(rows,r);self.M=A;self.lo+=lo;self.hi+=hi
        return dict(rate=str(r),raw_gain_lo=float(lo),raw_gain_hi=float(hi),fee=f,paid_gain_lo=float(lo-f),matched=len(rows[1]),available_events=sum(h-l for l,h,a in rows[0]))

def fit(tokens,lemmas,cp,out,seconds,mode):
    t=perf_counter();end=t+seconds;B=Base(tokens,lemmas);U=Uniform.read(cp);T=Trace(B,U,mode,end);S=Score(B,T,Model(U,mode));A=[];count=Counter()
    def save(status):
        z=S.M.wire();Path(out+'.bin').write_bytes(z);R=dict(status=status,mode=mode,source_tokens=B.N,lemmas=B.n,reachable_prior_keys=len(T.reached),anchor_prior_incidence=sum(len(T.keys[k])for k in T.reached),base_bytes=len(cp),cp_bytes=len(z),cp_sha=hashlib.sha256(z).hexdigest(),source_raw_increment_lo=float(S.lo),source_raw_increment_hi=float(S.hi),source_paid_increment_lo=float(S.lo-8*(len(z)-len(cp))),accepted=A,counts=dict(count),seconds=perf_counter()-t,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='existing operation roots only; prior bank frozen; greedy exact raw additions, no global optimum')
        Path(out+'.json').write_text(json.dumps(R,indent=2));return R
    save('running')
    try:
        for w,r in U.entries:
            T.check();rows=T.rows(T.profile(w),1);count['offered']+=1;P=S.proposal(w,rows)
            if P is None:count['surrogate_deferred']+=1;continue
            V=S.accept(w,rows,P)
            if V is not None:A.append(V);save('strict accepted, further roots unresolved')
    except Refuse:return save('deadline partial')
    return save('finite incumbent root menu exhausted')

if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True);q=sub.add_parser('fit')
    for k in ('tokens','train-lemmas','inc','out'):q.add_argument('--'+k,required=True)
    q.add_argument('--seconds',type=float,required=True);q.add_argument('--mode',type=int,choices=(0,1,2),required=True)
    q=sub.add_parser('predict')
    for k in ('cp','lemmas','out'):q.add_argument('--'+k,required=True)
    a=p.parse_args()
    if a.cmd=='fit':
        z=fit(Path(a.tokens).read_bytes().splitlines(),Path(a.train_lemmas).read_bytes().splitlines(),Path(a.inc).read_bytes(),a.out,a.seconds,a.mode);print(json.dumps(z),flush=True)
    else:
        M=Model.read(Path(a.cp).read_bytes());R=[];T=tuple(decode_operation(w)for w in M.roots())
        for x in Path(a.lemmas).read_bytes().splitlines():
            Y={x}|{y for p in T if(y:=output(p,x))};R.append(json.dumps({'lemma':x.decode(),'forms':[w.decode()for w in sorted(Y)]},ensure_ascii=False))
        Path(a.out).write_text('\n'.join(R)+'\n')
